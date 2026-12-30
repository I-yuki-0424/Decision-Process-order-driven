"""Train + evaluate one Phase-1 arm on Craftax-Classic (symbolic 1345-d, uncapped episodes) for a list of seeds.

  python scripts/run_epa_mini.py --arm ppo_mlp --seeds 0,1,2 --steps 100000 --num-envs 16 --num-steps 32 --lr 1e-3 --out output/phase1/x.json

Arms: ppo_mlp | ppo_gru | tf | tf_wm | tf_wm_random.  `--role tune` uses tuning seeds only (>= 1000) and is what config selection may read;
`--role final` uses evaluation seeds 0..9 and must be run with a config that was fixed BEFORE looking at any final-seed number.
`--phase` is the roadmap phase written into the result file (default 1).
`--gate-id` names the roadmap gate of a result; accepted only with `--role final --protocol EP-A`, in the form G<number>.<name>
with the same number as `--phase`.
`--rew-small` other than 1 is refused with `--role final --protocol EP-A` (not admissible under P5, ADR-004).
`--role replication` re-runs an earlier config on its earlier seeds to test reproducibility (never selected, never a gate result);
`--role diag` trains on a tuning seed for diagnostics only (e.g. with --save-params; never selected).
Protocol label EP-A-mini = EP-A rules with a training budget below 1M steps (never gating, never comparable to papers).
Every result file records run provenance (git commit, dirty flag, evaluator commit, code hash, package versions); final runs
refuse to start from a tree with uncommitted changes unless --allow-dirty (TASK-20261004-022).
Phase 5 pre-checks (TASK-20261228-051), both off by default and only with --arm ppo_gru: `--oracle-success` (arm P1, simulator
branching, oracle upper-bound control) and `--commit-k K [--commit-accept P]` (arms P2, P4). Their records and saved parameters
carry arm_key ppo_gru_oracle_succ / ppo_gru_commit, which ARM_BUILDERS does not rebuild: eval_saved_params.py stops on them
instead of evaluating them as plain ppo_gru.
Phase 5 G5.2 screening (TASK-20261230-052), off by default and only with --commit-k: `--commit-check random|learned` (arms R2, R4,
L2, L4; src/pipeline/epa_commit_check.py), with --commit-f, --commit-coin-updates and --commit-coin-share; arm_key
ppo_gru_commit_chk (not rebuilt by ARM_BUILDERS either). Never --protocol EP-A.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, Trainer, curve_summary, diag_summary, make_record, run_provenance, write_json  # noqa: E402
from src.pipeline.epa_dyna import GATE_STATS, DynaTrainer  # noqa: E402
from src.pipeline.epa_replay import ReplayTrainer  # noqa: E402
from src.pipeline.epa_commit import CommitTrainer  # noqa: E402
from src.pipeline.epa_commit_check import CommitCheckTrainer  # noqa: E402
from src.pipeline.epa_oracle_success import OracleSuccessTrainer  # noqa: E402
from src.pipeline.saved_params import params_path, to_numpy, write_params  # noqa: E402


def git_commit():
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def save_params(directory, a, arm_name, cfg, seed, params, prov, several_seeds=False, world_model=None):
    """Final parameters of one seed with everything needed to rebuild the policy (scripts/eval_saved_params.py and
    scripts/diagnose_phase1_deaths.py load it), plus the trained world model of a --dyna run."""
    payload = dict(kind="policy", arm_key=record_arm_key(a), arm_kwargs=json.loads(a.arm_kwargs), arm=arm_name, config=cfg._asdict(), seed=seed,
                   test_seed=seed + a.eval_seed_offset, role=a.role, provenance=prov, result_file=os.path.basename(a.out),
                   params=to_numpy(params))
    if world_model is not None:
        payload.update(world_model=to_numpy(world_model), dyna=a.dyna, dyna_kwargs=json.loads(a.dyna_kwargs))
    write_params(params_path(directory, a.out, seed if several_seeds else None), payload)


def record_arm_key(a):
    """arm_key of the record and the saved parameters: --arm, or the pre-registered id of a Phase 5 arm."""
    return a.arm + ("_oracle_succ" if a.oracle_success else "_commit_chk" if a.commit_check else "_commit" if a.commit_k else "")


def keep_world_model(tr):
    """Trainer.train returns only the policy: keep a reference to the newest model parameters (the update itself is unchanged)."""
    update, kept = tr.update, {}

    def wrapped(st):
        out = update(st)
        kept["wm"] = out[0]["wm"]
        return out

    tr.update = wrapped
    return kept


def train_with_evals(tr, seed, eval_at, test_seed, n_envs):
    """Trainer.train with the same update sequence, plus evaluations of the current params after the first update that
    reaches each step count in `eval_at`. Evaluation time is excluded from train_seconds."""
    st = tr.init(jax.random.PRNGKey(seed))
    curve, mid, todo, t_eval, t0 = [], [], list(eval_at), 0.0, time.time()
    for u in range(tr.n_updates):
        st, s = tr.update(st)
        curve.append(s)
        steps = (u + 1) * tr.steps_per_update
        if todo and steps >= todo[0] and u + 1 < tr.n_updates:
            while todo and steps >= todo[0]:
                todo.pop(0)
            te = time.time()
            ev = tr.evaluate(st["params"], test_seed, n_envs)
            t_eval += time.time() - te
            mid.append(dict(env_steps=steps, reward_pct=ev["reward_pct"], score_pct=ev["score_pct"], eval_mean_length=ev["eval_mean_length"],
                            eval_censored=ev["eval_censored"], achievement_rates_pct=ev["achievement_rates_pct"]))
            print(f"  eval at {steps} steps: reward_pct={ev['reward_pct']:.2f} score_pct={ev['score_pct']:.2f}", flush=True)
    jax.block_until_ready(st["params"])
    return st["params"], np.asarray(jax.numpy.stack(curve)), time.time() - t0 - t_eval, mid


def build_parser():
    """The runner's flags (also used to parse job files back)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(ARM_BUILDERS))
    ap.add_argument("--arm-kwargs", default="{}", help="JSON kwargs for the arm builder, e.g. '{\"hist\": 4}'")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--role", default="tune", choices=["tune", "final", "replication", "diag"])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--value-norm", type=float, default=0.0, help="EMA decay of the value-target mean/std (0 = off)")
    ap.add_argument("--adv-norm", default="minibatch", choices=["minibatch", "batch"])
    ap.add_argument("--ent-final", type=float, default=-1.0, help=">= 0: anneal the entropy coefficient linearly from --ent to this value (< 0 = constant)")
    ap.add_argument("--lr-sched", default="linear", choices=["linear", "cosine", "knee"], help="shape of the lr anneal (TASK-026)")
    ap.add_argument("--lr-knee", type=float, default=0.25)
    ap.add_argument("--lr-knee-frac", type=float, default=0.3)
    ap.add_argument("--rew-small", type=float, default=1.0, help="TASK-026 diagnostic, P5-contested: coefficient on the |r|<0.5 reward terms in training (1 = unchanged)")
    ap.add_argument("--replay-k", type=int, default=0, help="TASK-028: >= 1 trains on the last K rollouts (src/pipeline/epa_replay.py); 0 = plain PPO")
    ap.add_argument("--replay-equal-steps", action="store_true", help="with --replay-k K: keep --minibatches per epoch (each K times larger), "
                    "i.e. the same number of optimiser steps as plain PPO; default: K times more minibatches")
    ap.add_argument("--rho-bar", type=float, default=1.0, help="TASK-028: truncation of the importance weight in the replay advantages")
    ap.add_argument("--dyna", default="", choices=["", "learned", "oracle", "hybrid"], help="TASK-041: extra PPO updates on imagined rollouts "
                    "(src/pipeline/epa_dyna.py); 'oracle' = simulator branching, upper-bound control only, never EP-A")
    ap.add_argument("--dyna-kwargs", default="{}", help="TASK-041: JSON kwargs of DynaTrainer (im_envs, im_h, im_epochs, im_minibatches, im_start, buf_k, wm_steps, "
                    "im_gate = adj | view: E3 discard rule, oracle at im_h 1 only, ...)")
    ap.add_argument("--eval-at", default="", help="TASK-028: comma-separated env-step counts at which the current params are also evaluated "
                                                  "(same evaluator; never fed back into training; the final evaluation is unchanged)")
    ap.add_argument("--warmup", type=float, default=0.0, help="fraction of optimiser steps with linear lr ramp-up (0 = off)")
    ap.add_argument("--remat", action="store_true", help="recompute the per-step forward in the backward pass (recurrent arms): same maths, less VRAM")
    ap.add_argument("--save-params", default="", help="directory: also write the final params (with --dyna also the world model) to "
                    "<--out basename>__params.pkl, or <--out basename>__s<seed>__params.pkl per seed if --seeds lists several")
    ap.add_argument("--allow-dirty", action="store_true", help="let a final run start from a tree with uncommitted changes (recorded)")
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--eval-seed-offset", type=int, default=0, help="evaluation uses seed+offset (MLflow convention: train 42+k -> test 424+k = offset 382)")
    ap.add_argument("--seed-convention", default="legacy", help="recorded in the result file (legacy | mlflow_v11)")
    ap.add_argument("--protocol", default="EP-A-mini")
    ap.add_argument("--tuning-budget", default="unspecified")
    ap.add_argument("--phase", type=int, default=1, help="roadmap phase written into the result file")
    ap.add_argument("--gate-id", default=None, help="roadmap gate of this result (e.g. G1.2); only with --role final --protocol EP-A, "
                    "and its phase number must equal --phase")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--oracle-success", action="store_true", help="TASK-051 arm P1: the simulator's true success of every action adjusts the "
                    "scores (src/pipeline/epa_oracle_success.py); oracle upper-bound control, role tune/diag only, never EP-A")
    ap.add_argument("--commit-k", type=int, default=0, help="TASK-051 arms P2/P4: propose K actions, commit them all with probability "
                    "--commit-accept (src/pipeline/epa_commit.py); 0 = off")
    ap.add_argument("--commit-accept", type=float, default=None, help="with --commit-k K: acceptance probability (default 1/(K+1))")
    ap.add_argument("--commit-check", default="", choices=["", "random", "learned"], help="TASK-052 arms R2/R4 (random) and L2/L4 (learned): "
                    "who accepts a proposal of --commit-k actions, and the agent is told what was executed "
                    "(src/pipeline/epa_commit_check.py); empty = off")
    ap.add_argument("--commit-f", type=float, default=None, help="with --commit-check: target share of committed steps (default 0.52)")
    ap.add_argument("--commit-coin-updates", type=int, default=None, help="with --commit-check: first updates in which the learned arm uses "
                    "the coin too (default 12)")
    ap.add_argument("--commit-coin-share", type=float, default=None, help="with --commit-check: later share of coin decisions of the learned "
                    "arm (default 0.1)")
    return ap


def main():
    a = build_parser().parse_args()

    seeds = [int(s) for s in a.seeds.split(",") if s != ""]
    if a.role in ("tune", "diag") and min(seeds) < 1000:
        raise SystemExit("tuning/diagnostic runs must use tuning seeds >= 1000 (disjoint from evaluation seeds)")
    if a.role == "final" and max(seeds) >= 1000:
        raise SystemExit("final runs use evaluation seeds < 1000")
    if a.role == "replication" and "replication" not in a.protocol:
        raise SystemExit("replication runs need a protocol label containing 'replication' (they never count as results)")
    if a.gate_id is not None and (a.role != "final" or a.protocol != "EP-A"):
        raise SystemExit("--gate-id is only accepted with --role final and --protocol EP-A")
    if a.gate_id is not None:
        gate = re.fullmatch(r"G([0-9]+)\.[A-Za-z0-9]+", a.gate_id)
        if gate is None:
            raise SystemExit(f"--gate-id must have the form G<number>.<name>, got {a.gate_id!r}")
        if int(gate.group(1)) != a.phase:
            raise SystemExit(f"--gate-id {a.gate_id} belongs to phase {int(gate.group(1))}, but --phase is {a.phase}")
    if a.rew_small != 1.0 and a.role == "final" and a.protocol == "EP-A":
        raise SystemExit("--rew-small other than 1 is refused with --role final and --protocol EP-A (P5, ADR-004 decision 2)")
    new = a.oracle_success or a.commit_k != 0
    if a.commit_accept is not None and not a.commit_k:
        raise SystemExit("--commit-accept needs --commit-k")
    if a.commit_k and (a.commit_k < 2 or (a.commit_accept is not None and not 0.0 <= a.commit_accept <= 1.0)):
        raise SystemExit("--commit-k must be >= 2 and --commit-accept in [0, 1]")
    if a.oracle_success and a.commit_k:
        raise SystemExit("--oracle-success and --commit-k are exclusive")
    if new and (a.dyna or a.replay_k or a.rew_small != 1.0 or a.eval_at):
        raise SystemExit("--oracle-success / --commit-k are exclusive with --dyna, --replay-k, --eval-at and --rew-small other than 1")
    if new and a.arm != "ppo_gru":
        raise SystemExit("--oracle-success / --commit-k need --arm ppo_gru")
    if a.oracle_success and ("oracle" not in a.protocol or a.role not in ("tune", "diag")):
        raise SystemExit("--oracle-success uses simulator branching (P3): protocol label must contain 'oracle' and the role must be tune or diag")
    if a.commit_k and a.role == "final":
        raise SystemExit("--commit-k is refused with --role final (diagnostic arm)")
    check_args = {k: v for k, v in (("f", a.commit_f), ("coin_updates", a.commit_coin_updates), ("coin_share", a.commit_coin_share))
                  if v is not None}
    if check_args and not a.commit_check:
        raise SystemExit("--commit-f, --commit-coin-updates and --commit-coin-share need --commit-check")
    if a.commit_check:
        if not a.commit_k:
            raise SystemExit("--commit-check needs --commit-k")
        if a.commit_accept is not None:
            raise SystemExit("--commit-accept and --commit-check are exclusive")
        if a.protocol == "EP-A":
            raise SystemExit("--commit-check is refused with --protocol EP-A (diagnostic arm)")
        if not (0.0 <= check_args.get("f", 0.0) <= 1.0 and 0.0 <= check_args.get("coin_share", 0.0) <= 1.0
                and check_args.get("coin_updates", 1) >= 1):
            raise SystemExit("--commit-f and --commit-coin-share must be in [0, 1] and --commit-coin-updates >= 1")
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    if a.role == "final" and prov["git_dirty"] is not False and not a.allow_dirty:
        raise SystemExit(f"final run from a tree with uncommitted changes (git_dirty={prov['git_dirty']}): commit first "
                         "so git_commit identifies the code, or pass --allow-dirty (recorded in the result file)")
    arm = ARM_BUILDERS[a.arm](**json.loads(a.arm_kwargs))
    cfg = PPOConfig(total_steps=a.steps, num_envs=a.num_envs, num_steps=a.num_steps, epochs=a.epochs,
                    minibatches=a.minibatches, lr=a.lr, ent=a.ent, lam=a.lam, gamma=a.gamma, clip=a.clip, vf=a.vf,
                    max_grad_norm=a.max_grad_norm, value_norm=a.value_norm, adv_norm=a.adv_norm, warmup=a.warmup, remat=a.remat,
                    ent_final=a.ent_final, lr_sched=a.lr_sched, lr_knee=a.lr_knee, lr_knee_frac=a.lr_knee_frac, rew_small=a.rew_small)
    if a.dyna in ("oracle", "hybrid") and ("oracle" not in a.protocol or a.role == "final"):
        raise SystemExit("--dyna oracle/hybrid use simulator branching (P3): protocol label must contain 'oracle' and it is never a final/gate run")
    if a.dyna and a.replay_k:
        raise SystemExit("--dyna and --replay-k are exclusive")
    if a.replay_equal_steps and not a.replay_k:
        raise SystemExit("--replay-equal-steps needs --replay-k >= 1")
    if a.oracle_success:
        tr = OracleSuccessTrainer(arm, cfg)
    elif a.commit_check:
        tr = CommitCheckTrainer(arm, cfg, a.commit_k, a.commit_check, **check_args)
    elif a.commit_k:
        tr = CommitTrainer(arm, cfg, a.commit_k, a.commit_accept)
    elif a.dyna:
        tr = DynaTrainer(arm, cfg, model=a.dyna, **json.loads(a.dyna_kwargs))
    else:
        tr = ReplayTrainer(arm, cfg, a.replay_k, a.rho_bar, a.replay_equal_steps) if a.replay_k else Trainer(arm, cfg)
    arm_name = arm.name + (f"+rp{a.replay_k}" + ("eq" if a.replay_equal_steps else "") + (f"rho{a.rho_bar:g}" if a.rho_bar != 1.0 else "") if a.replay_k else "") + (f"+dyna_{a.dyna}" if a.dyna else "")
    if a.dyna == "hybrid":   # diagnostic factorial; 'oracle' in the label so MLflow flags it as an oracle control
        arm_name += f"_oracle_obs{tr.hybrid_obs}_rew{tr.hybrid_rew}"
    if a.dyna and tr.im_gate:   # TASK-20261223-046 E3
        arm_name += f"+gate{tr.im_gate}"
    if new:
        arm_name += tr.name_suffix
    eval_at = sorted({int(x) for x in a.eval_at.split(",") if x})
    print(f"arm={arm_name} backend={jax.default_backend()} updates={tr.n_updates} env_steps={tr.env_steps_total} cfg={cfg}")
    print(f"provenance: commit={prov['git_commit'][:8]} dirty={prov['git_dirty']} code={prov['code_sha256'][:12]} "
          f"packages={prov['packages']} xla_flags='{prov['xla_flags']}'", flush=True)
    model_kept = keep_world_model(tr) if a.save_params and a.dyna and tr.learn else {}   # the oracle arm has no model
    per_seed = []
    for s in seeds:
        t0 = time.time()
        if eval_at:
            params, curve, train_s, mid = train_with_evals(tr, s, eval_at, s + a.eval_seed_offset, a.eval_envs)
        else:
            params, curve, train_s = tr.train(s, log_every=a.log_every)
        ev = tr.evaluate(params, s + a.eval_seed_offset, a.eval_envs)
        if not per_seed:
            p_total, p_dep = (tr.arm if new else arm).param_counts(params)   # the new trainers add parameters to the arm
            p_total += getattr(tr, "model_params", 0)   # Dyna model: trained, counted in params_total (P11), not deployed
        row = dict(seed=s, test_seed=s + a.eval_seed_offset, reward_pct=ev["reward_pct"], score_pct=ev["score_pct"], eval_episodes=ev["eval_episodes"],
                   eval_censored=ev["eval_censored"], eval_mean_length=ev["eval_mean_length"],
                   achievement_rates_pct=ev["achievement_rates_pct"], train_curve_return=curve_summary(curve), train_diag=diag_summary(curve),
                   train_seconds=train_s, wall_seconds=time.time() - t0)
        if eval_at:
            row["intermediate_evals"] = mid
        if a.dyna and curve.shape[1] >= 13:   # TASK-041: binned Dyna diagnostics (model loss, imagined return per row, imagined done rate, imagined KL)
            bins = np.array_split(np.arange(len(curve)), min(10, len(curve)))
            row["dyna_diag"] = {k: [float(curve[b, c].mean()) for b in bins] for k, c in
                                {"model_loss": 9, "im_return": 10, "im_done_frac": 11, "im_kl": 12, "m_block_acc": 13, "m_block_acc_changed": 14,
                                 "m_mob_err": 15, "m_vec_exact": 16, "m_rew_mse": 17, "m_rew_mse_zero": 18, "m_rew_on_events": 19,
                                 "m_done_pred": 20, "m_done_real": 21}.items() if c < curve.shape[1]}
            if tr.im_gate:   # E3: discard shares over the updates with imagination only (null = a bin without any), and over the whole run
                act_b = [b[b >= tr.im_start_u] for b in bins]
                for i, k in enumerate(GATE_STATS):
                    col = curve[:, i - len(GATE_STATS)]
                    row["dyna_diag"][k] = [float(col[b].mean()) if len(b) else None for b in act_b]
                    row["dyna_diag"][k + "_mean"] = float(col[tr.im_start_u:].mean())
                row["dyna_diag"]["gate_effective_ratio"] = row["dyna_diag"]["gate_kept_mean"] * tr.im_envs * tr.im_h / tr.steps_per_update   # kept imagined : real
        if new:
            row.update(tr.run_fields(params))
            row["precheck"] = ev["precheck"]
        if a.oracle_success:
            row["eval_branch_steps"] = ev["precheck"]["eval_branch_steps"]
        if a.commit_k:   # field names of the pre-registration, sections 5.6 and 9
            pc = ev["precheck"]
            row.update(commit_f=pc["f"], decisions_per_env_step=pc["decisions_per_env_step"], acting_macs_rel=pc["macs_ratio_to_control"],
                       **tr.train_fields(curve))
        if a.commit_check:   # field names of TASK-20261230-052, section 8
            row.update({k: ev[k] for k in ("eval_harm_rank_corr", "eval_harm_pred_mean", "eval_harm_actual_mean", "eval_harm_commits",
                                           "eval_accept0")})
        per_seed.append(row)
        print(f"seed {s}: reward_pct={row['reward_pct']:.2f} score_pct={row['score_pct']:.2f} "
              f"len={row['eval_mean_length']:.0f} censored={row['eval_censored']} train={train_s:.0f}s wall={row['wall_seconds']:.0f}s",
              flush=True)
        if a.save_params:
            save_params(a.save_params, a, arm_name if new else arm.name, cfg, s, params, prov, several_seeds=len(seeds) > 1, world_model=model_kept.get("wm"))
        cfg_rec = dict(tr.cfg._asdict(), replay_k=a.replay_k, rho_bar=a.rho_bar) if a.replay_k else cfg._asdict()
        if a.dyna:
            cfg_rec = dict(cfg_rec, dyna=a.dyna, dyna_kwargs=json.loads(a.dyna_kwargs), imagined_steps_total=tr.im_steps_total,
                           model_params=tr.model_params)
        if a.oracle_success:
            cfg_rec = dict(cfg_rec, oracle_success=True, succ_bound=tr.bound)
        if a.commit_k:
            cfg_rec = dict(cfg_rec, commit_k=tr.k, commit_accept=tr.accept_p)
        if a.commit_check:
            cfg_rec = dict(cfg_rec, **tr.config_fields())
        record = make_record(arm_name, record_arm_key(a), json.loads(a.arm_kwargs), cfg_rec, per_seed, a.role, a.protocol,
                             tr.env_steps_total, p_total, p_dep, a.tuning_budget, git_commit(), provenance=prov, phase=a.phase)
        record["gate_id"] = a.gate_id
        record["seed_convention"] = a.seed_convention
        record["schema_version"] = 2   # docs/experiments/RESULT_SCHEMA.md
        record["gate_eligible"] = a.protocol == "EP-A" and a.role == "final"
        if a.dyna in ("oracle", "hybrid"):   # imagined steps came from the simulator: not budget-clean, upper-bound control only
            record["env_steps_auxiliary"] = tr.im_steps_total
            record["gate_eligible"] = False
        if a.oracle_success:   # branched training steps (P3); evaluation branches are in per_seed eval_branch_steps
            record["env_steps_auxiliary"] = tr.aux_steps_total
            record["gate_eligible"] = False
        if a.role == "final" and a.allow_dirty:
            record["allow_dirty"] = True
        write_json(a.out, record)
    print(f"DONE reward_pct={record['reward_pct_mean']:.2f}+-{record['reward_pct_se']:.2f} score_pct={record['score_pct_mean']:.2f}+-{record['score_pct_se']:.2f} "
          f"params_total={p_total} deployed={p_dep}")


if __name__ == "__main__":
    main()
