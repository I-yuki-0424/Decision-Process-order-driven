"""Train + evaluate one RQ configuration (off-policy recurrent Q-learner, TASK-047) on Craftax-Classic and write a schema-v2 result file.

  python3 scripts/run_epa_rq.py --config Q1 --steps 1000000 --seeds 7500 --role tune --protocol EP-A-tuning --out results/S1/Q1__s7500.json

Q1..Q8 are the table of docs/experiments/2026-12-26_offpolicy_recurrent/README.md section 4; every other setting is the default of
RQConfig. Roles, seed guards, dirty-tree refusal and provenance are those of scripts/run_epa_mini.py. `--reset-at` overrides the
reset collections (role diag only: the shortened smoke run). A diag run also stores the uniform-random policy under the same
evaluator, seed and number of envs (random_reward_pct / random_score_pct); `--random-policy` evaluates only that and trains nothing.
`--gate-id` is accepted only with `--role final --protocol EP-A`.
"""
import argparse
import os
import pickle
import sys
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.model.epa_policies import N_ACT  # noqa: E402
from src.pipeline import epa_harness as eh  # noqa: E402
from src.pipeline.epa_rq import RQConfig, RQTrainer, rq_diag_summary  # noqa: E402

# id -> (U, resets, auxiliary); README section 4
CONFIGS = {"Q1": (128, True, True), "Q2": (32, True, True), "Q3": (128, False, True), "Q4": (128, True, False),
           "Q5": (8, False, True), "Q6": (32, False, True), "Q7": (32, True, False), "Q8": (32, False, False)}
ARM_KEY = "rq_gru"
BASE, WIDTH = RQConfig(), 256   # the registered values; only tests replace them
LAST_COLLECTIONS = 10                # collections averaged for the training return before the last reset and at the end


def config_of(name, total_steps, reset_at=None):
    utd, reset, aux = CONFIGS[name]
    resets = (BASE.reset_at if reset_at is None else reset_at) if reset else ()
    return BASE._replace(total_steps=total_steps, utd=utd, reset_at=tuple(resets), tp_coef=1.0 if aux else 0.0)


class RandomPolicy:
    """Uniform logits, no parameters: the interface the shared evaluator needs."""

    def init_carry(self, n):
        return jnp.zeros((n,))

    def step(self, params, carry, obs):
        return jnp.zeros((obs.shape[0], N_ACT)), jnp.zeros((obs.shape[0],)), carry

    def advance(self, carry, obs, act, done):
        return carry


class RandomEvaluator:
    """The evaluation of epa_harness.Trainer (same key derivation) applied to RandomPolicy."""
    evaluate = eh.Trainer.evaluate

    def __init__(self):
        self.arm = RandomPolicy()
        self.eval_fn = eh.make_eval_chunk(self.arm, 250)


def training_return(curve, lo, hi):
    """Mean return of the episodes finished in collections lo..hi (1-based, inclusive); None if none finished."""
    part = curve[max(lo, 1) - 1:hi]
    n = float(part[:, 5].sum())
    return float(part[:, 4].sum() / n) if n else None


def row_of(seed, test_seed, ev):
    return dict(seed=seed, test_seed=test_seed, **{k: ev[k] for k in (
        "reward_pct", "score_pct", "eval_episodes", "eval_censored", "eval_mean_length", "achievement_rates_pct")})


def save_params(directory, a, tr, seed, params, prov):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{os.path.basename(a.out)[:-5]}__s{seed}.pkl")
    with open(path, "wb") as f:
        pickle.dump(dict(arm_key=ARM_KEY, arm=tr.arm.name, width=tr.arm.width, config=tr.cfg._asdict(), seed=seed,
                         test_seed=seed + a.eval_seed_offset, role=a.role, provenance=prov,
                         params=jax.tree_util.tree_map(np.asarray, params)), f)
    print(f"saved params -> {path}", flush=True)


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--random-policy", action="store_true", help="evaluate uniform logits and train nothing (role diag)")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--reset-at", default=None, help="comma-separated collections replacing the registered reset times (role diag only)")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--role", default="tune", choices=["tune", "final", "replication", "diag"])
    ap.add_argument("--protocol", default="EP-A-mini")
    ap.add_argument("--gate-id", default=None, help="roadmap gate of this result (e.g. G1.2); only with --role final --protocol EP-A")
    ap.add_argument("--tuning-budget", default="unspecified")
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--eval-seed-offset", type=int, default=0, help="evaluation uses seed+offset (train 42+k -> test 424+k = offset 382)")
    ap.add_argument("--seed-convention", default="mlflow_v11")
    ap.add_argument("--save-params", default="", help="directory: also write the final params of every seed (pickle of numpy arrays)")
    ap.add_argument("--allow-dirty", action="store_true", help="let a final run start from a tree with uncommitted changes (recorded)")
    ap.add_argument("--log-every", type=int, default=10, help="collections between progress lines")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.seed_list = [int(s) for s in a.seeds.split(",") if s != ""]
    if not a.seed_list:
        ap.error("--seeds is empty")
    if a.random_policy == (a.config is not None):
        ap.error("give exactly one of --config and --random-policy")
    if a.role in ("tune", "diag") and min(a.seed_list) < 1000:
        raise SystemExit("tuning/diagnostic runs must use tuning seeds >= 1000 (disjoint from evaluation seeds)")
    if a.role == "final" and max(a.seed_list) >= 1000:
        raise SystemExit("final runs use evaluation seeds < 1000")
    if a.role == "replication" and "replication" not in a.protocol:
        raise SystemExit("replication runs need a protocol label containing 'replication' (they never count as results)")
    if a.gate_id is not None and (a.role != "final" or a.protocol != "EP-A"):
        raise SystemExit("--gate-id is only accepted with --role final and --protocol EP-A")
    if (a.random_policy or a.reset_at is not None) and a.role != "diag":
        raise SystemExit("--random-policy and --reset-at need --role diag")
    return a


def main(argv=None):
    a = parse(argv)
    prov = eh.run_provenance(extra_files=[os.path.relpath(__file__)])
    if a.role == "final" and prov["git_dirty"] is not False and not a.allow_dirty:
        raise SystemExit(f"final run from a tree with uncommitted changes (git_dirty={prov['git_dirty']}): commit first "
                         "so git_commit identifies the code, or pass --allow-dirty (recorded in the result file)")
    reference = RandomEvaluator() if a.random_policy or a.role == "diag" else None
    if a.random_policy:
        tr, arm_name, arm_key, arm_kwargs, cfg_rec, steps, p_total, p_dep = None, "uniform_random", "random", {}, {}, 0, 0, 0
    else:
        reset_at = None if a.reset_at is None else tuple(int(x) for x in a.reset_at.split(",") if x)
        tr = RQTrainer(config_of(a.config, a.steps, reset_at), width=WIDTH)
        arm_name, arm_key, arm_kwargs = tr.arm.name, ARM_KEY, dict(width=WIDTH, ln=True, skip=True)
        cfg_rec, steps, p_total, p_dep = tr.cfg._asdict(), tr.env_steps_total, tr.params_total, tr.params_deployed
        print(f"arm={arm_name} updates={tr.n_updates} env_steps={steps} opt_steps_per_phase={tr.opt_steps_per_phase} cfg={tr.cfg}")
    print(f"backend={jax.default_backend()} provenance: commit={prov['git_commit'][:8]} dirty={prov['git_dirty']} "
          f"code={prov['code_sha256'][:12]} packages={prov['packages']} xla_flags='{prov['xla_flags']}'", flush=True)
    per_seed = []
    for s in a.seed_list:
        t0, test_seed = time.time(), s + a.eval_seed_offset
        if tr is None:
            row = row_of(s, test_seed, reference.evaluate(None, test_seed, a.eval_envs))
            row.update(wall_seconds=time.time() - t0)
        else:
            params, curve, train_s = tr.train(s, log_every=a.log_every)
            row = row_of(s, test_seed, tr.evaluate(params, test_seed, a.eval_envs))
            n = len(curve)
            row.update(train_curve_return=eh.curve_summary(curve), train_diag=rq_diag_summary(curve),
                       learning_curve_return=eh.curve_summary(curve, 50), train_return_end=training_return(curve, n - LAST_COLLECTIONS + 1, n),
                       optimizer_steps=tr.optimizer_steps, trained_transitions=tr.trained_transitions,
                       env_steps_measured=tr.env_steps_measured, update_to_data_ratio=tr.trained_per_env_step,
                       train_seconds=train_s)
            if tr.cfg.reset_at:
                last = max(tr.cfg.reset_at)
                row["train_return_before_last_reset"] = training_return(curve, last - LAST_COLLECTIONS + 1, last)
            if reference is not None:
                ref = reference.evaluate(None, test_seed, a.eval_envs)
                row.update(random_reward_pct=ref["reward_pct"], random_score_pct=ref["score_pct"])
            row["wall_seconds"] = time.time() - t0
            if a.save_params:
                save_params(a.save_params, a, tr, s, params, prov)
        per_seed.append(row)
        print(f"seed {s}: reward_pct={row['reward_pct']:.2f} score_pct={row['score_pct']:.2f} len={row['eval_mean_length']:.0f} "
              f"censored={row['eval_censored']} wall={row['wall_seconds']:.0f}s", flush=True)
        record = eh.make_record(arm_name, arm_key, arm_kwargs, cfg_rec, per_seed, a.role, a.protocol, steps, p_total, p_dep,
                                a.tuning_budget, prov["git_commit"], provenance=prov)
        record.update(schema_version=2, seed_convention=a.seed_convention, gate_id=a.gate_id,
                      gate_eligible=a.protocol == "EP-A" and a.role == "final" and tr is not None)
        if tr is not None:   # identical for every seed of a configuration: the counts follow from the settings
            record.update(params_target_copy=tr.params_target_copy, optimizer_steps=tr.optimizer_steps,
                          trained_transitions=tr.trained_transitions, update_to_data_ratio=tr.trained_per_env_step,
                          final_temperature=tr.cfg.temp_final)
        if a.role == "final" and a.allow_dirty:
            record["allow_dirty"] = True
        eh.write_json(a.out, record)
    print(f"DONE reward_pct={record['reward_pct_mean']:.2f} score_pct={record['score_pct_mean']:.2f} params_total={p_total} deployed={p_dep}")


if __name__ == "__main__":
    main()
