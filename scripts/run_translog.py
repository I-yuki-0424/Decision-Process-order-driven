"""E1 log run (docs/experiments/2026-12-23_predictor_ab_oracle_limits; protocol diag-translog, never EP-A, never a gate).

  python scripts/run_translog.py --seed 7400 --out DIR/translog__s7400.json [--log-dir /root/dpod/out/t046/translog/s7400]
  On Kaggle: --log-dir /kaggle/working/translog/s7400 --tar /kaggle/working/translog_s7400.tar

Trains the plain GRU-TP policy (C0 recipe, no imagination) and writes every executed transition as integers
(src/pipeline/epa_translog.py). The log stays on the machine that ran it; --out gets the schema v2 record with the policy's
evaluation and the sha256 manifest of the log. --tar packs the finished log into one file (members s<seed>/...) and
removes the log directory.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_dyna import DynaTrainer  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, Trainer, curve_summary, diag_summary, make_record, run_provenance, write_json  # noqa: E402
from src.pipeline.epa_translog import MANIFEST, LogWriter  # noqa: E402
from src.pipeline.saved_params import params_path, to_numpy, write_params  # noqa: E402


class TranslogTrainer(Trainer):
    """`Trainer` (same optimiser, schedule, keys and PPO maths) that also returns each executed rollout."""
    sim = True   # read by DynaTrainer._rollout: keep the env states, from which the true achievement vector is logged
    im_gate = ""   # read by DynaTrainer._rollout: no E3 gate, so no map memory
    _rollout = DynaTrainer._rollout

    def _update(self, st0):
        st, stats = Trainer._update(self, st0)
        roll = {k: self._traj[k] for k in ("obs", "nobs", "act", "rew", "done")}
        roll["ach"] = self._traj_env.achievements   # BEFORE each step; measurement only
        return st, (stats, roll)


def train_and_log(tr, seed, writer, log_every=20):
    """Runs every update of `tr` and writes its rollouts. Returns (final state, training curve)."""
    st, curve, t0 = tr.init(jax.random.PRNGKey(seed)), [], time.time()
    for u in range(tr.n_updates):
        st, (s, roll) = tr.update(st)
        writer.put(u, jax.device_get(roll))
        curve.append(np.asarray(s))
        if log_every and (u + 1) % log_every == 0:
            print(f"  update {u + 1}/{tr.n_updates} t={time.time() - t0:.0f}s ep_return={curve[-1][4] / max(curve[-1][5], 1):.2f}", flush=True)
    return st, np.stack(curve)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=999_424)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--log-dir", default="", help="default /root/dpod/out/t046/translog/s<seed>")
    ap.add_argument("--tar", default="", help="pack the finished log into this tar file and remove --log-dir")
    ap.add_argument("--save-params", default="", help="directory: also write the final policy parameters to <--out basename>__params.pkl (src/pipeline/saved_params.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed < 1000:
        raise SystemExit("diagnostics use tuning seeds >= 1000")
    log_dir = a.log_dir or f"/root/dpod/out/t046/translog/s{a.seed}"
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    kw = dict(ln=True, skip=True, tp_coef=1.0)
    arm = ARM_BUILDERS["ppo_gru"](**kw)
    cfg = PPOConfig(total_steps=a.steps, num_envs=a.num_envs, num_steps=a.num_steps, epochs=4, minibatches=8, lr=1e-3, gamma=0.97, lam=0.625,
                    clip=0.2, ent=0.01, vf=1.0, max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)   # C0 recipe
    tr = TranslogTrainer(arm, cfg)
    print(f"backend={jax.default_backend()} updates={tr.n_updates} commit={prov['git_commit'][:8]} log={log_dir}", flush=True)
    writer = LogWriter(log_dir, tr.n_updates, cfg.num_steps, cfg.num_envs)
    t0 = time.time()
    st, curve = train_and_log(tr, a.seed, writer)
    train_s = time.time() - t0
    man = writer.close(dict(seed=a.seed, arm=arm.name, env_steps_total=tr.env_steps_total, git_commit=prov["git_commit"],
                            git_dirty=prov["git_dirty"], code_sha256=prov["code_sha256"], packages=prov["packages"]))
    with open(os.path.join(log_dir, MANIFEST), "rb") as f:
        man_sha = hashlib.sha256(f.read()).hexdigest()
    log = dict(path=os.path.abspath(log_dir), lane="kaggle:" + os.environ["KAGGLE_RUN"] if os.environ.get("KAGGLE_RUN") else "pc",
               device=jax.devices()[0].device_kind, manifest_sha256=man_sha, manifest=man)
    if a.tar:   # before the evaluation: a finished log is not lost if the evaluation fails
        with tarfile.open(a.tar, "w") as tf:
            tf.add(log_dir, arcname=f"s{a.seed}")
        shutil.rmtree(log_dir)
        log.update(path=os.path.abspath(a.tar), tar_member_dir=f"s{a.seed}")
    if a.save_params:
        write_params(params_path(a.save_params, a.out),
                     dict(kind="policy", arm_key="ppo_gru", arm_kwargs=kw, arm=arm.name, config=cfg._asdict(), seed=a.seed, test_seed=a.seed,
                          role="diag", provenance=prov, result_file=os.path.basename(a.out), params=to_numpy(st["params"])))
    ev = tr.evaluate(st["params"], a.seed, a.eval_envs)
    total, dep = arm.param_counts(st["params"])
    row = dict(seed=a.seed, test_seed=a.seed, reward_pct=ev["reward_pct"], score_pct=ev["score_pct"], eval_episodes=ev["eval_episodes"],
               eval_censored=ev["eval_censored"], eval_mean_length=ev["eval_mean_length"], achievement_rates_pct=ev["achievement_rates_pct"],
               train_curve_return=curve_summary(curve), train_diag=diag_summary(curve), train_seconds=train_s)
    rec = make_record(arm.name + "+translog_diag", "ppo_gru", kw, cfg._asdict(), [row], "diag", "diag-translog", tr.env_steps_total,
                      total, dep, "none: C0 recipe unchanged", prov["git_commit"], provenance=prov)
    rec.update(schema_version=2, seed_convention="legacy", gate_eligible=False, translog=log)
    write_json(a.out, rec)
    print(f"DONE policy reward_pct={ev['reward_pct']:.2f} score_pct={ev['score_pct']:.2f} train={train_s:.0f}s "
          f"log_bytes={sum(x['bytes'] for x in man['arrays'].values())}")


if __name__ == "__main__":
    main()
