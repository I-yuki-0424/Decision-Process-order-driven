"""Diagnosis run of one G5.2 screening arm (TASK-20261230-052): the training of run_epa_mini.py --commit-check, with threshold probes.

  python scripts/diag_commit_threshold.py <the flags of run_epa_mini.py, role diag> --out x.json

Takes extra env steps for the probes, evaluates nothing, writes its own JSON format: a diagnosis, NOT a result (never into output/, results/
or MLflow). Definitions: docs/experiments/2026-12-30_phase5_g52_screening/DIAGNOSIS.md; trainer: src/pipeline/epa_commit_diag.py.
It belongs to commit bfeb0065 (kernel dpod-t052-diag) and measured the threshold rule of that commit: quantile at level p. Since Amendment 2
of the README there the trainer moves the level, so a run at a later commit does not repeat DIAGNOSIS.md: "A" is then not the acting theta.
"""
import json
import sys

sys.path.insert(0, ".")
import jax  # noqa: E402

from run_epa_mini import build_parser, git_commit  # noqa: E402
from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_commit_check import C_COIN, C_THETA, C_THR, C_THR_ACC  # noqa: E402
from src.pipeline.epa_commit_diag import CommitDiagTrainer  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, run_provenance, write_json  # noqa: E402


def make_trainer(a):
    """As run_epa_mini.main builds it for --commit-check."""
    same = {x: getattr(a, x) for x in PPOConfig._fields if hasattr(a, x)}
    cfg = PPOConfig(total_steps=a.steps, **same)
    check = {k: v for k, v in (("f", a.commit_f), ("coin_updates", a.commit_coin_updates), ("coin_share", a.commit_coin_share)) if v is not None}
    return CommitDiagTrainer(ARM_BUILDERS[a.arm](**json.loads(a.arm_kwargs)), cfg, a.commit_k, a.commit_check, **check)


def main():
    a = build_parser().parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.role != "diag" or a.phase != 5 or a.gate_id is not None or a.rew_small != 1.0 or not a.commit_check or len(seeds) != 1 or seeds[0] < 1000:
        raise SystemExit("needs --role diag --phase 5 --commit-check, one tuning seed, no gate id and no --rew-small")
    if a.save_params or a.eval_at or a.dyna or a.replay_k or a.oracle_success or a.commit_accept is not None:
        raise SystemExit("not supported here: --save-params, --eval-at, --dyna, --replay-k, --oracle-success, --commit-accept")
    prov = run_provenance(extra_files=["scripts/diag_commit_threshold.py"])
    tr = make_trainer(a)
    print(f"DIAGNOSIS arm={tr.name_suffix} seed={seeds[0]} backend={jax.default_backend()} updates={tr.n_updates} cfg={tr.cfg}", flush=True)
    _, curve, seconds = tr.train(seeds[0])
    base, cols, grid = tr.split_curve(curve)
    fields = tr.train_fields(curve)
    write_json(a.out, dict(
        kind="diagnosis with probe env steps, not a result", task="TASK-20261230-052", phase=a.phase, gate_id=None, gate_eligible=False,
        role=a.role, protocol=a.protocol, arm=("L" if a.commit_check == "learned" else "R") + str(a.commit_k), seed=seeds[0],
        config=dict(tr.cfg._asdict(), **tr.config_fields()), git_commit=git_commit(), provenance=prov,
        env_steps_training=tr.env_steps_total, env_steps_probes=tr.probe_steps_total, train_seconds=seconds,
        train_thr_f=fields["train_thr_f"], train_commit_f_post=fields["train_commit_f_post"], chk_threshold_curve=fields["chk_threshold_curve"],
        per_update=dict({c: v.tolist() for c, v in cols.items()}, theta_after=base[:, C_THETA].tolist(), committed_share=base[:, 9].tolist(),
                        decision_share=base[:, 10].tolist(), coin_share=base[:, C_COIN].tolist(), threshold_share=base[:, C_THR].tolist(),
                        threshold_accept_share=base[:, C_THR_ACC].tolist()),
        levels=[float(x) for x in tr.levels], below_at_level=grid.tolist()))
    print(f"DONE {seconds:.0f}s train_thr_f={fields['train_thr_f']} a_check_max={cols['a_check'].max()} mismatches={cols['accept_mismatch'].sum()}")


if __name__ == "__main__":
    main()
