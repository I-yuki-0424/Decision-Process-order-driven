"""E1 tree arms X0 / X1, prequential on one transition log (docs/experiments/2026-12-23_predictor_ab_oracle_limits). CPU only.

  python scripts/run_predictor_trees.py --seed 7400 --arms X0,X1 --rounds N --threads 3 \
      --policy-record /root/dpod/out/t046/policy_records/translog__s7400.json --out-dir /root/dpod/out/t046/trees [--save-params DIR]
  python scripts/run_predictor_trees.py --seed 7400 --arms X0,X1 --rounds N --threads 4 --time-fit 100000   # timing, no score
  On Kaggle (`kaggle_predab.py build --lane cpu`, --kernel-source of the log kernel) without --log-dir / --policy-record: log and record are
  found as in run_predictor_tok.py (translog_s<seed>.tar under /kaggle/input, env variable DPOD_POLICY_RECORD).

Refits run in order and, per refit, for every arm: fit on the rollouts before the point, score the rollouts up to the next
point, save <out-dir>/state__<arm>__s<seed>.json. A restart continues after the last saved refit. When all refits of an arm
are there, <out-dir>/<arm>__s<seed>.json (result schema v2) is written.
--save-params: the models of the last refit go to <arm>__s<seed>__params.pkl (each booster = zlib-compressed UBJSON). X1 is P5: admissible (owner ruling 2026-12-26).
"""
import argparse
import json
import os
import resource
import sys
import time
import zlib

sys.path.insert(0, ".")
import numpy as np  # noqa: E402

from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline import predictor_trees as pt  # noqa: E402
from src.pipeline.epa_translog import MANIFEST, TransLog, _sha256  # noqa: E402

PARAMS = dict(max_depth=8, eta=0.2, max_bin=256, seed=0)


def log_line(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg} (peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB)",
          flush=True)


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, default=lambda x: x.tolist())
    os.replace(path + ".tmp", path)


def sums_from_json(d):
    return {int(u): {k: np.asarray(v) if isinstance(v, list) else v for k, v in s.items()} for u, s in d.items()}


def pack_models(models):
    """{target: dict(classes, booster = zlib(UBJSON) | None)}; load a booster with xgboost.Booster().load_model(bytearray(zlib.decompress(b)))."""
    return {k: dict(classes=models[k]["classes"],
                    booster=None if models[k]["booster"] is None else zlib.compress(bytes(models[k]["booster"].save_raw("ubj")), 6))
            for k in pt.TARGETS}


def inputs(a):
    """(log directory, policy record | None). The PC's log directory if it is there, else the attached Kaggle kernel output."""
    pc = f"/root/dpod/out/t046/translog/s{a.seed}"
    if not a.log_dir and os.path.isdir(pc):
        a.log_dir = pc
    if a.time_fit and a.log_dir:   # nothing is scored: no record needed
        return a.log_dir, None
    from run_predictor_tok import find_inputs
    return find_inputs(a)


def time_fit(x, y, rows, rounds, threads):
    for arm, m in x.items():
        t0 = time.time()
        models = pt.fit(m[:rows], {k: (v[:rows], w[:rows]) for k, (v, w) in y.items()}, rounds, PARAMS, threads)
        fit_s = time.time() - t0
        t0 = time.time()
        pt.predict(models, m[:40960], threads)               # speed only; the output is not scored
        log_line(f"TIME {arm} rows={rows} rounds={rounds} threads={threads}: fit {fit_s:.1f}s, predict 40960 rows "
                 f"{time.time() - t0:.1f}s, {pt.tree_size(models)}")
        log_line("TIME " + " ".join(f"{k}:{0 if models[k]['classes'] is None else len(models[k]['classes'])}cls:"
                                     f"{models[k]['seconds']:.1f}s" for k in pt.TARGETS)
                 + f" matrix:{models['_matrix']['seconds']:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default="X0,X1")
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--refit-at", default=",".join(map(str, pt.REFIT_AT)), help="real transitions of each refit")
    ap.add_argument("--log-dir", default="", help="default /root/dpod/out/t046/translog/s<seed> if it exists, else /kaggle/input")
    ap.add_argument("--policy-record", default="", help="results/E1/translog__s<seed>.json; default: the JSON text in DPOD_POLICY_RECORD")
    ap.add_argument("--out-dir", default="/root/dpod/out/t046/trees")
    ap.add_argument("--save-params", default="", help="directory: also write the models of the last refit to <arm>__s<seed>__params.pkl")
    ap.add_argument("--time-fit", type=int, default=0, help="time one fit on this many first rows and exit (nothing is scored)")
    a = ap.parse_args()
    arms = a.arms.split(",")
    if not set(arms) <= set(pt.ARMS):
        raise SystemExit(f"arms must be among {sorted(pt.ARMS)}")
    log_dir, policy = inputs(a)

    if not a.time_fit:
        from src.pipeline.epa_harness import run_provenance, write_json
        from src.pipeline.saved_params import params_path, write_params
        import xgboost
        prov = run_provenance(extra_files=[os.path.relpath(__file__)])
        sha = _sha256(os.path.join(log_dir, MANIFEST))
        if policy["translog"]["manifest_sha256"] != sha or policy["seeds"] != [a.seed]:
            raise SystemExit("the log is not the one of the policy record")

    log = TransLog(log_dir, verify=True)
    per = log.num_steps * log.num_envs
    log_line(f"seed {a.seed}: log verified, {log.n_updates * per} transitions")
    truth = ps.truth_from_log(log, range(log.n_updates))
    y = pt.targets(truth)
    x = pt.build_matrices(log, truth, arms)
    log_line("features built: " + ", ".join(f"{k} {v.shape[1]} columns, {v.nnz / v.shape[0]:.0f} stored per row" for k, v in x.items()))
    if a.time_fit:
        time_fit(x, y, a.time_fit, a.rounds, a.threads)
        return

    refit_at = tuple(int(v) for v in a.refit_at.split(","))
    steps = pt.plan(refit_at, log.n_updates)
    settings = dict(PARAMS, rounds=a.rounds, refit_rollouts=[r for r, _ in steps], log_sha256=sha)
    states = {}
    for arm in arms:
        path = os.path.join(a.out_dir, f"state__{arm}__s{a.seed}.json")
        states[arm] = dict(settings=settings, refits={})
        if os.path.exists(path):
            with open(path) as f:
                states[arm] = json.load(f)
            if states[arm]["settings"] != settings:
                raise SystemExit(f"{path} was written with other settings")
    names = pt.feature_names()
    for r, hi in steps:
        for arm in arms:
            state = states[arm]
            out = os.path.join(a.out_dir, f"{arm}__s{a.seed}.json")
            keep = params_path(a.save_params, out) if a.save_params and r == steps[-1][0] else ""   # last refit only
            if str(r) in state["refits"] and not (keep and not os.path.exists(keep)):   # models not saved yet: fit them again
                log_line(f"{arm} refit at rollout {r}: already saved")
                continue
            n = r * per
            t0 = time.time()
            models = pt.fit(x[arm][:n], {k: (v[:n], w[:n]) for k, (v, w) in y.items()}, a.rounds, PARAMS, a.threads)
            fit_s = time.time() - t0
            log_line(f"{arm} refit on rollouts [0, {r}) = {n} rows: {fit_s:.0f}s")
            if keep:   # before the state file: a saved last refit implies saved models
                write_params(keep, dict(kind="predictor_trees", arm=arm, seed=a.seed, settings=settings, refit_rollout=r, fit_rows=n,
                                        xgboost=xgboost.__version__, provenance=prov, result_file=os.path.basename(out), models=pack_models(models)))
            t0 = time.time()
            scored = pt.score_rollouts(models, x[arm], truth, r, hi, per, a.threads)
            pred_s = time.time() - t0
            state["refits"][str(r)] = dict(
                fit_rows=n, scored_rollouts=[r, hi], fit_seconds=fit_s, predict_seconds=pred_s, git_commit=prov["git_commit"],
                seconds_by_target={k: models[k]["seconds"] for k in pt.TARGETS},
                classes={k: None if models[k]["classes"] is None else models[k]["classes"].tolist() for k in pt.TARGETS},
                size=pt.tree_size(models), importance=pt.importance(models, names[:pt.ARMS[arm]]), sums=scored)
            save(os.path.join(a.out_dir, f"state__{arm}__s{a.seed}.json"), state)
            state["refits"][str(r)]["sums"] = {str(u): s for u, s in scored.items()}
            log_line(f"{arm} scored rollouts [{r}, {hi}) in {pred_s:.0f}s and saved")
            del models

    for arm in arms:
        state = states[arm]
        by_update = {}
        for rec in state["refits"].values():
            by_update.update(sums_from_json(rec["sums"]))
        summary = ps.summarise(by_update)
        refits = [{k: v for k, v in state["refits"][str(r)].items() if k != "sums"} for r, _ in steps]
        last = refits[-1]
        predictor = dict(
            settings, params=last["size"]["tree_values"], size_last_refit=last["size"], xgboost=xgboost.__version__,
            lane="kaggle-cpu:" + os.environ["KAGGLE_RUN"] if os.environ.get("KAGGLE_RUN") else "pc-cpu",
            threads=a.threads, tree_method="hist", columns=pt.ARMS[arm],
            reward_target="one squared-error regressor", delta_targets="classifier of the change, most likely class",
            fit_seconds_total=sum(v["fit_seconds"] for v in refits), predict_seconds_total=sum(v["predict_seconds"] for v in refits),
            refits=refits)
        out = os.path.join(a.out_dir, f"{arm}__s{a.seed}.json")
        write_json(out, ps.predictor_record(arm, policy, summary, predictor, prov, tree=True))
        h = summary["headline"]
        log_line(f"{arm} DONE {out}: accuracy {h['success_accuracy']:.4f} recall {h['success_recall']:.4f} "
                 f"mse_ratio {h['reward_mse_ratio']:.4f} exact {h['inv_intr_exact']:.4f}")


if __name__ == "__main__":
    main()
