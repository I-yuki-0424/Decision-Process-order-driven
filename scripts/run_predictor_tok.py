"""E1 arm W2 (docs/experiments/2026-12-23_predictor_ab_oracle_limits; protocol diag-predictor-ab, never EP-A, never a gate).

  python scripts/run_predictor_tok.py --seed 7400 --log-dir DIR/s7400 --policy-record DIR/translog__s7400.json --out W2__s7400.json
  On Kaggle (--kernel-source bfloat16/dpod-t046-e1log) without --log-dir / --policy-record: the log is found under /kaggle/input, the
  record is the env variable DPOD_POLICY_RECORD (JSON text, written by E1_jobs/make_w2_jobs.py).

The tokenised model (src/model/token_world_model.py) learns offline from the E1 transition log, prequentially: rollout u is scored by the
parameters trained on rollouts < u, then 128 model steps x 1024 transitions follow on the last 32 rollouts. First 200+ steps are timed on
throw-away parameters; above --max-step-seconds the run stops and --out gets the timing only (status "not_run").
A checkpoint is written every --ckpt-every updates; --resume continues it; --stop-after N ends cleanly after N updates of this call.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import pickle
import sys
import tarfile
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.model import token_world_model as tw  # noqa: E402
from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline.epa_harness import run_provenance, write_json  # noqa: E402
from src.pipeline.epa_translog import MANIFEST, TransLog  # noqa: E402
from src.pipeline.saved_params import params_path, to_numpy, write_params  # noqa: E402

IMAGINATION = range(49, 73)   # rollouts between 200,704 and 299,008 transitions
FIELDS = [(pre + k, src + k) for pre, src in (("", "obs_"), ("n_", "nobs_")) for k in tw.PARTS] + [(k, k) for k in ("act", "rew", "done")]


def find_inputs(a):
    """(log directory, policy record of the E1 log run)."""
    log_dir, rec = a.log_dir, a.policy_record and json.load(open(a.policy_record))
    if not log_dir:
        tars = glob.glob(f"/kaggle/input/**/translog_s{a.seed}.tar", recursive=True)
        if tars:
            with tarfile.open(tars[0]) as tf:
                tf.extractall("/tmp/translog", filter="data")
        found = glob.glob(f"/tmp/translog/s{a.seed}/{MANIFEST}") or glob.glob(f"/kaggle/input/**/s{a.seed}/{MANIFEST}", recursive=True)
        if not found:   # Kaggle may have unpacked the tar: both forms are searched
            raise SystemExit(f"no log of seed {a.seed} under /kaggle/input: {glob.glob('/kaggle/input/*/*')}")
        log_dir = os.path.dirname(found[0])
    rec = rec or json.loads(os.environ["DPOD_POLICY_RECORD"])
    with open(os.path.join(log_dir, MANIFEST), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != rec["translog"]["manifest_sha256"] or rec["per_seed"][0]["seed"] != a.seed:
        raise SystemExit("log and policy record do not belong together")
    return log_dir, rec


def window(log, u, K):
    """Rollouts u-K+1 .. u in time order, padded at the front, and the mask of steps that exist."""
    lo = max(0, u - K + 1)
    pad = (K - (u + 1 - lo)) * log.num_steps
    win = {}
    for k, src in FIELDS:
        x = np.asarray(log.arr[src][lo:u + 1])
        x = x.reshape((-1,) + x.shape[2:])
        win[k] = np.concatenate([np.zeros((pad,) + x.shape[1:], x.dtype), x])
    return jax.device_put((win, np.arange(K * log.num_steps) >= pad))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--policy-record", default="")
    ap.add_argument("--wm-steps", type=int, default=128)
    ap.add_argument("--buf-k", type=int, default=32)
    ap.add_argument("--max-step-seconds", type=float, default=0.4)
    ap.add_argument("--timing-steps", type=int, default=200, help="rounded up to whole calls of --wm-steps, at least 2 calls")
    ap.add_argument("--ckpt", default="", help="checkpoint file; default OUT + .ckpt")
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=0, help="end cleanly after this many updates of this call (0 = run to the end)")
    ap.add_argument("--save-params", default="", help="directory: also write the final predictor parameters to <--out basename>__params.pkl (src/pipeline/saved_params.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed < 1000:
        raise SystemExit("diagnostics use tuning seeds >= 1000")
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    log_dir, policy = find_inputs(a)
    log = TransLog(log_dir, verify=True)
    T, N, K = log.num_steps, log.num_envs, a.buf_k
    settings = dict(wm_steps=a.wm_steps, transitions_per_step=1024, sequences=64, ctx=tw.CTX, buf_k=K, lr=1e-3, warmup_steps=200, clip=1.0,
                    optimizer="adam", dim=tw.DIM, heads=tw.HEADS, layers=tw.LAYERS, mem_dim=tw.MEM, pos_weight=10.0, dtype="float32", score_stride=4)
    lane = "kaggle:" + os.environ["KAGGLE_RUN"] if os.environ.get("KAGGLE_RUN") else "pc"
    ident = dict(settings=settings, seed=a.seed, log=policy["translog"]["manifest_sha256"], code=prov["code_sha256"])
    ckpt = a.ckpt or a.out + ".ckpt"
    os.makedirs(os.path.dirname(os.path.abspath(ckpt)), exist_ok=True)
    opt = tw.make_optimizer()
    fit = jax.jit(lambda *x: tw.fit(*x, opt))
    predict = jax.jit(lambda m, win, valid, mem0: tw.predict_last(m, win, valid, mem0, T))
    next_mem0 = jax.jit(lambda m, win, valid, mem0: tw.window_memory_chunked(m, win, valid, mem0)[T])
    key = jax.random.PRNGKey(a.seed)
    m = tw.init_token_model(jax.random.fold_in(key, 0x702))
    params = tw.param_count(m)
    print(f"backend={jax.default_backend()} device={jax.devices()[0].device_kind} params={params} commit={prov['git_commit'][:8]} "
          f"updates={log.n_updates}", flush=True)

    if a.resume and os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            st = pickle.load(f)
        if st["ident"] != ident:
            raise SystemExit("the checkpoint belongs to another configuration, log or code version")
        print(f"resumed after update {st['u']}", flush=True)
    else:
        # timing gate: throw-away parameters on a full window, first call = compilation
        win, valid = window(log, K - 1, K)
        q, o, mem0 = tw.init_token_model(jax.random.fold_in(key, 0x71)), None, jnp.zeros((N, tw.MEM))
        o, calls, secs = opt.init(q), max(2, math.ceil(a.timing_steps / a.wm_steps)), []
        for i in range(calls + 1):
            t0 = time.time()
            q, o, losses = jax.block_until_ready(fit(q, o, win, valid, mem0, jax.random.split(jax.random.fold_in(key, i), a.wm_steps)))
            secs.append(time.time() - t0)
        timing = dict(steps=calls * a.wm_steps, seconds_per_step=sum(secs[1:]) / (calls * a.wm_steps), first_call_seconds=secs[0],
                      device=jax.devices()[0].device_kind, lane=lane, limit=a.max_step_seconds)
        print("TIMING", json.dumps(timing), "losses", float(losses[0]), float(losses[-1]), flush=True)
        del q, o, win, valid
        if timing["seconds_per_step"] > a.max_step_seconds:
            write_json(a.out, dict(status="not_run", reason="timing gate", arm="W2", seed=a.seed, params=params, timing=timing, settings=settings,
                                   provenance=prov))
            print("STOP: above the limit, W2 is not run")
            return
        st = dict(ident=ident, timing=timing, u=0, m=m, opt=opt.init(m), mem0=mem0, sums={}, losses=[], train_s=0.0, score_s=0.0)

    def save():
        with open(ckpt + ".tmp", "wb") as f:
            pickle.dump(jax.device_get(st), f)
        os.replace(ckpt + ".tmp", ckpt)

    done_here = 0
    for u in range(st["u"], log.n_updates):
        win, valid = window(log, u, K)
        t0 = time.time()
        p = jax.device_get(predict(st["m"], win, valid, st["mem0"]))   # before training on rollout u
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])
        truth = ps.truth_from_log(log, [u])
        st["sums"][u] = ps.score_block(truth, flat(p["rew"]), flat(p["inv"]), flat(p["intr"]), flat(p["block"])[np.arange(T * N), truth["front_cell"]])
        t1 = time.time()
        ks = jax.random.split(jax.random.fold_in(key, 1000 + u), a.wm_steps)
        st["m"], st["opt"], losses = fit(st["m"], st["opt"], win, valid, st["mem0"], ks)
        if u + 1 >= K:   # the next window starts one rollout later
            st["mem0"] = next_mem0(st["m"], win, valid, st["mem0"])
        losses = np.asarray(losses)
        jax.block_until_ready(st["mem0"])
        st["score_s"] += t1 - t0
        st["train_s"] += time.time() - t1
        if not np.isfinite(losses).all():
            write_json(a.out, dict(status="failed", reason="loss is not finite", arm="W2", seed=a.seed, update=u, provenance=prov,
                                   losses=[float(x) for x in st["losses"][-20:]]))
            raise SystemExit(f"FAILED: loss not finite in update {u}")
        st["losses"].append(float(losses.mean()))
        st["u"] = u + 1
        done_here += 1
        if (u + 1) % 10 == 0 or u + 1 == log.n_updates:
            f = ps.finalise(ps.pool(st["sums"][i] for i in range(max(0, u - 9), u + 1)))
            print(f"  update {u + 1}/{log.n_updates} train={st['train_s']:.0f}s score={st['score_s']:.0f}s loss={st['losses'][-1]:.3f} "
                  f"acc={f['success_accuracy']:.4f} recall={f['success_recall']:.4f} mse={f['reward_mse_ratio']:.3f} exact={f['inv_intr_exact']:.4f}", flush=True)
        stop = a.stop_after and done_here >= a.stop_after and u + 1 < log.n_updates
        if (u + 1) % a.ckpt_every == 0 or stop or u + 1 == log.n_updates:
            save()
        if stop:
            print(f"STOPPED cleanly after update {u + 1}; continue with --resume")
            return

    brief = lambda f: {k: v for k, v in f.items() if k != "flags"}
    if log.n_updates < ps.N_UPDATES:
        raise SystemExit("short log: no headline")
    summary = ps.summarise(st["sums"])
    summary["imagination_start_200k_300k"] = brief(ps.finalise(ps.pool(st["sums"][u] for u in IMAGINATION)))
    summary["whole_log"] = brief(ps.finalise(ps.pool(st["sums"].values())))
    stats = jax.devices()[0].memory_stats() or {}
    predictor = dict(settings=settings, params=params, model_steps=log.n_updates * a.wm_steps, timing=st["timing"], train_seconds=st["train_s"],
                     score_seconds=st["score_s"], peak_gpu_bytes=stats.get("peak_bytes_in_use"), lane=lane, device=jax.devices()[0].device_kind,
                     loss_by_10_updates=[float(np.mean(st["losses"][i:i + 10])) for i in range(0, log.n_updates, 10)])
    write_json(a.out, ps.predictor_record("W2", policy, summary, predictor, prov))
    if a.save_params:
        write_params(params_path(a.save_params, a.out),
                     dict(kind="predictor", arm="W2", seed=a.seed, updates=log.n_updates, log_sha256=ident["log"], provenance=prov,
                          result_file=os.path.basename(a.out), model=settings, params=to_numpy(st["m"])))
    h = summary["headline"]
    print(f"DONE W2 s{a.seed} acc={h['success_accuracy']:.4f} mse={h['reward_mse_ratio']:.4f} exact={h['inv_intr_exact']:.4f} "
          f"recall={h['success_recall']:.4f} train={st['train_s']:.0f}s")


if __name__ == "__main__":
    main()
