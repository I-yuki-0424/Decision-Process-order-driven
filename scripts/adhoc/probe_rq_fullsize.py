"""TASK-047 r3: memory and speed of the RQ learner with the replay buffer of a full 999,424-step run. Not a result file, no metric.

  python scripts/adhoc/probe_rq_fullsize.py --seed 7590 --out probe.json

Fills the registered buffer with real transitions (uniformly random actions, 244 collections), then times, for every
update-to-data level, one phase with compilation and further phases without, plus the refresh sweep over the whole buffer.
"""
import argparse
import json
import sys
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline.epa_rq import RQConfig, RQTrainer  # noqa: E402


def timed(fn, *args):
    t = time.time()
    out = jax.block_until_ready(fn(*args))
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--phases", type=int, default=3, help="timed phases per level after the compiling one")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = jax.random.PRNGKey(a.seed)
    tr = RQTrainer(RQConfig(total_steps=a.steps))
    learner, actor, buf = tr.init(key)
    size = lambda t: int(sum(x.nbytes for x in jax.tree_util.tree_leaves(t)))
    rec = dict(backend=jax.default_backend(), device=str(jax.devices()[0].device_kind), collections=tr.n_updates,
               env_steps=tr.env_steps_total, buffer_bytes=size(buf), learner_bytes=size(learner))
    secs = []
    for c in range(1, tr.n_updates + 1):
        (buf, actor, _, bad), s = timed(tr.collect, learner["params"], buf, actor, c, 0.05, True, jax.random.fold_in(key, c))
        if int(bad):
            raise ValueError(f"collection {c}: {int(bad)} values do not decode")
        secs.append(s)
    rec.update(collect_first_s=secs[0], collect_steady_s=float(np.median(secs[1:])))
    print(rec, flush=True)
    filled, rec["levels"] = tr.n_updates * tr.cfg.num_steps, {}
    for utd in (8, 32, 128):
        t = RQTrainer(RQConfig(total_steps=a.steps, utd=utd))
        s, secs = learner, []
        for i in range(a.phases + 1):
            (s, m), sec = timed(t.learn, s, buf, filled, t.cfg.lr, jax.random.fold_in(key, 1000 + i))
            secs.append(sec)
        rec["levels"][utd] = dict(opt_steps=t.opt_steps_per_phase, first_s=secs[0], phase_s=secs[1:],
                                  ms_per_opt_step=1000 * float(np.median(secs[1:])) / t.opt_steps_per_phase,
                                  finite=bool(np.isfinite(np.asarray(m)).all()))
        print(utd, rec["levels"][utd], flush=True)
    secs = []
    for _ in range(3):
        (buf, _), sec = timed(tr.refresh, learner["params"], buf, tr.n_updates)
        secs.append(sec)
    rec.update(refresh_first_s=secs[0], refresh_full_s=secs[1:])
    mem = jax.devices()[0].memory_stats() or {}
    rec.update({k: mem.get(k) for k in ("peak_bytes_in_use", "bytes_limit")})
    print(rec, flush=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
