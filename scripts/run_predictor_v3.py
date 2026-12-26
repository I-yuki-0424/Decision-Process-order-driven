"""E1 arms W0 and W1: the v3 one-step model of TASK-044, trained and scored offline on a transition log (TASK-20261223-046,
docs/experiments/2026-12-23_predictor_ab_oracle_limits). Prequential: rollout u is scored BEFORE it enters the buffer.

  python scripts/run_predictor_v3.py --arm W0 --seed 7400 --log DIR --policy-record translog__s7400.json --out W0__s7400.json

--log: a log directory, or "kaggle" = translog_s<seed>.tar of an attached kernel output (/kaggle/input). --policy-record may be
replaced by the env variable DPOD_POLICY_RECORD (the JSON text). --updates N < 244 is a code check: no result record.
The model, buffer, memory and training code are the methods of `DynaTrainer`; nothing is copied. No achievement bits are read.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline.epa_dyna import DynaTrainer, init_model, model_forward  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, run_provenance, write_json  # noqa: E402
from src.pipeline.epa_translog import MANIFEST, TransLog  # noqa: E402
from src.pipeline.saved_params import params_path, to_numpy, write_params  # noqa: E402

# arm -> (buffer in rollouts, model steps per rollout). Everything else is equal (README.md, E1).
ARMS = {"W0": (8, 16), "W1": (32, 128)}
WM_BATCH, WM_LR, POS_WEIGHT, MEM_DIM = 1024, 1e-3, 10.0, 64


def open_log(path, seed):
    if path == "kaggle":
        tars = glob.glob(f"/kaggle/input/**/translog_s{seed}.tar", recursive=True)
        if tars:
            dest = tempfile.mkdtemp()
            with tarfile.open(tars[0]) as tf:
                tf.extractall(dest, filter="data")
            path = os.path.join(dest, f"s{seed}")
        else:   # Kaggle may have unpacked the tar
            found = glob.glob(f"/kaggle/input/**/s{seed}/{MANIFEST}", recursive=True)
            if not found:
                raise FileNotFoundError(f"no log of seed {seed} under /kaggle/input: {glob.glob('/kaggle/input/*/*')}")
            path = os.path.dirname(found[0])
    log = TransLog(path, verify=True)
    with open(os.path.join(path, MANIFEST), "rb") as f:
        return log, hashlib.sha256(f.read()).hexdigest()


def build(arm, log):
    buf_k, wm_steps = ARMS[arm]
    T, N = log.num_steps, log.num_envs
    cfg = PPOConfig(total_steps=log.n_updates * T * N, num_envs=N, num_steps=T, epochs=4, minibatches=8, lr=1e-3, gamma=0.97, lam=0.625,
                    clip=0.2, ent=0.01, vf=1.0, max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)   # C0 recipe (unused here)
    return DynaTrainer(ARM_BUILDERS["ppo_gru"](ln=True, skip=True, tp_coef=1.0), cfg, model="learned", wm_version=3, wm_mem=MEM_DIM,
                       buf_k=buf_k, wm_steps=wm_steps, wm_batch=WM_BATCH, wm_lr=WM_LR, wm_pos_weight=POS_WEIGHT)


def make_step(tr):
    """One rollout: predictions of the current model, then buffer write and training. Same order as run_reward_head_diag.py, head R_mem."""
    T = tr.cfg.num_steps

    def step(wm, opt, wb, mem0, key, traj, front_cell, u):
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        wb = tr._put(wb, traj, u)
        win, valid = tr._window(wb, u)
        L = tr._window_mem(wm, win, valid, mem0)          # causal: L[t] holds transitions before t only
        p = model_forward(wm, flat(traj["obs"]), flat(traj["act"]), None, flat(1.0 - jnp.exp(L[-T - 1:-1])))
        block = jnp.argmax(p["block"], -1)
        pred = (p["rew"], jnp.argmax(p["inv"], -1), jnp.argmax(p["intr"], -1), block[jnp.arange(block.shape[0]), front_cell])
        wm, opt, loss = tr._fit_mem(wm, opt, win, valid, mem0, key)
        mem0 = tr._next_mem0(tr._window_mem(wm, win, valid, mem0), mem0, u)
        return wm, opt, wb, mem0, pred, loss

    return jax.jit(step, donate_argnums=(0, 1, 2, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--policy-record")
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--save-params", default="", help="directory: also write the final predictor parameters to <--out basename>__params.pkl (src/pipeline/saved_params.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    log, sha = open_log(a.log, a.seed)
    n_up = a.updates or log.n_updates
    full = n_up == ps.N_UPDATES
    policy = None
    if a.policy_record:
        with open(a.policy_record) as f:
            policy = json.load(f)
    elif os.environ.get("DPOD_POLICY_RECORD"):
        policy = json.loads(os.environ["DPOD_POLICY_RECORD"])
    if full:   # fail before training, not after
        if policy is None or policy["per_seed"][0]["seed"] != a.seed or policy["translog"]["manifest_sha256"] != sha:
            raise SystemExit("a full run needs the policy record of this seed and of this log (manifest sha256)")

    tr = build(a.arm, log)
    K, T, N = tr.buf_k, tr.cfg.num_steps, tr.cfg.num_envs
    key = jax.random.PRNGKey(a.seed)
    wm = init_model(jax.random.fold_in(key, 0xD1A), tr.wm_c, tr.wm_hidden, tr.wm_version, tr.cond_dim, tr.mem_dim)
    opt = tr.wm_opt.init(wm)
    params = int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(wm)))
    assert params == tr.model_params
    od = log.rollout(0)["obs"].shape[-1]
    wb = dict(obs=jnp.zeros((K, T, N, od), jnp.bfloat16), nobs=jnp.zeros((K, T, N, od), jnp.bfloat16),
              act=jnp.zeros((K, T, N), jnp.int32), rew=jnp.zeros((K, T, N)), done=jnp.zeros((K, T, N), jnp.bool_))
    mem0 = jnp.zeros((N, MEM_DIM))
    step = make_step(tr)
    print(f"arm={a.arm} seed={a.seed} backend={jax.default_backend()} updates={n_up} buf_k={K} wm_steps={tr.wm_steps} params={params} "
          f"log={sha[:8]} commit={prov['git_commit'][:8]}", flush=True)

    by_update, t0, first_s = {}, time.time(), 0.0
    for u in range(n_up):
        traj = log.rollout(u)
        truth = ps.truth_from_log(log, [u])
        wm, opt, wb, mem0, pred, loss = step(wm, opt, wb, mem0, jax.random.fold_in(key, u), traj,
                                             jnp.asarray(truth["front_cell"]), jnp.int32(u))
        by_update[u] = ps.score_block(truth, *jax.device_get(pred))
        if u == 0:
            first_s = time.time() - t0
        if (u + 1) % 20 == 0 or u == 0 or u + 1 == n_up:
            f = ps.finalise(ps.pool(by_update[i] for i in range(max(0, u - 19), u + 1)))
            print(f"  update {u + 1}/{n_up} t={time.time() - t0:.0f}s loss={float(loss):.3f} mse_ratio={f['reward_mse_ratio']:.3f} "
                  f"exact={f['inv_intr_exact']:.3f} acc={f['success_accuracy']:.3f} recall={f['success_recall']:.3f}", flush=True)
    wall = time.time() - t0
    mem = jax.devices()[0].memory_stats() or {}
    predictor = dict(params=params, buf_k=K, buffer_transitions=K * T * N, buffer_dtype="bfloat16", wm_steps_per_rollout=tr.wm_steps,
                     wm_batch=tr.wm_batch, wm_lr=WM_LR, pos_weight=POS_WEIGHT, mem_dim=MEM_DIM, wm_version=3,
                     memory_window_steps=K * T, wall_seconds=wall, first_update_seconds=first_s, backend=jax.default_backend(),
                     device=prov["device"], lane="kaggle" if os.environ.get("KAGGLE_RUN") else "pc",
                     peak_device_bytes=mem.get("peak_bytes_in_use"))
    if full:
        rec = ps.predictor_record(a.arm, policy, ps.summarise(by_update), predictor, prov)
    else:
        rec = dict(code_check_only=True, updates=n_up, predictor=predictor, provenance=prov, pooled=ps.finalise(ps.pool(by_update.values())))
    write_json(a.out, rec)
    if a.save_params:
        write_params(params_path(a.save_params, a.out),
                     dict(kind="predictor", arm=a.arm, seed=a.seed, updates=n_up, log_sha256=sha, provenance=prov, result_file=os.path.basename(a.out),
                          model=dict(wm_c=tr.wm_c, wm_hidden=tr.wm_hidden, wm_version=tr.wm_version, cond_dim=tr.cond_dim, mem_dim=tr.mem_dim),
                          params=to_numpy(wm)))
    print(f"DONE arm={a.arm} seed={a.seed} wall={wall:.0f}s first_update={first_s:.0f}s peak_bytes={predictor['peak_device_bytes']}")


if __name__ == "__main__":
    main()
