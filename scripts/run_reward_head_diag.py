"""Offline comparison of Dyna reward heads on real rollouts (docs/experiments/2026-12-22_reward_memory; label oracle-diag-reward-heads).

  python scripts/run_reward_head_diag.py --seed 7190 --steps 1000000 --out DIR/heads__s7190.json

Trains the plain GRU-TP policy (C0 recipe, no imagination) and, on its rollouts, five one-step models that differ only in the reward head.
Every head is scored on the next real rollout BEFORE training on it. The R_oracle* heads also read the env's true per-episode
achievement vector: an upper bound that measures missing information, never a candidate; `DynaTrainer` cannot be configured to use it.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, ".")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from src.model.epa_policies import ARM_BUILDERS  # noqa: E402
from src.pipeline.epa_dyna import EVENT_R, REW_BINS, DynaTrainer, init_model, model_forward  # noqa: E402
from src.pipeline.epa_harness import PPOConfig, Trainer, curve_summary, diag_summary, make_record, run_provenance, write_json  # noqa: E402
from src.pipeline.saved_params import params_path, to_numpy, write_params  # noqa: E402

N_ACH, BINS = 22, 100
# head -> (model version, conditioning width of the v2 input path, memory width, network that builds the memory, buffer key for h, for mem)
HEADS = {"R_v2": (2, 0, 0, False, None, None), "R_B": (3, 0, 0, False, None, None), "R_mem": (3, 0, 64, True, None, "window"),
         "R_oracle": (3, 0, N_ACH, False, None, "ach"), "R_oracle_v2": (2, N_ACH, 0, False, "ach", None)}
SCALARS = ("n", "events", "pred_on_events", "tp", "fp", "fn", "sq_err", "sq_zero", "pred_sum", "rew_sum")


def score(m, d, h, mem):
    """Sums over one held-out rollout: SCALARS, histograms of P(event) on non-events / events, per-achievement predicted reward and count
    (steps that unlocked exactly one achievement; the true vector is used to group the results, not as an input)."""
    p = model_forward(m, d["obs"], d["act"], h, mem)
    pe = jax.nn.sigmoid(p["ev"]) if "ev" in p else (jax.nn.softmax(p["rew_logits"]) * (REW_BINS >= EVENT_R - 1e-4)).sum(-1)
    r, ev = d["rew"], (d["rew"] >= EVENT_R).astype(jnp.float32)
    hit = (pe > 0.5).astype(jnp.float32)
    s = jnp.stack([jnp.float32(r.shape[0]), ev.sum(), (p["rew"] * ev).sum(), (hit * ev).sum(), (hit * (1 - ev)).sum(), ((1 - hit) * ev).sum(),
                   ((p["rew"] - r) ** 2).sum(), (r ** 2).sum(), p["rew"].sum(), r.sum()])
    b = jnp.clip((pe * BINS).astype(jnp.int32), 0, BINS - 1)
    hist = jnp.stack([jnp.zeros(BINS).at[b].add(1 - ev), jnp.zeros(BINS).at[b].add(ev)])
    one = d["new"] * (d["new"].sum(-1, keepdims=True) == 1)
    return dict(s=s, hist=hist, ach=jnp.stack([(one * p["rew"][:, None]).sum(0), one.sum(0)]))


class HeadDiagTrainer(DynaTrainer):
    """GRU-TP training without imagination (im_start=1) that also trains and scores every head of HEADS on the same rollouts."""

    def __init__(self, arm, cfg, **kw):
        # model="hybrid" only makes the rollout keep the env states, from which the true achievement vector is read
        super().__init__(arm, cfg, model="hybrid", im_h=1, im_envs=64, im_start=1.0, wm_version=3, wm_mem=64, **kw)

    def init(self, key):
        st = super().init(key)
        for k in ("wm", "wm_opt"):
            del st[k]
        K, T, N = self.buf_k, self.cfg.num_steps, self.cfg.num_envs
        st["wb"]["ach"] = jnp.zeros((K, T, N, N_ACH), jnp.bfloat16)
        km = jax.random.fold_in(key, 0xD1A)   # same init key for every head, so the shared parts start equal
        st["heads"] = {}
        for name, (ver, cd, md, net, _, _) in HEADS.items():
            m = init_model(km, self.wm_c, self.wm_hidden, ver, cd, md, net)
            st["heads"][name] = (m, self.wm_opt.init(m))
        return st

    def _update(self, st0):
        st, stats = Trainer._update(self, st0)
        traj, T, u = self._traj, self.cfg.num_steps, st0["u"]
        ach = self._traj_env.achievements.astype(jnp.float32)   # BEFORE each step
        traj = dict(traj, ach=ach)
        # achievements unlocked by step t = change to the state before t+1; unknown for the last step and for steps that ended an episode
        new = jnp.concatenate([jnp.maximum(ach[1:] - ach[:-1], 0.0) * (1.0 - traj["done"][:-1, :, None]), jnp.zeros_like(ach[:1])], 0)
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        d = dict({k: flat(traj[k]) for k in ("obs", "act", "rew")}, new=flat(new))
        wb = self._put(st0["wb"], traj, u)
        win, valid = self._window(wb, u)
        key, km = jax.random.split(st["key"])
        heads, out, mem0 = {}, {}, st0["mem0"]
        for i, (name, (_, _, _, _, hk, mk)) in enumerate(HEADS.items()):
            m, o = st0["heads"][name]
            k = jax.random.fold_in(km, i)
            src = lambda kk: flat(traj[kk]) if kk else None
            if mk == "window":
                L = self._window_mem(m, win, valid, mem0)
                out[name] = score(m, d, None, flat(1.0 - jnp.exp(L[-T - 1:-1])))
                m, o, _ = self._fit_mem(m, o, {kk: win[kk] for kk in win if kk != "ach"}, valid, mem0, k)
                mem0 = self._next_mem0(self._window_mem(m, win, valid, mem0), mem0, u)
            else:
                out[name] = score(m, d, src(hk), src(mk))
                m, o, _ = self._fit(m, o, wb, u, k, h_key=hk, mem_key=mk)
            heads[name] = (m, o)
        return dict(st, key=key, wb=wb, heads=heads, mem0=mem0), (stats, out)


def average_precision(hist):
    """AP from the histograms of P(event) (ties inside a bin are resolved as one threshold)."""
    neg, pos = hist[0][::-1].cumsum(), hist[1][::-1].cumsum()
    if pos[-1] == 0:
        return float("nan")
    prec = pos / np.maximum(pos + neg, 1)
    return float((np.diff(np.concatenate([[0.0], pos / pos[-1]])) * prec).sum())


def reduce_head(parts):
    s = dict(zip(SCALARS, np.sum([p["s"] for p in parts], 0).astype(float)))
    ach = np.sum([p["ach"] for p in parts], 0)
    div = lambda a, b: float(a / b) if b else float("nan")
    return dict(steps=s["n"], events=s["events"], reward_on_events=div(s["pred_on_events"], s["events"]), precision=div(s["tp"], s["tp"] + s["fp"]),
                recall=div(s["tp"], s["tp"] + s["fn"]), average_precision=average_precision(np.sum([p["hist"] for p in parts], 0)),
                mse=div(s["sq_err"], s["n"]), mse_zero=div(s["sq_zero"], s["n"]), mse_ratio=div(s["sq_err"], s["sq_zero"]),
                mean_pred=div(s["pred_sum"], s["n"]), mean_reward=div(s["rew_sum"], s["n"]),
                per_achievement=[dict(events=float(c), reward_pred=div(a, c)) for a, c in ach.T])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--save-params", default="", help="directory: also write the final policy parameters and the model of every head to <--out basename>__params.pkl (src/pipeline/saved_params.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed < 1000:
        raise SystemExit("diagnostics use tuning seeds >= 1000")
    prov = run_provenance(extra_files=[os.path.relpath(__file__)])
    kw = dict(ln=True, skip=True, tp_coef=1.0)
    arm = ARM_BUILDERS["ppo_gru"](**kw)
    cfg = PPOConfig(total_steps=a.steps, num_envs=a.num_envs, num_steps=a.num_steps, epochs=4, minibatches=8, lr=1e-3, gamma=0.97, lam=0.625,
                    clip=0.2, ent=0.01, vf=1.0, max_grad_norm=0.5, value_norm=0.99, adv_norm="batch", warmup=0.05)   # C0 recipe
    tr = HeadDiagTrainer(arm, cfg, wm_steps=16)
    print(f"heads={list(HEADS)} backend={jax.default_backend()} updates={tr.n_updates} commit={prov['git_commit'][:8]}", flush=True)
    t0 = time.time()
    st = tr.init(jax.random.PRNGKey(a.seed))
    n_par = {k: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(v[0]))) for k, v in st["heads"].items()}
    curve, logs = [], []
    for u in range(tr.n_updates):
        st, (s, out) = tr.update(st)
        curve.append(np.asarray(s))
        logs.append(jax.device_get(out))
        if (u + 1) % 20 == 0:
            print(f"  update {u + 1}/{tr.n_updates} t={time.time() - t0:.0f}s " + " ".join(
                f"{k}:{r['reward_on_events']:.2f}/{r['mse_ratio']:.2f}" for k in HEADS for r in [reduce_head([x[k] for x in logs[-20:]])]), flush=True)
    train_s, curve = time.time() - t0, np.stack(curve)
    if a.save_params:
        write_params(params_path(a.save_params, a.out),
                     dict(kind="policy", arm_key="ppo_gru", arm_kwargs=kw, arm=arm.name, config=cfg._asdict(), seed=a.seed, test_seed=a.seed,
                          role="diag", provenance=prov, result_file=os.path.basename(a.out), params=to_numpy(st["params"]),
                          reward_heads={k: to_numpy(v[0]) for k, v in st["heads"].items()}))
    ev = tr.evaluate(st["params"], a.seed, a.eval_envs)
    tail = int(np.ceil(0.7 * len(logs)))
    bins = np.array_split(np.arange(len(logs)), min(10, len(logs)))
    short = ("events", "reward_on_events", "precision", "recall", "average_precision", "mse_ratio")
    heads = {k: dict(params_model=n_par[k], oracle_input=k.startswith("R_oracle"), last30=reduce_head([x[k] for x in logs[tail:]]),
                     curve=[{q: v for q, v in reduce_head([logs[i][k] for i in b]).items() if q in short} for b in bins]) for k in HEADS}
    total, dep = arm.param_counts(st["params"])
    row = dict(seed=a.seed, test_seed=a.seed, reward_pct=ev["reward_pct"], score_pct=ev["score_pct"], eval_episodes=ev["eval_episodes"],
               eval_censored=ev["eval_censored"], eval_mean_length=ev["eval_mean_length"], achievement_rates_pct=ev["achievement_rates_pct"],
               train_curve_return=curve_summary(curve), train_diag=diag_summary(curve), train_seconds=train_s, reward_heads=heads)
    rec = make_record(arm.name + "+rewheads_oracle_diag", "ppo_gru", kw, dict(cfg._asdict(), wm_steps_per_update=tr.wm_steps, wm_batch=tr.wm_batch),
                      [row], "diag", "oracle-diag-reward-heads", tr.env_steps_total, total, dep, "c1a reward memory", prov["git_commit"], provenance=prov)
    rec["gate_eligible"] = False
    write_json(a.out, rec)
    for k, v in heads.items():
        r = v["last30"]
        print(f"{k:12s} on_events={r['reward_on_events']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} AP={r['average_precision']:.3f} mse_ratio={r['mse_ratio']:.3f}")
    print(f"DONE policy reward_pct={ev['reward_pct']:.2f} train={train_s:.0f}s")


if __name__ == "__main__":
    main()
