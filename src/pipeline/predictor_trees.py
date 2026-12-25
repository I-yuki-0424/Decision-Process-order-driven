"""E1 tree arms X0 / X1 (TASK-20261223-046, docs/experiments/2026-12-23_predictor_ab_oracle_limits): features, refit plan, fit, predict.

numpy / scipy only at import; xgboost is imported inside `fit` and `predict`, so features and plan are testable without it.

X0 = the raw 1345-d observation + one-hot action, stored as uint8 (counts instead of count / 10, light level as round(255 x)).
X1 = X0 + the cell in front, per-class counts of the view and latch features of the episode (P5: admissible (owner ruling 2026-12-26)).
Matrices are CSR: a zero of a BINARY column is not stored (xgboost "missing", the same partition as 0 for a 0/1 column), a zero
of any other column is stored, so its splits are the ordinary ordered ones.

Targets: reward (one squared-error regressor, its output is the expected value), the change of each inventory / intrinsics count
and the class of the front cell after the action (classifiers, most likely class). Steps that end an episode carry the next
episode's observation, so they have weight 0 in every target but the reward.
"""
import json
import time

import numpy as np
import scipy.sparse as sp

from src.pipeline import predictor_scoring as ps
from src.pipeline.epa_translog import NB, NCELL, NINT, NINV, NM, NTAIL

N_ACT = len(ps.ACTIONS)
NSLOT = NINV + NINT
MOBS = ("zombie", "cow", "skeleton", "arrow")
LABEL_X1 = "P5: admissible (owner ruling 2026-12-26)"
REFIT_AT = (50_000, 100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 700_000, 800_000, 900_000)
NBASE = NCELL * (NB + NM) + NSLOT + NTAIL + N_ACT            # 1362
NREL = (NB + NM) + (NB + NM)                                  # 42: front cell one-hot, counts of the view
NLATCH = 2 * NSLOT + N_ACT                                    # 49
ARMS = {"X0": NBASE, "X1": NBASE + NREL + NLATCH}
TARGETS = ("reward",) + tuple("inv_" + k for k in ps.INV) + tuple("intr_" + k for k in ps.INTR) + ("front",)


def feature_names():
    """Names of the X1 columns; the first NBASE are the X0 columns."""
    cell = [f"cell({r},{c}):{k}" for r in range(ps.GH) for c in range(ps.GW) for k in ps.CLASSES + tuple("mob_" + m for m in MOBS)]
    return (cell + ["inv:" + k for k in ps.INV] + ["intr:" + k for k in ps.INTR]
            + ["dir:left", "dir:right", "dir:up", "dir:down", "light", "sleeping"] + ["action:" + a for a in ps.ACTIONS]
            + ["front:" + k for k in ps.CLASSES] + ["front_mob:" + m for m in MOBS]
            + ["count:" + k for k in ps.CLASSES] + ["count_mob:" + m for m in MOBS]
            + ["has_increased:" + k for k in ps.INV + ps.INTR] + ["has_decreased:" + k for k in ps.INV + ps.INTR]
            + ["inventory_changed_after:" + a for a in ps.ACTIONS])


def binary_columns():
    """bool (ARMS['X1'],): True where the column only takes 0 / 1."""
    out = np.ones(ARMS["X1"], bool)
    grid = NCELL * (NB + NM)
    out[grid:grid + NSLOT] = False                            # counts
    out[grid + NSLOT + 4] = False                             # light level
    out[NBASE + NB + NM:NBASE + NREL] = False                 # counts of the view
    return out


# ---- features (from the agent's own observations and actions only) -----------------------------------------------------
def base_features(block, mob, inv, intr, tail, act):
    """block (N, 63), mob (N, 63, 4) 0/1, inv (N, 12), intr (N, 4), tail (N, 6) float, act (N,) -> uint8 (N, NBASE)."""
    n = len(act)
    out = np.zeros((n, NBASE), np.uint8)
    grid = out[:, :NCELL * (NB + NM)].reshape(n, NCELL, NB + NM)
    np.put_along_axis(grid, np.asarray(block, np.intp)[..., None], 1, -1)
    grid[..., NB:] = mob
    i = NCELL * (NB + NM)
    out[:, i:i + NINV] = inv
    out[:, i + NINV:i + NSLOT] = intr
    i += NSLOT
    out[:, i:i + 4] = tail[:, :4] > 0.5
    out[:, i + 4] = np.rint(np.clip(tail[:, 4], 0.0, 1.0) * 255.0)
    out[:, i + 5] = tail[:, 5] > 0.5
    out[np.arange(n), i + NTAIL + np.asarray(act, np.intp)] = 1
    return out


def relational_features(block, mob, tail):
    """(N, 42): class and mob flags of the cell in front (direction bits of THIS observation), then the counts of the view."""
    n = len(block)
    rows = np.arange(n)
    cell = ps.FRONT[np.asarray(tail)[:, :4].argmax(1)]
    out = np.zeros((n, NREL), np.uint8)
    out[rows, np.asarray(block)[rows, cell]] = 1
    out[:, NB:NB + NM] = np.asarray(mob)[rows, cell]
    for k in range(NB):
        out[:, NB + NM + k] = (np.asarray(block) == k).sum(1)
    out[:, NB + NM + NB:] = np.asarray(mob).sum(1)
    return out


def latch_features(inv0, intr0, inv1, intr1, act, done, n_envs):
    """Flat arrays in (step, env) order, env fastest -> uint8 (len, NLATCH). Row t of an env uses only its transitions BEFORE t of
    the same episode: "count k has increased", "has decreased", "action a was followed by a change of the inventory"."""
    lead = (-1, n_envs)
    d = np.concatenate([np.asarray(inv1, np.int16) - inv0, np.asarray(intr1, np.int16) - intr0], 1)
    d = d.reshape(lead + (NSLOT,))
    act, done = np.asarray(act, np.intp).reshape(lead), np.asarray(done, bool).reshape(lead)
    now = np.concatenate([d > 0, d < 0, np.eye(N_ACT, dtype=bool)[act] & (d[..., :NINV] != 0).any(-1, keepdims=True)], -1)
    out = np.zeros(now.shape, np.uint8)
    state = np.zeros((n_envs, NLATCH), bool)
    for t in range(len(act)):
        out[t] = state
        state = (state | now[t]) & ~done[t][:, None]          # the episode's last transition clears it
    return out.reshape(-1, NLATCH)


def to_csr(dense, binary):
    """uint8 (n, F) -> CSR that stores every value except the zeros of the `binary` columns."""
    keep = (dense != 0) | ~binary
    indptr = np.zeros(len(dense) + 1, np.int64)
    np.cumsum(keep.sum(1), out=indptr[1:])
    cols = np.broadcast_to(np.arange(dense.shape[1], dtype=np.int32), dense.shape)[keep]
    return sp.csr_matrix((dense[keep], cols, indptr), shape=dense.shape)


def build_matrices(log, truth, arms, chunk=4):
    """{arm: CSR over all transitions of the log in (update, t, env) order}. `truth` = ps.truth_from_log over all updates.
    Only `obs_*`, `act` and, for the latches, past counts and `done` are read."""
    a, per = log.arr, log.num_steps * log.num_envs
    binary = binary_columns()
    latch = None
    if "X1" in arms:
        latch = latch_features(truth["inv0"], truth["intr0"], truth["inv1"], truth["intr1"], truth["act"], truth["done"],
                               log.num_envs)
    parts = {arm: [] for arm in arms}
    for u0 in range(0, log.n_updates, chunk):
        u1 = min(u0 + chunk, log.n_updates)
        get = lambda k: (lambda x: x.reshape((-1,) + x.shape[3:]))(np.asarray(a[k][u0:u1]))
        block, tail = get("obs_block"), get("obs_tail")
        mob = np.unpackbits(get("obs_mob"), axis=-1, count=NCELL * NM).reshape(-1, NCELL, NM)
        base = to_csr(base_features(block, mob, get("obs_inv"), get("obs_intr"), tail, get("act")), binary[:NBASE])
        if "X0" in arms:
            parts["X0"].append(base)
        if "X1" in arms:
            extra = np.concatenate([relational_features(block, mob, tail), latch[u0 * per:u1 * per]], 1)
            parts["X1"].append(sp.hstack([base, to_csr(extra, binary[NBASE:])], format="csr", dtype=np.uint8))
    return {arm: sp.vstack(p, format="csr", dtype=np.uint8) for arm, p in parts.items()}


def targets(truth):
    """{name: (int or float array, weight)} of TARGETS."""
    live = (~truth["done"]).astype(np.float32)
    out = dict(reward=(truth["rew"].astype(np.float32), np.ones(len(live), np.float32)))
    for j, k in enumerate(ps.INV):
        out["inv_" + k] = (truth["inv1"][:, j] - truth["inv0"][:, j], live)
    for j, k in enumerate(ps.INTR):
        out["intr_" + k] = (truth["intr1"][:, j] - truth["intr0"][:, j], live)
    out["front"] = (truth["front1"], live)
    return out


# ---- refit plan -------------------------------------------------------------------------------------------------------
def plan(refit_at=REFIT_AT, n_updates=ps.N_UPDATES):
    """[(r, hi)]: the model of one refit is fitted on the rollouts [0, r) and scores the rollouts [r, hi)."""
    r = [ps.rollout_of(c) for c in refit_at]
    if r != sorted(set(r)) or not r or r[0] <= 0 or r[-1] >= n_updates:
        raise ValueError(f"bad refit points {r}")
    return list(zip(r, r[1:] + [n_updates]))


# ---- fit / predict ----------------------------------------------------------------------------------------------------
def fit(x, y, rounds, params, nthread):
    """x = CSR of the training rows, y = targets() of the same rows -> {name: dict(classes, booster | None, seconds)}."""
    import xgboost as xgb
    t0 = time.time()
    data = xgb.QuantileDMatrix(x, nthread=nthread, max_bin=params.get("max_bin", 256))
    out = dict(_matrix=dict(seconds=time.time() - t0))
    base = dict(params, tree_method="hist", nthread=nthread)
    for name in TARGETS:
        t0 = time.time()
        label, weight = y[name]
        classes = None
        if name == "reward":
            p = dict(base, objective="reg:squarederror")
        else:
            classes = np.unique(label[weight > 0])
            if len(classes) == 1:                              # never varied in the training rows: a constant
                out[name] = dict(classes=classes, booster=None, seconds=0.0)
                continue
            label = np.minimum(np.searchsorted(classes, label), len(classes) - 1)   # weight-0 rows may hold other values
            p = dict(base, objective="binary:logistic") if len(classes) == 2 else dict(base, objective="multi:softprob",
                                                                                       num_class=len(classes))
        data.set_label(label)
        data.set_weight(weight)
        booster = xgb.train(p, data, rounds)
        out[name] = dict(classes=classes, booster=booster, seconds=time.time() - t0)
    return out


def predict(models, x, nthread):
    """-> dict(reward (n,), inv (n, 12), intr (n, 4) changes, front (n,) class): the arguments of ps.score_block(deltas=True)."""
    n = x.shape[0]
    pred = {}
    for name in TARGETS:
        m = models[name]
        if m["booster"] is None:
            pred[name] = np.full(n, m["classes"][0])
            continue
        m["booster"].set_param(dict(nthread=nthread))
        p = m["booster"].inplace_predict(x)
        if name == "reward":
            pred[name] = p.astype(np.float64)
        else:
            i = (p > 0.5).astype(np.int64) if p.ndim == 1 else p.argmax(1)
            pred[name] = m["classes"][i]
    return dict(reward=pred["reward"], inv=np.stack([pred["inv_" + k] for k in ps.INV], 1),
                intr=np.stack([pred["intr_" + k] for k in ps.INTR], 1), front=pred["front"])


def tree_size(models):
    """Trees, splits and leaves over all targets; tree_values = 2 per split + 1 per leaf (README "Parameter count")."""
    trees = splits = leaves = 0
    for name in TARGETS:
        b = models[name]["booster"]
        if b is None:
            continue
        for t in json.loads(bytes(b.save_raw("json")))["learner"]["gradient_booster"]["model"]["trees"]:
            left = t["left_children"]
            n_leaf = sum(c == -1 for c in left)
            trees, leaves, splits = trees + 1, leaves + n_leaf, splits + len(left) - n_leaf
    return dict(trees=trees, splits=splits, leaves=leaves, nodes=splits + leaves, tree_values=2 * splits + leaves)


def importance(models, names, top=8):
    """{target: [[feature, share of the total gain]]} of the largest features."""
    out = {}
    for name in TARGETS:
        b = models[name]["booster"]
        if b is None:
            continue
        gain = b.get_score(importance_type="total_gain")
        total = sum(gain.values())
        out[name] = [[names[int(k[1:])], v / total] for k, v in sorted(gain.items(), key=lambda kv: -kv[1])[:top]]
    return out


def score_rollouts(models, x, truth, lo, hi, per, nthread):
    """{u: additive sums of ps.score_block} for the rollouts [lo, hi), `per` rows each."""
    pred = predict(models, x[lo * per:hi * per], nthread)
    out = {}
    for u in range(lo, hi):
        cut, own = slice((u - lo) * per, (u - lo + 1) * per), slice(u * per, (u + 1) * per)
        out[u] = ps.score_block({k: v[own] for k, v in truth.items()}, pred["reward"][cut], pred["inv"][cut], pred["intr"][cut],
                                pred["front"][cut], deltas=True)
    return out
