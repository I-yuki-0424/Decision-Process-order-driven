"""Deterministic events and the one scorer of every E1 arm (TASK-20261223-046, docs/experiments/2026-12-23_predictor_ab_oracle_limits:
README.md = pre-registration, EVENTS.md = event table with counts). numpy only; `predictor_record` imports the harness lazily.

MEASUREMENT ONLY. The event table is game knowledge used to group and judge outcomes; it is never an input of a predictor.

Use, per block of steps (one rollout, or one chunk):
    truth = truth_from_log(log, [u])                      # or truth_from_obs(obs, act, rew, done, nobs)
    sums = score_block(truth, reward_pred, inv_pred, intr_pred, front_pred)
Every value in `sums` is additive: `pool([sums, ...])`, then `finalise(pooled)`; `decide([final_7400, final_7401])` applies the lines
to the mean of the seeds. An arm must predict a block before it trains on it.

Front cell: the cell the agent faces in the TRUE next observation (its direction bits), class read from the next map. For every
action except movement this is the cell the action was aimed at. A network reads its predicted next map at `truth["front_cell"]`.
"""
import numpy as np

from src.pipeline.epa_translog import MAPD, NB, NCELL, NINT, NINV, NM, NTAIL, TILE

GH, GW = 7, 9
AGENT = (GH // 2) * GW + GW // 2
FRONT = AGENT + np.array([-1, 1, -GW, GW])        # direction one-hot order: LEFT, RIGHT, UP, DOWN
CLASSES = ("invalid", "out_of_bounds", "grass", "water", "stone", "tree", "wood", "path", "coal", "iron", "diamond", "table", "furnace",
           "sand", "lava", "plant", "ripe_plant")
INV = ("wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe", "wood_sword",
       "stone_sword", "iron_sword")
INTR = ("health", "food", "drink", "energy")
ACTIONS = ("noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant") + tuple(
    "make_" + k for k in INV[6:])
CAP = 9
DO, STONE, WATER, RIPE = ACTIONS.index("do"), CLASSES.index("stone"), CLASSES.index("water"), CLASSES.index("ripe_plant")
DRINK = INTR.index("drink")

# (name, action, class that must be in front or None, kind, slot): kind "item" = inventory slot +1, "mine" = inventory slot +1 (at the cap:
# the block in front is gone), "cell" = class `slot` appears in front, "drink" = drink +1, "eat" = the ripe plant becomes a plant
EVENTS = tuple((a, i, None, "item", INV.index(a[5:])) for i, a in enumerate(ACTIONS) if a.startswith("make_")) + tuple(
    (a, i, None, "cell", CLASSES.index(a[6:])) for i, a in enumerate(ACTIONS) if a.startswith("place_")) + tuple(
    ("collect_" + r, DO, CLASSES.index(c), "mine", INV.index(r))
    for r, c in (("wood", "tree"), ("stone", "stone"), ("coal", "coal"), ("iron", "iron"), ("diamond", "diamond"))) + (
    ("drink_water", DO, WATER, "drink", DRINK), ("eat_ripe_plant", DO, RIPE, "eat", CLASSES.index("plant")))
EVENT_NAMES = tuple(e[0] for e in EVENTS)
NEV = len(EVENTS)

EVENT_R = 0.5
STEPS_PER_UPDATE, N_UPDATES = 4096, 244
HEADLINE_FROM = 171                               # 0-based: updates 172-244 of the README = last 30 %, 299,008 transitions
CURVE_AT, CURVE_ROLLOUTS = (50_000, 100_000, 200_000, 400_000, 700_000), 10
# decision lines, fixed in README.md
LINE_ACC, LINE_MSE, LINE_EXACT, LINE_RECALL, INFO_ACC = 0.95, 0.30, 0.80, 0.95, 0.998


# ---- truth ------------------------------------------------------------------------------------------------------------
def _truth(block0, mob0, inv0, intr0, tail0, act, rew, done, block1, inv1, intr1, tail1):
    n = np.arange(len(act))
    for tail in (tail0, tail1):
        if not (tail[:, :4].sum(1) == 1).all():
            raise ValueError("direction bits are not one-hot")
    c0, c1 = FRONT[tail0[:, :4].argmax(1)], FRONT[tail1[:, :4].argmax(1)]
    ints = lambda x: np.asarray(x).astype(np.int64)
    return dict(inv0=ints(inv0), intr0=ints(intr0), front0=ints(block0[n, c0]), front_mob0=mob0[n, c0].astype(bool),
                asleep=tail0[:, 5] > 0.5, act=ints(act), rew=np.asarray(rew, np.float64), done=np.asarray(done, bool),
                inv1=ints(inv1), intr1=ints(intr1), front1=ints(block1[n, c1]), front_cell=c1)


def truth_from_obs(obs, act, rew, done, nobs):
    """From the 1345-d float observations (flat, one row per step) as returned by TransLog.rollout / iter_chunks."""
    def split(x):
        x = np.asarray(x)
        g = x[:, :MAPD].reshape(len(x), NCELL, TILE)
        cnt = np.rint(x[:, MAPD:-NTAIL] * 10.0)
        return g[..., :NB].argmax(-1), g[..., NB:] > 0.5, cnt[:, :NINV], cnt[:, NINV:], x[:, -NTAIL:]
    b0, m0, v0, i0, t0 = split(obs)
    b1, _, v1, i1, t1 = split(nobs)
    return _truth(b0, m0, v0, i0, t0, act, rew, done, b1, v1, i1, t1)


def truth_from_log(log, updates):
    """The same from the integer arrays of a TransLog (no decoding), flat in (update, t, env) order."""
    ups = np.asarray(list(updates), np.int64)
    get = lambda k: (lambda x: x.reshape((-1,) + x.shape[3:]))(np.asarray(log.arr[k][ups]))
    mob = np.unpackbits(get("obs_mob"), axis=-1, count=NCELL * NM).reshape(-1, NCELL, NM)
    return _truth(get("obs_block"), mob, get("obs_inv"), get("obs_intr"), get("obs_tail"), get("act"), get("rew"), get("done"),
                  get("nobs_block"), get("nobs_inv"), get("nobs_intr"), get("nobs_tail"))


# ---- events -----------------------------------------------------------------------------------------------------------
def candidates(t):
    """Index into EVENTS of the attempted event, -1 = none. Uses the action and the class in front only."""
    ev = np.full(len(t["act"]), -1)
    for k, (_, a, cls, _, _) in enumerate(EVENTS):
        ev[(t["act"] == a) & (True if cls is None else t["front0"] == cls)] = k
    return ev


def unreadable(t, ev):
    """Attempts whose success would not show because a count is at its cap. Decided from the observation BEFORE the step."""
    out = np.zeros(len(ev), bool)
    for k, (_, _, _, kind, slot) in enumerate(EVENTS):
        if kind in ("item", "drink"):
            out |= (ev == k) & ((t["inv0"] if kind == "item" else t["intr0"])[:, slot] >= CAP)
    return out


def succeeded(t, ev, inv1, intr1, front1):
    """THE success rule, used for the true next observation and for an arm's prediction alike."""
    out = np.zeros(len(ev), bool)
    for k, (_, _, cls, kind, slot) in enumerate(EVENTS):
        i = np.flatnonzero(ev == k)
        f0, f1 = t["front0"][i], front1[i]
        if kind == "cell":
            s = (f1 == slot) & (f0 != slot)
        elif kind == "eat":
            s = f1 == slot
        elif kind == "drink":
            s = intr1[i, slot] == t["intr0"][i, slot] + 1
        else:
            v0 = t["inv0"][i, slot]
            s = inv1[i, slot] == v0 + 1
            if kind == "mine":
                s = np.where(v0 >= CAP, f1 != cls, s)
        out[i] = s
    return out


# ---- scorer -----------------------------------------------------------------------------------------------------------
def score_block(t, reward_pred, inv_pred, intr_pred, front_pred, deltas=False):
    """Additive sums of one block. reward_pred (N,) = expected reward; inv_pred (N, 12) and intr_pred (N, 4) = most likely next counts
    (integers 0-9, not count / 10), or their changes with deltas=True; front_pred (N,) = most likely class of the front cell."""
    n = len(t["act"])
    r = np.asarray(reward_pred, np.float64)
    inv, intr, front = (np.asarray(x) for x in (inv_pred, intr_pred, front_pred))
    if (r.shape, inv.shape, intr.shape, front.shape) != ((n,), (n, NINV), (n, NINT), (n,)):
        raise ValueError(f"bad shapes for {n} steps: {r.shape} {inv.shape} {intr.shape} {front.shape}")
    if not np.isfinite(r).all():
        raise ValueError("reward_pred is not finite")
    for x in (inv, intr, front):
        if not (np.isfinite(x).all() and (x == np.rint(x)).all()):
            raise ValueError("inventory, intrinsics and front predictions must be whole numbers (the most likely class)")
    inv, intr, front = (x.astype(np.int64) for x in (inv, intr, front))
    if deltas:
        inv, intr = inv + t["inv0"], intr + t["intr0"]
    live = ~t["done"]
    inv_ok, intr_ok = (inv == t["inv1"]).all(1) & live, (intr == t["intr1"]).all(1) & live
    front_ok, moved = (front == t["front1"]) & live, (t["front1"] != t["front0"]) & live
    rew_ev = t["rew"] >= EVENT_R
    ev = candidates(t)
    cap = unreadable(t, ev)
    cnt = lambda m: np.bincount(ev[m & (ev >= 0)], minlength=NEV).astype(np.int64)
    use = live & ~t["asleep"] & ~cap & (ev >= 0)
    y, p = succeeded(t, ev, t["inv1"], t["intr1"], t["front1"]), succeeded(t, ev, inv, intr, front)
    return dict(steps=n, ended=int((~live).sum()), sq_err=float(((r - t["rew"]) ** 2).sum()), sq_zero=float((t["rew"] ** 2).sum()),
                rew_events=int(rew_ev.sum()), pred_on_events=float(r[rew_ev].sum()),
                exact=int((inv_ok & intr_ok).sum()), inv_exact=int(inv_ok.sum()), intr_exact=int(intr_ok.sum()),
                front_ok=int(front_ok.sum()), front_changed=int(moved.sum()), front_changed_ok=int((front_ok & moved).sum()),
                ev_n=cnt(use), ev_succ=cnt(use & y), ev_correct=cnt(use & (y == p)), ev_tp=cnt(use & y & p), ev_fp=cnt(use & ~y & p),
                ev_out_ended=cnt(~live), ev_out_asleep=cnt(live & t["asleep"]), ev_out_cap=cnt(live & ~t["asleep"] & cap))


def pool(blocks):
    blocks = list(blocks)
    if not blocks:
        raise ValueError("nothing to pool")
    return {k: sum(b[k] for b in blocks[1:]) + blocks[0][k] for k in blocks[0]}


def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def _event_summary(n, succ, correct, tp, fp):
    fail = n - succ
    rec, frec = _div(tp, succ), _div(fail - fp, fail)
    return dict(n=int(n), successes=int(succ), success_rate=_div(succ, n), accuracy=_div(correct, n), success_recall=rec,
                success_precision=_div(tp, tp + fp), failure_recall=frec, balanced_accuracy=(rec + frec) / 2,
                always_fails=_div(fail, n), majority=_div(max(succ, fail), n))


def finalise(s):
    """Pooled sums -> headline numbers, event tables and the flags for this one seed (the decision uses `decide` over both seeds)."""
    cols = [np.asarray(s[k]) for k in ("ev_n", "ev_succ", "ev_correct", "ev_tp", "ev_fp")]
    varied = (cols[1] > 0) & (cols[1] < cols[0])
    types = {e: dict(_event_summary(*(c[k] for c in cols)), excluded_episode_end=int(s["ev_out_ended"][k]),
                     excluded_asleep=int(s["ev_out_asleep"][k]), excluded_cap=int(s["ev_out_cap"][k])) for k, e in enumerate(EVENT_NAMES)}
    live = s["steps"] - s["ended"]
    pooled = _event_summary(*(c.sum() for c in cols))
    pooled["majority_per_type"] = _div(np.maximum(cols[1], cols[0] - cols[1]).sum(), cols[0].sum())
    out = dict(success_accuracy=pooled["accuracy"], reward_mse_ratio=_div(s["sq_err"], s["sq_zero"]), inv_intr_exact=_div(s["exact"], live),
               success_recall=pooled["success_recall"], success_precision=pooled["success_precision"],
               failure_recall=pooled["failure_recall"], balanced_accuracy=pooled["balanced_accuracy"],
               reward_on_events=_div(s["pred_on_events"], s["rew_events"]), reward_events=s["rew_events"],
               inv_exact=_div(s["inv_exact"], live), intr_exact=_div(s["intr_exact"], live), front_accuracy=_div(s["front_ok"], live),
               front_accuracy_changed=_div(s["front_changed_ok"], s["front_changed"]), steps=s["steps"], episode_end_steps=s["ended"],
               pooled=pooled, pooled_types_that_vary=_event_summary(*(c[varied].sum() for c in cols)), per_type=types)
    out["flags"] = decide([out])
    return out


def decide(finals):
    """The registered decision on the unrounded mean over seeds. A NaN never meets a line."""
    m = {k: float(np.mean([f[k] for f in finals])) for k in ("success_accuracy", "reward_mse_ratio", "inv_intr_exact", "success_recall")}
    owner = bool(m["success_accuracy"] >= LINE_ACC and m["reward_mse_ratio"] <= LINE_MSE and m["inv_intr_exact"] >= LINE_EXACT)
    valid = bool(m["success_recall"] >= LINE_RECALL)
    return dict(n_seeds=len(finals), mean=m, owner_line_met=owner, validity_condition_met=valid, sufficient=owner and valid,
                accuracy_0998_reached=bool(m["success_accuracy"] >= INFO_ACC))


def rollout_of(transitions):
    """Number of whole rollouts nearest to a transition count: tree refit points and curve points use the same rounding."""
    return int(round(transitions / STEPS_PER_UPDATE))


def summarise(by_update):
    """{0-based update: sums}, one entry per scored rollout -> headline (all of the last 30 % must be there) and the learning curve
    (the 10 rollouts after each point; a point with a missing rollout is None)."""
    last = range(HEADLINE_FROM, N_UPDATES)
    missing = [u for u in last if u not in by_update]
    if missing:
        raise ValueError(f"headline rollouts not scored: {missing}")
    curve = []
    for c in CURVE_AT:
        u0 = rollout_of(c)
        ups = range(u0, u0 + CURVE_ROLLOUTS)
        f = finalise(pool(by_update[u] for u in ups)) if all(u in by_update for u in ups) else None
        curve.append(dict(transitions=u0 * STEPS_PER_UPDATE, score=f and {k: v for k, v in f.items() if k not in ("per_type", "flags")}))
    return dict(headline=finalise(pool(by_update[u] for u in last)), curve=curve)


# ---- result record ----------------------------------------------------------------------------------------------------
PREDICTORS = ("W0", "W1", "W2", "X0", "X1")


def predictor_record(arm, policy_record, summary, predictor, provenance, tree=False):
    """Schema v2 record of one arm on one seed. policy_record = the E1 log run (results/E1/translog__s<seed>.json), whose evaluation is
    copied: reward_pct / score_pct are the LOGGING POLICY's. summary = summarise(...). predictor = dict of settings, timing and
    lane; it must hold `params` (network parameters, or tree_values = 2 per split + 1 per leaf of the last refit if tree=True)."""
    from src.pipeline.epa_harness import make_record
    if arm not in PREDICTORS:
        raise ValueError(f"unknown arm {arm}")
    if policy_record["protocol"] != "diag-translog" or len(policy_record["per_seed"]) != 1:
        raise ValueError("policy_record is not an E1 log run")
    note = "logging policy, not the predictor"
    predictor = dict(predictor, arm=arm)
    if tree:
        predictor["tree_values"] = predictor["params"]
    if arm == "X1":
        predictor["label"] = "P5: admissible (owner ruling 2026-12-26)"
    row = dict(policy_record["per_seed"][0], reward_pct_is=note, predictor_score=summary)
    rec = make_record(f"gru256+ln+skip+tp1+predab_{arm}_diag", policy_record["arm_key"], policy_record["arm_kwargs"], policy_record["config"],
                      [row], "diag", "diag-predictor-ab", policy_record["env_steps_total"],
                      int(policy_record["params_total"] + predictor["params"]), policy_record["params_deployed"],
                      "none: one fixed setting, no tuning", provenance["git_commit"], provenance=provenance)
    log = policy_record["translog"]
    man = log["manifest"]
    rec.update(schema_version=2, seed_convention="legacy", gate_eligible=False, reward_pct_is=note, predictor=predictor,
               log_sha256=log["manifest_sha256"], log_git_commit=man["git_commit"])
    return rec
