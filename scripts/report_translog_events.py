"""Event report of the E1 transition logs (docs/experiments/2026-12-23_predictor_ab_oracle_limits/EVENTS.md). numpy only, no model.

  python scripts/report_translog_events.py --logs /root/dpod/out/t046/translog/s7400 /root/dpod/out/t046/translog/s7401 \
      --out /root/dpod/out/t046/events

Writes tables.md and events.txt (JSON; the suffix keeps mlflow_ingest.py from reading it as a run): what every action did per class of the
cell in front, whether equal visible situations gave different outcomes, the registered events with their baselines, and how often
the intrinsics changed for reasons the observation does not show. Observations are the only input; the achievement bits are not read.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, ".")
import numpy as np  # noqa: E402

from src.pipeline import predictor_scoring as ps  # noqa: E402
from src.pipeline.epa_translog import MANIFEST, TransLog, _sha256  # noqa: E402

A, C, NCL = ps.ACTIONS.index, ps.CLASSES.index, len(ps.CLASSES)
NEAR = ps.AGENT + np.array([-1, 1, -ps.GW, ps.GW, -ps.GW - 1, -ps.GW + 1, ps.GW - 1, ps.GW + 1])


def codes(*cols):
    """Row ids of the joint value of several integer columns."""
    m = np.ascontiguousarray(np.column_stack(cols).astype(np.int16))
    return np.unique(m.view(np.dtype((np.void, m.shape[1] * 2))).ravel(), return_inverse=True)[1].ravel()


def groups(key, out):
    """For every row: size of its key group, and whether its outcome is the most frequent one of that group."""
    o = out.astype(np.int64)
    pair, inv, cnt = np.unique(key.astype(np.int64) * (o.max() + 1) + o, return_inverse=True, return_counts=True)
    k = pair // (o.max() + 1)
    order = np.lexsort((-cnt, k))
    first = order[np.r_[True, k[order][1:] != k[order][:-1]]]
    top = np.zeros(len(pair), bool)
    top[first] = True
    return np.bincount(key)[key], top[inv.ravel()]


def conflict(key, out):
    size, top = groups(key, out)
    rep = size > 1
    return dict(repeated=int(rep.sum()), minority=int((~top).sum()), minority_share_of_repeated=ps._div((~top).sum(), rep.sum()))


def outcome_name(dinv, f0, f1, stays):
    s = [f"{ps.INV[i]}{dinv[i]:+d}" for i in np.flatnonzero(dinv)]
    if stays and f0 != f1:
        s.append(f"front -> {ps.CLASSES[f1]}")
    return ", ".join(s) or "nothing"


def load(path):
    log = TransLog(path)
    t = ps.truth_from_log(log, range(log.n_updates))
    a = log.arr
    flat = lambda k: np.asarray(a[k]).reshape((-1,) + a[k].shape[3:])
    block, mob, tail = flat("obs_block"), flat("obs_mob"), flat("obs_tail")
    near = block[:, NEAR]
    t.update(update=np.repeat(np.arange(log.n_updates), log.num_steps * log.num_envs), env=np.tile(np.arange(log.num_envs), log.n_updates * log.num_steps),
             table=(near == C("table")).any(1), furnace=(near == C("furnace")).any(1), dir=tail[:, :4].argmax(1),
             full=codes(block, mob, t["inv0"], t["intr0"], tail[:, :4], t["asleep"][:, None], t["act"][:, None]))
    return log, t


def sel(t, m):
    return {k: v[m] for k, v in t.items()}


def action_table(t):
    """One row per (action, class in front), awake, episode-ending steps left out."""
    t = sel(t, ~t["done"] & ~t["asleep"])
    dinv, dintr = t["inv1"] - t["inv0"], t["intr1"] - t["intr0"]
    stays = ~((t["act"] >= 1) & (t["act"] <= 4))
    f1 = np.where(stays, t["front1"], 0)
    solid = t["front_mob0"][:, :3].any(1)
    out = codes(dinv, f1[:, None])
    sit = codes(t["act"], t["front0"], t["front_mob0"], t["inv0"], t["table"], t["furnace"])
    full = codes(t["full"] % 30000, t["full"] // 30000)
    rows = []
    for a in range(len(ps.ACTIONS)):
        for c in range(NCL):
            i = np.flatnonzero((t["act"] == a) & (t["front0"] == c))
            if not len(i):
                continue
            o, first, cnt = np.unique(out[i], return_index=True, return_counts=True)
            top = np.argsort(-cnt)[:5]
            rows.append(dict(action=ps.ACTIONS[a], front=ps.CLASSES[c], n=len(i), mob_in_front=int(solid[i].sum()),
                             outcomes=[[outcome_name(dinv[i[first[j]]], c, f1[i[first[j]]], stays[i[0]]), int(cnt[j])] for j in top],
                             n_outcomes=len(o), drink_up=int((dintr[i, 2] > 0).sum()), food_up=int((dintr[i, 1] > 0).sum()),
                             drink_below_cap=int((t["intr0"][i, 2] < 9).sum()),
                             drink_up_below_cap=int(((dintr[i, 2] > 0) & (t["intr0"][i, 2] < 9)).sum()),
                             same_situation=conflict(np.unique(sit[i], return_inverse=True)[1].ravel(), out[i]),
                             same_observation=conflict(np.unique(full[i], return_inverse=True)[1].ravel(), out[i])))
    return rows


def event_table(t):
    f = ps.finalise(ps.score_block(t, t["rew"], t["inv1"], t["intr1"], t["front1"]))
    b = ps.finalise(ps.score_block(t, np.zeros(len(t["act"])), t["inv0"], t["intr0"], t["front0"]))
    return dict(per_type=f["per_type"], pooled=f["pooled"], pooled_types_that_vary=f["pooled_types_that_vary"], steps=f["steps"],
                episode_end_steps=f["episode_end_steps"], reward_events=f["reward_events"],
                nothing_changes={k: b[k] for k in ("success_accuracy", "success_recall", "inv_intr_exact", "inv_exact", "intr_exact", "front_accuracy",
                                                   "front_accuracy_changed", "reward_mse_ratio")})


def event_conflicts(t):
    """Per event type: do attempts with the same visible situation ever differ in success? And do placed / crafted things cost anything
    without appearing (an effect the success rule would miss)?"""
    ev = ps.candidates(t)
    sleep = ~t["done"] & t["asleep"] & (ev >= 0)
    asleep = dict(n=int(sleep.sum()), successes=int((sleep & ps.succeeded(t, ev, t["inv1"], t["intr1"], t["front1"])).sum()),
                  inventory_changed=int((sleep & (t["inv1"] != t["inv0"]).any(1)).sum()))
    use = ~t["done"] & ~t["asleep"] & ~ps.unreadable(t, ev) & (ev >= 0)
    t, ev = sel(t, use), ev[use]
    y = ps.succeeded(t, ev, t["inv1"], t["intr1"], t["front1"])
    sit = codes(t["act"], t["front0"], t["front_mob0"], t["inv0"], t["table"], t["furnace"])
    dinv = (t["inv1"] != t["inv0"]).any(1)
    kinds = np.array([e[3] for e in ps.EVENTS])[ev]
    out = dict(asleep=asleep)
    for k, name in enumerate(ps.EVENT_NAMES):
        i = np.flatnonzero(ev == k)
        if len(i):
            out[name] = dict(conflict(np.unique(sit[i], return_inverse=True)[1].ravel(), y[i]), n=len(i),
                             failed_but_inventory_changed=int((~y[i] & dinv[i]).sum()),
                             succeeded_but_inventory_unchanged=int((y[i] & ~dinv[i]).sum()) if kinds[i[0]] not in ("drink", "eat") else None,
                             mining_at_cap=int((t["inv0"][i, ps.EVENTS[k][4]] >= 9).sum()) if kinds[i[0]] == "mine" else None)
    return out


def _context(t):
    """Everything visible that could matter for the counts, with the outcome of a deterministic event taken as known."""
    ev = ps.candidates(t)
    ok = ps.succeeded(t, ev, t["inv1"], t["intr1"], t["front1"]) & ~t["asleep"]
    food = np.where((t["act"] == A("do")) & (t["front_mob0"][:, 1] | (t["front0"] == ps.RIPE)), t["intr0"][:, 1], -1)
    drink = np.where((t["act"] == A("do")) & (t["front0"] == ps.WATER), t["intr0"][:, 2], -1)
    known = ev * 2 + ok                       # which event, and whether it succeeds
    sword = t["inv0"][:, 10:12] > 0
    capped = np.where((ev >= 0) & ok & (t["act"] == A("do")) & (t["front0"] != ps.WATER) & (t["front0"] != ps.RIPE), (t["inv0"][:, :5] >= 9) @ (1 << np.arange(5)), -1)
    low = (t["intr0"] == 0) @ (1 << np.arange(4))
    top = (t["intr0"] == 9) @ (1 << np.arange(4))
    return np.column_stack([known, t["act"], t["front0"] == C("grass"), t["front_mob0"], t["asleep"], food, drink, sword, t["inv0"][:, 9] > 0, capped, low, top])


def modal_exact(train, test):
    """Share of steps of `test` whose 16 changes equal the most frequent changes of the same context in `train` (unseen context: no change)."""
    tr, te = (sel(t, ~t["done"]) for t in (train, test))
    ctx = codes(np.concatenate([_context(tr), _context(te)]))
    d = lambda t: np.column_stack([t["inv1"] - t["inv0"], t["intr1"] - t["intr0"]])
    dd = np.concatenate([d(tr), d(te)])
    out = codes(dd)
    n = len(tr["act"])
    none = out[np.flatnonzero((dd == 0).all(1))[0]]
    pred = np.full(ctx.max() + 1, none)
    _, top = groups(ctx[:n], out[:n])
    pred[ctx[:n][top]] = out[:n][top]
    return float((pred[ctx[n:]] == out[n:]).mean())


def hidden_changes(t):
    """Shares of the non-ending steps. `free` = intrinsics changes left after removing what the action visibly did (drink and food gains)."""
    t = sel(t, ~t["done"])
    n, d = len(t["act"]), t["intr1"] - t["intr0"]
    di = t["inv1"] - t["inv0"]
    drank = d[:, 2] > 0
    ate = d[:, 1] > 0
    free = d.copy()
    free[drank, 2] = 0
    free[ate, 1] = 0
    counters = np.column_stack([free[:, 0] == 1, free[:, 0] == -1, free[:, 1] == -1, free[:, 2] == -1, free[:, 3] != 0])
    damage = free[:, 0] <= -2
    sap = di[:, 5] > 0
    known = _known_inventory(t, di)
    share = lambda m: float(np.mean(m))
    return dict(steps=n, asleep=share(t["asleep"]), any_intrinsics_change=share((d != 0).any(1)), any_free_change=share((free != 0).any(1)),
                health_plus_1=share(counters[:, 0]), health_minus_1=share(counters[:, 1]), food_minus_1=share(counters[:, 2]),
                drink_minus_1=share(counters[:, 3]), energy_change=share(counters[:, 4]), damage_2_or_more=share(damage), drank=share(drank), ate=share(ate),
                sapling_collected=share(sap), inventory_change=share((di != 0).any(1)), inventory_change_outside_events=share((di != 0).any(1) & ~known),
                ceiling_one_observation=share(~(free != 0).any(1) & ~sap & ~ate),
                ceiling_counters_known=share(~damage & ~sap & ~ate),
                damage_with_hostile_in_front=share(damage & t["front_mob0"][:, [0, 2, 3]].any(1)))


def _known_inventory(t, di):
    ev = ps.candidates(t)
    return (ev >= 0) & ps.succeeded(t, ev, t["inv1"], t["intr1"], t["front1"])


def counter_intervals(t):
    """Steps between two falls of food / drink / energy of one env with nothing else in between (awake, no gain, same episode)."""
    res = {}
    order = np.lexsort((np.arange(len(t["act"])), t["env"]))
    d = (t["intr1"] - t["intr0"])[order]
    brk = (t["done"] | t["asleep"])[order]
    env = t["env"][order]
    for k in (1, 2, 3):
        # a reset hidden behind an unchanged value (drinking at 9) also breaks the interval
        stop = brk | (d[:, k] > 0) | (np.r_[False, env[1:] != env[:-1]])
        if k == 2:
            stop = stop | ((t["act"] == A("do")) & (t["front0"] == ps.WATER))[order]
        if k == 1:
            stop = stop | ((t["act"] == A("do")) & t["front_mob0"][:, 1])[order]
        fall = np.flatnonzero(d[:, k] == -1)
        seg = np.cumsum(stop)
        gap = np.diff(fall)[seg[fall[1:]] == seg[fall[:-1]]]
        v, c = np.unique(gap, return_counts=True)
        res[ps.INTR[k]] = dict(intervals=len(gap), most_frequent=int(v[c.argmax()]) if len(v) else None, share_at_it=ps._div(c.max() if len(c) else 0, len(gap)))
    return res


def md(rep):
    L = []
    P = lambda s="": L.append(s)
    pct = lambda x: "-" if x != x else f"{100 * x:.2f}"
    segs = [(s, g) for s in rep["seeds"] for g in ("all", "last30")]
    P("### Events: attempts and successes\n")
    P("| type | " + " | ".join(f"{s} {g}: n / success %" for s, g in segs) + " |\n|" + "---|" * (1 + len(segs)))
    for e in ps.EVENT_NAMES + ("pooled", "pooled_types_that_vary"):
        get = lambda s, g: rep["seeds"][s][g]["events"][e] if e.startswith("pooled") else rep["seeds"][s][g]["events"]["per_type"][e]
        P(f"| {e} | " + " | ".join(f"{get(s, g)['n']} / {pct(get(s, g)['success_rate'])}" for s, g in segs) + " |")
    P("\n### Baselines, pooled over attempts (%)\n")
    P("| | " + " | ".join(f"{s} {g}" for s, g in segs) + " |\n|" + "---|" * (1 + len(segs)))
    for k in ("always_fails", "majority", "majority_per_type"):
        P(f"| {k} | " + " | ".join(pct(rep["seeds"][s][g]["events"]["pooled"][k]) for s, g in segs) + " |")
    for k in rep["seeds"][segs[0][0]]["all"]["events"]["nothing_changes"]:
        P(f"| nothing changes: {k} | " + " | ".join(pct(rep["seeds"][s][g]["events"]["nothing_changes"][k]) for s, g in segs) + " |")
    P("\n### Excluded attempts (episode end / asleep / unreadable at the cap)\n")
    P("| type | " + " | ".join(f"{s} {g}" for s, g in segs) + " |\n|" + "---|" * (1 + len(segs)))
    for e in ps.EVENT_NAMES:
        P(f"| {e} | " + " | ".join("{excluded_episode_end} / {excluded_asleep} / {excluded_cap}".format(**rep["seeds"][s][g]["events"]["per_type"][e]) for s, g in segs) + " |")
    P("\n### Same visible situation, different success? (whole log)\n")
    P("| type | " + " | ".join(f"{s}: in repeated situations / minority" for s in rep["seeds"]) + " | failed but inventory changed | succeeded, inventory unchanged | mining at count 9 |\n|" + "---|" * (4 + len(rep["seeds"])))
    cs = [rep["seeds"][s]["event_conflicts"] for s in rep["seeds"]]
    for e in ps.EVENT_NAMES:
        g = [c.get(e) for c in cs]
        j = lambda k: " + ".join("-" if x is None or x[k] is None else str(x[k]) for x in g)
        P(f"| {e} | " + " | ".join("-" if x is None else f"{x['repeated']} / {x['minority']}" for x in g) + f" | {j('failed_but_inventory_changed')} | {j('succeeded_but_inventory_unchanged')} | {j('mining_at_cap')} |")
    P("\nAttempts while asleep (excluded): " + "; ".join("{n}, of which {successes} would read as success and {inventory_changed} changed the inventory".format(
        **c["asleep"]) for c in cs))
    P("\n### Intrinsics, inventory and the exact-match ceiling (% of non-ending steps)\n")
    P("| | " + " | ".join(f"{s} {g}" for s, g in segs) + " |\n|" + "---|" * (1 + len(segs)))
    for k in rep["seeds"][segs[0][0]]["all"]["hidden"]:
        P(f"| {k} | " + " | ".join(str(rep["seeds"][s][g]["hidden"][k]) if k == "steps" else pct(rep["seeds"][s][g]["hidden"][k]) for s, g in segs) + " |")
    for k in ("modal_same_data", "modal_other_seed"):
        P(f"| {k} | " + " | ".join(pct(rep["seeds"][s][g][k]) for s, g in segs) + " |")
    P("\n### Intervals between two falls\n\n| seed | " + " | ".join(ps.INTR[1:]) + " |\n|---|---|---|---|")
    for s in rep["seeds"]:
        P(f"| {s} | " + " | ".join("{most_frequent} steps in {0:.1f} % of {intervals}".format(100 * v["share_at_it"], **v) for v in rep["seeds"][s]["intervals"].values()) + " |")
    for s in rep["seeds"]:
        for g in ("all", "last30"):
            P(f"\n### Action x class in front, seed {s}, {g}\n")
            P("| action | front | n | mob in front | outcomes (count) | drink up | food up | same situation: repeated / minority | same observation: repeated / minority |\n|" + "---|" * 9)
            for r in rep["seeds"][s][g]["actions"]:
                o = "; ".join(f"{k} ({v})" for k, v in r["outcomes"]) + (f"; {r['n_outcomes'] - 5} more" if r["n_outcomes"] > 5 else "")
                x, y = r["same_situation"], r["same_observation"]
                P(f"| {r['action']} | {r['front']} | {r['n']} | {r['mob_in_front']} | {o} | {r['drink_up']} | {r['food_up']} | {x['repeated']} / {x['minority']} | {y['repeated']} / {y['minority']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, rep = {}, dict(git_commit=os.environ.get("GIT_COMMIT", "unknown"), headline_from_update=ps.HEADLINE_FROM, seeds={})
    for p in a.logs:
        log, t = load(p)
        s = str(log.manifest["seed"])
        data[s] = dict(all=t, last30=sel(t, t["update"] >= ps.HEADLINE_FROM))
        rep["seeds"][s] = dict(manifest_sha256=_sha256(os.path.join(p, MANIFEST)), episodes_ended=int(t["done"].sum()),
                               event_conflicts=event_conflicts(t), intervals=counter_intervals(t))
        print(f"loaded {s}: {len(t['act'])} steps", flush=True)
    for s, segs in data.items():
        other = next((x for x in data if x != s), s)
        for g, t in segs.items():
            rep["seeds"][s][g] = dict(events=event_table(t), hidden=hidden_changes(t), actions=action_table(t),
                                      modal_same_data=modal_exact(t, t), modal_other_seed=modal_exact(data[other][g], t))
            print(f"done {s} {g}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "events.txt"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write(md(rep))
    print("DONE", a.out)


if __name__ == "__main__":
    main()
