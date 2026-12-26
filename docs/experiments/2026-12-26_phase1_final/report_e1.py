"""TASK-048 b10: write RESULTS_E1.md from the committed result files, or compare the committed report with them.
Standard library only; no result file is changed. Every measured number in the report, also in its prose, is formatted here from the files.

  python3 docs/experiments/2026-12-26_phase1_final/report_e1.py            # write RESULTS_E1.md
  python3 docs/experiments/2026-12-26_phase1_final/report_e1.py --check    # exit 1 on any mismatch

--check also tests the files: the rules of scripts/aggregate_predab.py, the pooled scores re-derived from the event counts, and the
sentences of the report that state a finding (claims()). Lines, metrics and SE are those of scripts/aggregate_predab.py.
"""
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
import aggregate_predab as ap  # noqa: E402
from result_schema import load_result  # noqa: E402

REPORT = os.path.join(HERE, "RESULTS_E1.md")
S4, OLD, NEW = ap.S4, (7400, 7401), (7402, 7403)
ARMS = ("W0", "W2", "X0", "X1")
KEYS = [k for k, _, _ in ap.E1_LINES]
SHORT = {"success_accuracy": "success accuracy >= 0.95", "reward_mse_ratio": "reward MSE ratio <= 0.30",
         "inv_intr_exact": "inventory + intrinsics exact >= 0.80", "success_recall": "success recall >= 0.95 (added)"}
RARE = ("collect_iron", "collect_coal", "make_stone_pickaxe", "make_stone_sword")
NEVER = ("make_iron_pickaxe", "make_iron_sword", "collect_diamond")
WINDOW = "imagination_start_200k_300k"


def read(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*__s*.json"))):
        arm, seed = os.path.basename(f)[:-5].split("__s")
        out["E1", arm, int(seed)] = load_result(f)
    return out


old = read(os.path.join(ap.EXP, "results", "E1"))
new = read(os.path.join(HERE, "results", "E1"))
runs = {**old, **new}   # new wins: X0 and X1 of 7400-7401 are the Kaggle values


def get(arm, s, part="headline", src=None):
    return ap.head(src or runs, arm, s, part)


def seeds_of(arm):
    return OLD if arm == "W1" else S4


def v(arm, k, seeds=None, part="headline", src=None):
    return [get(arm, s, part, src)[k] for s in seeds or seeds_of(arm)]


def curve(arm, i, k):
    return [get(arm, s, "curve")[i]["score"][k] for s in seeds_of(arm)]


def met(values, k):
    _, line, sign = next(x for x in ap.E1_LINES if x[0] == k)
    return sign * (st.mean(values) - line) >= 0


def verdict(arm, seeds, src=None):
    return tuple(met(v(arm, k, seeds, src=src), k) for k in KEYS)


def yes(x):
    return "yes" if x else "**no**"


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def pm(x):
    return f"{st.mean(x):.4f} ± {ap.se(x):.4f}"


def name(arm):
    return arm + (" (2 seeds)" if arm == "W1" else "")


def typ(arm, s, t):
    return get(arm, s)["per_type"][t]


def hits(arm, s, t):
    q = typ(arm, s, t)
    return round(q["success_recall"] * q["successes"]) if q["successes"] else 0


def tot(t):
    return sum(typ("W0", s, t)["successes"] for s in S4)


def found(arm, t):
    return sum(hits(arm, s, t) for s in S4)


def report():
    out = []
    add = lambda *x: out.extend([*x, ""])
    m = lambda a, k, seeds=None: st.mean(v(a, k, seeds))
    add("# E1 extension: the predictor comparison on 4 seeds (TASK-20261226-048, b10)")
    add("**Diagnostics, no gate.** Rules: [TASK-046 README](../2026-12-23_predictor_ab_oracle_limits/README.md) and section 2 of [README.md](README.md). "
        "Written by `report_e1.py` from the result files; do not edit by hand. `python3 docs/experiments/2026-12-26_phase1_final/report_e1.py --check` compares every line with them.")

    add("## Result")
    add("**No verdict changed from 2 to 4 seeds. W2 and X1 are sufficient, W0 and X0 are not.** The two new seeds alone give the same verdicts.")
    add("\n".join([
        f"* **X0 fails only the reward line:** MSE ratio {f3(m('X0', 'reward_mse_ratio'))}, line 0.30. W0 misses all four lines.",
        f"* **X1 has the lowest reward error:** {f3(m('X1', 'reward_mse_ratio'))}, against {f3(m('W2', 'reward_mse_ratio'))} for W2.",
        f"* **W2's tightest line is reward.** Its worst seed (7403) has {f3(v('W2', 'reward_mse_ratio')[3])}. At 200k-300k transitions its mean is {f3(st.mean(v('W2', 'reward_mse_ratio', part=WINDOW)))}, above the line (exploratory).",
        f"* **Iron is still mostly missed and stone tools are unreliable; the pooled lines hide it.** Of {tot('collect_iron')} successful iron collections W2 predicts {found('W2', 'collect_iron')} and X1 {found('X1', 'collect_iron')}.",
        "* X1 is \"P5: admissible (owner ruling 2026-12-26)\" and stays the owner's choice for the later phases. E3 stays NO-GO."]))

    add("## Sources")
    add("\n".join([
        "* W0 and W2, seeds 7400-7401: `results/E1` of TASK-046 (Kaggle T4). W0 and W2, seeds 7402-7403: [results/E1](results/E1) here (Kaggle T4).",
        "* X0 and X1, seeds 7400-7403: [results/E1](results/E1) here (Kaggle CPU). The old PC values are shown below and are not in any mean.",
        "* **W1 stays at 2 seeds** (7400-7401). It is shown for context and is not compared with the 4-seed means.",
        "* The quota rule was not triggered ([SMOKE.md](SMOKE.md)): neither W0 nor the extension was dropped, so n = 4.",
        f"* Range: updates 172-244, {get('W0', 7400)['steps']:,} transitions per seed. A transition is scored only by a model that has not trained on it.",
        "* `reward_pct` in the predictor files is the logging policy's, not a score of the predictor. It is not used here."]))

    add("## Scores against the registered lines")
    add("SE = sample SD / sqrt(n). The lines are applied to the unrounded mean.")
    rows = []
    for k in KEYS:
        for a in ("W0", "W1", "W2", "X0", "X1"):
            x = v(a, k)
            rows.append([SHORT[k], name(a), *map(f4, x), *["-"] * (4 - len(x)), pm(x), yes(met(x, k))])
    add(ap.table(["metric and line", "arm", *map(str, S4), "mean ± SE", "met"], rows))

    add("## Verdicts: 2 seeds, 4 seeds, and the new seeds alone")
    add("Owner's line = the first three metrics. Sufficient = the owner's line and the added success recall. \"Old\" uses the TASK-046 files, for the trees the PC values.")
    rows = []
    for a in ARMS:
        o, n4, n2 = verdict(a, OLD, old), verdict(a, S4), verdict(a, NEW)
        rows.append([a, yes(all(n4[:3])), yes(n4[3]), yes(all(n4)), yes(all(o)), yes(all(n2)), "no" if o == n4 else "**yes**"])
    add(ap.table(["arm", "owner's line, 4 seeds", "added recall, 4 seeds", "**sufficient, 4 seeds**", "old, 7400-7401", "new, 7402-7403", "any line changed"], rows))
    add("Means of the two pairs of seeds (7400-7401 / 7402-7403):")
    add(ap.table(["arm", *(SHORT[k] for k in KEYS)], [[a, *(f"{f4(m(a, k, OLD))} / {f4(m(a, k, NEW))}" for k in KEYS)] for a in ARMS]))
    add("The old seeds had already given these verdicts, so only the new pair is fresh evidence. It is 2 seeds.")

    add("## Trees: old PC values beside the new Kaggle values")
    rows = [[a, s, *(f"{f4(get(a, s, src=old)[k])} / {f4(get(a, s)[k])}" for k in KEYS)] for a in ("X0", "X1") for s in OLD]
    add(ap.table(["arm", "seed", *(SHORT[k] + ", PC / Kaggle" for k in KEYS)], rows))
    add("All stored scores of these four runs are identical on both lanes, not only the four above. This shows that the tree runs repeat; it adds no evidence about new data.")

    add("## Recall per event type")
    add("Share of the successful attempts that the arm predicts as a success. `found / successes (recall)`; \"-\" = no success in that log, so no recall. No line is registered for single types.")
    for t in RARE:
        cell = lambda a, s: f"{hits(a, s, t)} / {typ(a, s, t)['successes']} ({100 * typ(a, s, t)['success_recall']:.1f} %)" if typ(a, s, t)["successes"] else "-"
        rows = [[a, *(cell(a, s) for s in S4), f"{found(a, t)} / {tot(t)} ({100 * found(a, t) / tot(t):.1f} %)"] for a in ARMS]
        add(f"**`{t}`**, attempts {' / '.join(str(typ('W0', s, t)['n']) for s in S4)}:", "", ap.table(["arm", *map(str, S4), "all four logs"], rows))
    add("\n".join([
        f"* **Iron:** {tot('collect_iron')} successes in four logs, none in 7402. The counts are too small to rank the arms.",
        f"* **Stone tools:** no arm is reliable. W2 finds {100 * found('W2', 'make_stone_pickaxe') / tot('make_stone_pickaxe'):.1f} % of the stone pickaxes and {100 * found('W2', 'make_stone_sword') / tot('make_stone_sword'):.1f} % of the stone swords, "
        f"X1 {100 * found('X1', 'make_stone_pickaxe') / tot('make_stone_pickaxe'):.1f} % and {100 * found('X1', 'make_stone_sword') / tot('make_stone_sword'):.1f} %. On 7402 W2 falls to {100 * typ('W2', 7402, 'make_stone_pickaxe')['success_recall']:.1f} % and {100 * typ('W2', 7402, 'make_stone_sword')['success_recall']:.1f} %.",
        f"* **Coal** is learned: X1 {100 * found('X1', 'collect_coal') / tot('collect_coal'):.1f} %, W2 {100 * found('W2', 'collect_coal') / tot('collect_coal'):.1f} %.",
        "* **Iron pickaxe, iron sword and diamond never succeed** in this range of any log (attempts, sum of four logs: "
        + ", ".join(f"`{t}` {sum(typ('W0', s, t)['n'] for s in S4):,}" for t in NEVER) + "). Nothing is known about predicting them."]))

    add("## Learning curve")
    add("Each point covers the 10 rollouts (40,960 transitions) after it. Mean of the seeds; W1 has 2 seeds, the other arms 4.")
    for k in KEYS:
        rows = [[f"{c['transitions']:,}", *(f"{st.mean(curve(a, i, k)):.3f} ± {ap.se(curve(a, i, k)):.3f}" for a in ("W0", "W1", "W2", "X0", "X1"))]
                for i, c in enumerate(get("W0", 7400, "curve"))]
        add(f"{SHORT[k]}:", "", ap.table(["transitions", *map(name, ("W0", "W1", "W2", "X0", "X1"))], rows))

    af = [st.mean(get("W0", s, "curve")[i]["score"]["pooled"]["always_fails"] for s in S4) for i in (0, -1)]
    add(f"W0's accuracy falls because attempts fail less often as the policy improves: always predicting a failure scores {f3(af[0])} at the first point and {f3(af[1])} at the last. Early accuracy is therefore no sign of skill; recall is.")

    add("## Exploratory: W2 at 200k-300k transitions")
    add("Rollouts 50-73, where imagination would have started. **Exploratory: not registered, decides nothing.** The files hold this window and the whole log for W2 only.")
    rows = [[lab, SHORT[k], *map(f4, v("W2", k, part=p)), pm(v("W2", k, part=p)), yes(met(v("W2", k, part=p), k))] for lab, p in (("200k-300k", WINDOW), ("whole log", "whole_log")) for k in KEYS]
    add(ap.table(["range", "metric and line", *map(str, S4), "mean ± SE", "would meet the line"], rows))
    add("W2 misses the reward line in both ranges. The registered range (the last 30 % of training) is the one that favours it.")

    add("## What this does not show")
    add("\n".join([
        "* **Use inside imagination or planning.** Every score is one step ahead on the logging policy's own actions. No predictor was used by a policy.",
        "* **Iron tools and diamond.** They never succeed in the scored range.",
        "* **Why W2 beats W1 (on seeds 7400-7401).** W2 differs in the input representation, has 16 steps of context and reads out the reward differently. No run separates these, and W1 has 2 seeds.",
        "* **Which part of X1 helps.** It adds relational features and episode memory together.",
        "* **Trees against networks in general.** The arms train on different amounts of past data and one fixed setting each.",
        "* **Independent evidence from four seeds.** Two of them had already been seen when the extension was registered."]))
    return "\n".join(out).rstrip() + "\n"


def claims():
    """The statements of the prose that no table cell carries. Returns those that are false."""
    want = {"W0": (False,) * 4, "W2": (True,) * 4, "X0": (True, False, True, True), "X1": (True,) * 4}
    margin = lambda a, k: next(s * (st.mean(v(a, k)) - line) / line for q, line, s in ap.E1_LINES if q == k)
    share = lambda a, t: found(a, t) / tot(t)
    same = lambda a, s: json.dumps(ap.row(old["E1", a, s])["predictor_score"], sort_keys=True) == json.dumps(ap.row(new["E1", a, s])["predictor_score"], sort_keys=True)
    c = {
        "verdicts, 4 seeds, old pair and new pair": all(verdict(a, S4) == verdict(a, NEW) == verdict(a, OLD, old) == w for a, w in want.items()),
        "X1 has the lowest reward error": min(ARMS, key=lambda a: st.mean(v(a, "reward_mse_ratio"))) == "X1",
        "W2's worst reward seed is 7403": max(v("W2", "reward_mse_ratio")) == v("W2", "reward_mse_ratio")[3],
        "W2's nearest line in SE is reward": min(KEYS, key=lambda k: abs(margin("W2", k)) / ap.se(v("W2", k))) == "reward_mse_ratio",
        "W2 misses the reward line at 200k-300k and over the whole log": not any(met(v("W2", "reward_mse_ratio", part=p), "reward_mse_ratio") for p in (WINDOW, "whole_log")),
        "W2 beats W1 on the shared seeds": all((x > y) == (k != "reward_mse_ratio") for k in KEYS for x, y in zip(v("W2", k, OLD), v("W1", k))),
        "window and whole log stored for W2 only": all((p in ap.row(runs["E1", a, s])["predictor_score"]) == (a == "W2") for a in ARMS for s in S4 for p in (WINDOW, "whole_log")),
        "trees identical on both lanes": all(same(a, s) for a in ("X0", "X1") for s in OLD),
        "iron: under half found, none in 7402": all(share(a, "collect_iron") < 0.5 for a in ARMS) and typ("W0", 7402, "collect_iron")["successes"] == 0,
        "stone tools: no arm at 0.95": all(share(a, t) < 0.95 for a in ARMS for t in RARE[2:]),
        "coal: W2 and X1 above 0.9": share("W2", "collect_coal") > 0.9 and share("X1", "collect_coal") > 0.9,
        "iron tools and diamond never succeed": not any(typ(a, s, t)["successes"] for a in ARMS for s in S4 for t in NEVER),
        "lanes": all(new["E1", a, s]["predictor"]["lane"].startswith("kaggle-cpu") for a in ("X0", "X1") for s in S4)
        and all(old["E1", a, s]["predictor"]["lane"] == "pc-cpu" for a in ("X0", "X1") for s in OLD)
        and all(runs["E1", a, s]["provenance"]["device"] == "Tesla T4" for a in ("W0", "W2") for s in S4),
        "X1 label": all(new["E1", "X1", s]["predictor"]["label"] == "P5: admissible (owner ruling 2026-12-26)" for s in S4),
        "four seeds per arm": all(("E1", a, s) in runs for a in ARMS for s in S4),
    }
    return [k for k, ok in c.items() if not ok]


def files():
    """Rule checks of the stored files, and the pooled scores re-derived from the counts per event type."""
    bad = [x for x in ap.problems(old, {})]
    bad += [x for x in ap.problems(runs, {}) if not x.endswith(": label")]   # X1 carries the label of the ruling now, see claims()
    n = 0
    for (_, a, s) in runs:
        if a == "translog":
            continue
        for part, h in [("headline", get(a, s))] + [(f"curve {c['transitions']}", c["score"]) for c in get(a, s, "curve")]:
            if "per_type" not in h:
                continue
            q = [t for t in h["per_type"].values() if t["n"]]
            att, suc = sum(t["n"] for t in q), sum(t["successes"] for t in q)
            acc = sum(t["accuracy"] * t["n"] for t in q) / att
            rec = sum(t["success_recall"] * t["successes"] for t in q if t["successes"]) / suc
            n += 2
            bad += [f"{a}__s{s} {part} {k}" for k, x in (("success_accuracy", acc), ("success_recall", rec)) if abs(x - h[k]) > 1e-9]
    return n, bad


def main():
    text = report()
    if "--check" not in sys.argv[1:]:
        with open(REPORT, "w", encoding="utf-8") as h:
            h.write(text)
        return
    with open(REPORT, encoding="utf-8") as h:
        got = h.read()
    a, b = got.splitlines(), text.splitlines()
    bad = [f"line {i + 1}: {x[:120]!r}" for i, (x, y) in enumerate(zip(a, b)) if x != y]
    bad += [f"{len(a)} lines, {len(b)} expected"] if len(a) != len(b) else []
    n, fbad = files()
    cbad = claims()
    print(f"RESULTS_E1.md: {len(ap.NUM.findall(got))} numbers in {len(a)} lines compared, {len(bad)} mismatches")
    print(f"result files: {len(old) + len(new)} read, {n} pooled scores re-derived, {len(fbad)} violations")
    print(f"statements: {len(cbad)} false")
    for x in bad + fbad + cbad:
        print("  MISMATCH", x)
    sys.exit(1 if bad or fbad or cbad else 0)


if __name__ == "__main__":
    main()
