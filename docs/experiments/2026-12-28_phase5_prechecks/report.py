#!/usr/bin/env python3
"""Tables of the Phase 5 pre-checks C1 and C2 (TASK-20261228-051), standard library only.

    python3 docs/experiments/2026-12-28_phase5_prechecks/report.py

Reads results/P<0,1,2,4>__s<8000-8009>.json and prints every table that RESULTS.md quotes.
Rules: README.md section 3. d = arm minus P0, paired by seed; SD with n - 1; SE = SD / sqrt(n); unrounded values.
"""
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ARMS = ("P0", "P1", "P2", "P4")
SEEDS = range(8000, 8010)
METRICS = ("reward_pct", "score_pct")
PARAMS = {"P0": (1254358, 879763), "P1": (1254375, 879780), "P2": (1324519, 949924), "P4": (1329127, 954532)}
A1_EFFECT, B3_MARGIN = 1.09, 2.0  # README.md section 3
ACTIONS = ("noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant",
           "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword")
ADJUSTED = (5,) + tuple(range(7, 17))
DO, B = 5, 3.0
ACH = ("collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink", "make_wood_pickaxe", "make_wood_sword",
       "place_plant", "defeat_zombie", "collect_stone", "place_stone", "eat_plant", "defeat_skeleton", "make_stone_pickaxe",
       "make_stone_sword", "wake_up", "place_furnace", "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe",
       "make_iron_sword")


def load():
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            f = HERE / "results" / f"{arm}__s{seed}.json"
            if not f.exists():
                print(f"MISSING: {f.name}")
                continue
            r = json.loads(f.read_text())
            row, = r["per_seed"]
            assert row["seed"] == seed and r["env_steps_total"] == 999424 and row["eval_episodes"] == 256, f.name
            assert (r["params_total"], r["params_deployed"]) == PARAMS[arm], f.name
            assert r["phase"] == 5 and r["gate_id"] is None and r["gate_eligible"] is False, f.name
            assert arm != "P1" or row["branch_match"] == 1.0, f.name
            runs[arm, seed] = r, row
    return runs


def table(title, head, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def stats(x):
    sd = stdev(x)
    return mean(x), sd, sd / math.sqrt(len(x))


def c1_label(m, se):
    if m - 2 * se > 0:
        return "HELPS" + (f", but smaller than the {A1_EFFECT} that line A1 can detect" if m + 2 * se < A1_EFFECT else "")
    return "NO HELP" if m + 2 * se < A1_EFFECT else "UNRESOLVED"


def c2_label(m, se):
    out = "INSIDE" if m - 2 * se > -B3_MARGIN else "OUTSIDE" if m + 2 * se < -B3_MARGIN else "UNRESOLVED"
    return out + (", NO ROOM FOR A CHECK" if -m + 2 * se < A1_EFFECT else "")


def main():
    runs = load()
    col = {a: [runs[a, s][1] for s in SEEDS if (a, s) in runs] for a in ARMS}
    d = {}
    for arm in ARMS[1:]:
        seeds = [s for s in SEEDS if (arm, s) in runs and ("P0", s) in runs]
        for m in METRICS:
            d[arm, m] = {s: runs[arm, s][1][m] - runs["P0", s][1][m] for s in seeds}

    rows = []
    for arm in ARMS[1:]:
        x = list(d[arm, "reward_pct"].values())
        m, sd, se = stats(x)
        label = c1_label(m, se) if arm == "P1" else c2_label(m, se)
        if len(x) < 10:
            label += f" (n = {len(x)})"
        rows.append((arm, len(x), f"{m:+.3f}", f"{sd:.3f}", f"{se:.3f}", f"{m - 2 * se:+.3f}", f"{m + 2 * se:+.3f}", f"**{label}**"))
    table("T1. Registered readings (reward_pct)", ("arm", "n", "mean d", "SD", "SE", "mean - 2 SE", "mean + 2 SE", "label"), rows)

    for i, m in enumerate(METRICS):
        rows = []
        for s in SEEDS:
            rows.append([s] + [f"{runs[a, s][1][m]:.2f}" if (a, s) in runs else "missing" for a in ARMS]
                        + [f"{d[a, m][s]:+.2f}" if s in d[a, m] else "missing" for a in ARMS[1:]])
        st = [stats([r[m] for r in col[a]]) for a in ARMS] + [stats(list(d[a, m].values())) for a in ARMS[1:]]
        for j, name in enumerate(("mean", "SD", "SE")):
            rows.append([f"**{name}**"] + [f"{v[j]:+.2f}" if k >= 4 and j == 0 else f"{v[j]:.2f}" for k, v in enumerate(st)])
        table(f"T{i + 2}. {m} per seed", ["seed", *ARMS] + [f"{a} - P0" for a in ARMS[1:]], rows)

    rows = []
    for arm in ARMS[1:]:
        for m in METRICS:
            mu, sd, se = stats(list(d[arm, m].values()))
            rows.append((arm, m, f"{mu:+.2f}", f"{sd:.2f}", f"{se:.2f}", f"{mu - 2 * se:+.2f} to {mu + 2 * se:+.2f}",
                         *(f"{2.84 * sd / math.sqrt(n):.2f}" for n in (10, 20, 30))))
    table("T4. d and the detectable effect, 2.84 x SD / sqrt(n)",
          ("arm", "metric", "mean d", "SD", "SE", "mean -+ 2 SE", "n = 10", "n = 20", "n = 30"), rows)

    rows = []
    for arm in ("P2", "P4"):
        for key, name in (("commit_f", "f, evaluation"), ("train_commit_f", "f, training"),
                          ("decisions_per_env_step", "decisions per env step (P0 = 1)"),
                          ("acting_macs_rel", "multiply-adds per env step / P0"),
                          ("train_decisions_left_out", "training decisions left out")):
            x = [r[key] for r in col[arm]]
            mu, sd, se = stats(x)
            rows.append((arm, name, f"{mu:.4f}", f"{sd:.4f}", f"{se:.4f}", f"{min(x):.4f} to {max(x):.4f}",
                         f"{2.84 * sd / math.sqrt(20):.4f}"))
    table("T5. Commit statistics", ("arm", "quantity", "mean", "SD", "SE", "range", "detectable at n = 20"), rows)

    rows = []
    for a in ADJUSTED:
        s = [r["succ_scale_final"][a] for r in col["P1"]]
        adj = [r["succ_adjust_final"][a] for r in col["P1"]]
        rows.append((ACTIONS[a], f"{mean(s):+.3f}", f"{min(s):+.3f} to {max(s):+.3f}", f"{mean(adj):+.2f}", f"{min(adj):+.2f} to {max(adj):+.2f}",
                     f"{100 * mean(r['succ_rate'][a] for r in col['P1']):.2f}"))
    rows.append(("noop (not adjusted)", "0", "0", "0", "0", f"{100 * mean(r['succ_rate'][0] for r in col['P1']):.2f}"))
    table("T6. P1: final scales s, adjustment 3 x tanh(4 s), share of successful branches in training",
          ("action", "s, mean", "s, range", "adjustment, mean", "adjustment, range", "success, %"), rows)
    print("\nFinal scale s per seed:\n")
    print("| seed | " + " | ".join(ACTIONS[a] for a in ADJUSTED) + " |\n|" + "---|" * 12)
    for r in col["P1"]:
        print(f"| {r['seed']} | " + " | ".join(f"{r['succ_scale_final'][a]:+.3f}" for a in ADJUSTED) + " |")
    use = [abs(r["succ_adjust_curve"][4][DO]) / B for r in col["P1"]]
    weak = sum(u < 0.5 for u in use)
    print(f"\nWeak-control flag: |tanh(g s[do])| in bin 5 of 10 (ends at 507,904 env steps) is {min(use):.3f} to {max(use):.3f}; "
          f"below 0.5 in {weak} of {len(use)} seeds; flag {'SET: weak control: the signal was not used' if weak > len(use) / 2 else 'not set'}.")

    rows = []
    for a in ARMS:
        w, t = [r["wall_seconds"] for r in col[a]], [r["train_seconds"] for r in col[a]]
        rows.append((a, f"{PARAMS[a][0]:,}", f"{PARAMS[a][1]:,}", f"{mean(w) / 3600:.3f}", f"{min(w) / 3600:.3f} to {max(w) / 3600:.3f}",
                     f"{sum(w) / 3600:.2f}", f"{mean(t):.0f}", f"{mean(999424 / x for x in t):,.0f}", f"{mean(w) / mean(r['wall_seconds'] for r in col['P0']):.2f}"))
    table("T7. Size and time", ("arm", "params_total", "params_deployed", "GPU-h per run", "range", "GPU-h, all runs", "train_seconds",
                                "env steps per s", "wall / P0"), rows)
    print(f"\nGPU-hours of all {len(runs)} runs: {sum(r['wall_seconds'] for _, r in runs.values()) / 3600:.2f}")

    rows = []
    for a in ARMS:
        g = [r["train_diag"] for r in col[a]]
        rows.append((a, *(f"{mean(x[k][-1] for x in g):.4f}" for k in ("entropy", "approx_kl", "clip_frac")),
                     *(f"{mean(mean(x[k]) for x in g):.4f}" for k in ("entropy", "approx_kl", "clip_frac")),
                     f"{mean(r['eval_mean_length'] for r in col[a]):.1f}", sum(r["eval_censored"] for r in col[a])))
    table("T8. Training diagnostics (last of 10 bins, then mean of the bins) and evaluation episodes",
          ("arm", "entropy, last", "KL, last", "clip share, last", "entropy", "KL", "clip share", "episode length", "censored"), rows)

    rows = []
    for i, name in enumerate(ACH):
        r = [mean(x["achievement_rates_pct"][i] for x in col[a]) for a in ARMS]
        rows.append((name, *(f"{v:.2f}" for v in r), *(f"{v - r[0]:+.2f}" for v in r[1:])))
    table("T9. POST HOC, not registered: achievement rates, %, mean over seeds", ["achievement", *ARMS] + [f"{a} - P0" for a in ARMS[1:]], rows)

    z = ACH.index("defeat_zombie")
    print(f"\nPOST HOC: defeat_zombie alone moves the P1 reward_pct by "
          f"{(mean(x['achievement_rates_pct'][z] for x in col['P1']) - mean(x['achievement_rates_pct'][z] for x in col['P0'])) / 22:+.2f} points (rate difference / 22).")

    # What the measured SD of d means for the lines of PROPOSAL.md. Margins, limits and formulas are those of that file.
    sd = {a: stdev(d[a, "reward_pct"].values()) for a in ARMS[1:]}
    sds = stdev(d["P1", "score_pct"].values())
    det = lambda v, n: 2.84 * v / math.sqrt(n)
    rows = [("A1", 20, "P1", f"true gain of {det(sd['P1'], 20):.2f} for each condition"),
            ("A2", 10, "P1", f"true gain of {det(sd['P1'], 10):.2f} reward_pct and {det(sds, 10):.2f} score_pct"),
            ("A3", 20, "P1", f"true d of {-1 + det(sd['P1'], 20):+.2f} against the control at full steps; gain of {det(sd['P1'], 20):.2f} at equal steps"),
            ("B1", 20, "P4", f"true d of {-2 + det(sd['P4'], 20):+.2f} or more"),
            ("B2", 30, "P2", f"true d of {-1 + det(sd['P2'], 30):+.2f} or more"),
            ("B3", 20, "P4", f"as B1; and {det(sd['P4'], 20):.2f} better than random acceptance (SD of that difference assumed equal)")]
    table("T10. Lines of PROPOSAL.md with the measured SD of d: needed for 80 % power", ("line", "seeds", "SD from", "needs"), rows)
    print(f"\nSeeds per arm for a detectable effect of {A1_EFFECT} with the SD of P1: {math.ceil((2.84 * sd['P1'] / A1_EFFECT) ** 2)}")
    for arm, limit in (("P2", 0.90), ("P4", 0.75)):
        w, n = (mean(r[k] for r in col[arm]) for k in ("acting_macs_rel", "decisions_per_env_step"))
        print(f"{arm}: work left for a check under the limit {limit:.2f}: {(limit - w) / n * 872960:,.0f} multiply-adds per decision")
    h = {a: mean(r["wall_seconds"] for r in col[a]) / 3600 for a in ARMS}
    print(f"GPU-hours without a check: B1 {20 * (h['P0'] + h['P4']):.1f}, B2 {30 * (h['P0'] + h['P2']):.1f}, B3 {20 * h['P0'] + 40 * h['P4']:.1f}; "
          f"20 new pairs of P0 and P1 {20 * (h['P0'] + h['P1']):.1f}")


if __name__ == "__main__":
    main()
