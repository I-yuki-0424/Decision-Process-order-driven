"""TASK-046 audit: recompute every table of the predictor A/B and oracle-limit runs (E1-E5) from the committed result files.
Standard library only; nothing is trained and no result file is changed.

  python3 scripts/aggregate_predab.py > docs/experiments/2026-12-23_predictor_ab_oracle_limits/TABLES.md
  python3 scripts/aggregate_predab.py --check     # compare the numbers printed in E1_*.md, EVENTS.md, E2.md, E3.md, E5.md; exit 1 on a mismatch

SE = sample standard deviation / sqrt(n). Decision lines are those of README.md. The means are compared unrounded.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from result_schema import load_result, validate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "docs", "experiments", "2026-12-23_predictor_ab_oracle_limits")
OTHER = os.path.join(REPO, "docs", "experiments")
S4, S2 = (7400, 7401, 7402, 7403), (7400, 7401)
E2_ARMS, E3_ARMS, E5_ARMS = ("C0", "r1", "r2", "r4"), ("adj_r2", "view_r2", "adj_r4", "view_r4"), ("simvec", "simmap")
E1_ARMS = ("W0", "W1", "W2", "X0", "X1")
E1_HEAD = ["W0", "W1", "W2", "X0", "X1 [P5: admissible (owner ruling 2026-12-26)]"]
E1_LINES = (("success_accuracy", 0.95, 1), ("reward_mse_ratio", 0.30, -1), ("inv_intr_exact", 0.80, 1), ("success_recall", 0.95, 1))
GO_REWARD, GO_SCORE, TRIGGER = 56.5, 16.77, 1.0
METRICS = ("reward_pct", "score_pct")
nan = float("nan")
# order of achievement_rates_pct (mlflow_ingest.ACHIEVEMENT_NAMES; copied because that module needs yaml)
NAMES = (
    "collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink", "make_wood_pickaxe", "make_wood_sword", "place_plant",
    "defeat_zombie", "collect_stone", "place_stone", "eat_plant", "defeat_skeleton", "make_stone_pickaxe", "make_stone_sword", "wake_up",
    "place_furnace", "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe", "make_iron_sword")


# ---- loading ----------------------------------------------------------------------------------------------------------
def load():
    runs = {}
    for f in sorted(glob.glob(os.path.join(EXP, "results", "E*", "*__s*.json"))):
        arm, seed = os.path.basename(f)[:-5].split("__s")
        runs[os.path.basename(os.path.dirname(f)), arm, int(seed)] = load_result(f)
    jobs = {}   # (experiment, job name) -> (kernel, return code, seconds), from the committed kernel logs
    for f in sorted(glob.glob(os.path.join(EXP, "results", "E*", "logs", "kernel_*.log"))):
        with open(f, encoding="utf-8") as h:
            for m in re.finditer(r"gpu\d (\S+): rc=(-?\d+) (\d+)s", h.read()):
                jobs[f.split(os.sep)[-3], m[1]] = (os.path.basename(f)[7:-4], int(m[2]), int(m[3]))
    return runs, jobs


def row(d):
    return d["per_seed"][0]


def head(runs, arm, seed, part="headline"):
    return row(runs["E1", arm, seed])["predictor_score"][part]


def exp_of(arm):
    return "E2" if arm in E2_ARMS else "E3" if arm in E3_ARMS else "E5"


def vals(runs, arm, metric, seeds=S4):
    return [row(runs[exp_of(arm), arm, s])[metric] for s in seeds]


def diff(runs, a, b, metric, seeds=S4):
    return [x - y for x, y in zip(vals(runs, a, metric, seeds), vals(runs, b, metric, seeds))]


def se(v):
    return st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else nan


def rates(runs, arm, seeds=S4):
    return [st.mean(row(runs[exp_of(arm), arm, s])["achievement_rates_pct"][i] for s in seeds) for i in range(22)]


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pm(v, sign=""):
    return f"{st.mean(v):{sign}.3f} ± {se(v):.3f}"


def fmt(x, d=1, scale=100.0):
    return "-" if x != x else f"{x * scale:.{d}f}"


# ---- TABLES.md --------------------------------------------------------------------------------------------------------
def problems(runs, jobs):
    """Rule checks that the stored files alone can decide. Returns a list of violations."""
    bad = []
    for (e, arm, s), d in runs.items():
        k, r, p = f"{e}/{arm}__s{s}", row(d), d["provenance"]
        want = {"E1": "diag-translog" if arm == "translog" else "diag-predictor-ab", "E3": "oracle-diag-gate", "E5": "oracle-diag-factorial",
                "E2": "EP-A-tuning" if arm == "C0" else "oracle-diag-ratio"}[e]
        aux = (d["config"].get("imagined_steps_total") or 0)
        pk = p["packages"]
        tests = dict(
            schema=not validate(d), protocol=d["protocol"] == want, role=d["role"] == ("tune" if arm == "C0" else "diag"),
            gate=d["gate_id"] is None and d["gate_eligible"] is False, clean=p["git_dirty"] is False, seed=d["seeds"] == [s] and s in S4,
            steps=d["env_steps_total"] == 999424, auxiliary=d["env_steps_auxiliary"] == aux, episodes=r["eval_episodes"] == 256 and r["eval_censored"] == 0,
            pins=(pk["craftax"], pk["jax"], pk["flax"], pk["optax"]) == ("1.7.0", "0.12.1", "0.12.12", "0.2.9"),
            reward=abs(sum(r["achievement_rates_pct"]) / 22 - r["reward_pct"]) < 1e-3,
            score=abs(math.exp(sum(math.log1p(x) for x in r["achievement_rates_pct"]) / 22) - 1 - r["score_pct"]) < 1e-3)
        if e != "E1":
            tests["job"] = jobs.get((e, f"{arm}__s{s}"), (0, 1))[1] == 0
        if e == "E1" and arm != "translog":
            log = runs["E1", "translog", s]
            tests["log"] = d["log_sha256"] == log["translog"]["manifest_sha256"]
            h, h0 = head(runs, arm, s), head(runs, "W0", s)
            tests["same_events"] = all((h["per_type"][t]["n"], h["per_type"][t]["successes"]) == (h0["per_type"][t]["n"], h0["per_type"][t]["successes"])
                                       for t in h["per_type"])
        if arm == "X1":
            tests["label"] = d["predictor"].get("label", "").startswith("P5-pending")  # label stored before the 2026-12-26 ruling
        bad += [f"{k}: {n}" for n, ok in tests.items() if not ok]
    return bad


def tables(runs, jobs):
    out = ["# Recomputed tables, E1-E5 (TASK-20261223-046)", "",
           "Generated by `python3 scripts/aggregate_predab.py` from `results/**/*.json` and the kernel logs. Do not edit. Interpretation: [RELIABILITY.md](RELIABILITY.md).",
           "SE = sample standard deviation / sqrt(n). Differences are paired by seed. **X1 is P5: admissible (owner ruling 2026-12-26).** "
           "The stored result files keep the label written before that ruling.", ""]
    add = lambda *x: out.extend([*x, ""])
    bad = problems(runs, jobs)
    add("## Stored-file checks", f"{len(runs)} result files. Checked per file: schema v2 complete, protocol and role label, `gate_id` null and `gate_eligible` false, `git_dirty` "
        "false, seed 7400-7403, 999,424 env steps, simulator steps of imagination in `env_steps_auxiliary`, 256 uncensored episodes, pinned craftax / jax / flax / optax, "
        "both metrics re-derived from the 22 rates, kernel job rc 0, E1: the sha256 of the log and equal event counts for all arms, the label of X1.",
        "Violations: " + ("; ".join(bad) if bad else "**none**") + ".")

    add("## Every policy run (E2, E3, E5 and the E1 log runs)")
    rows = []
    for (e, arm, s), d in runs.items():
        if e == "E1" and arm != "translog":
            continue
        r, j = row(d), jobs.get((e, f"{arm}__s{s}"), ("?", "?", "?"))
        rows.append([e, arm, s, f"{r['reward_pct']:.3f}", f"{r['score_pct']:.3f}", f"{r['eval_mean_length']:.0f}", f"{r['train_seconds']:.0f}",
                     f"{r['wall_seconds']:.0f}" if r.get("wall_seconds") else "-", j[2], f"{d['env_steps_auxiliary']:,}", d["git_commit"][:8],
                     d["provenance"]["code_sha256"][:8], j[0], d["provenance"]["device"]])
    add(table(["exp", "arm", "seed", "reward_pct", "score_pct", "episode length", "train s", "wall s", "job s", "simulator steps", "commit", "code", "kernel (Kaggle)", "device"], rows))

    add("## Means of the policy arms")
    rows = []
    for arm in E2_ARMS + E3_ARMS + E5_ARMS:
        seeds = S2 if arm in E5_ARMS else S4
        rows.append([exp_of(arm), arm, len(seeds)] + [pm(vals(runs, arm, m, seeds)) for m in METRICS]
                    + [f"{st.mean(row(runs[exp_of(arm), arm, s])['wall_seconds'] for s in seeds):.0f}"])
    for arm in ("C0", "r1"):
        rows.append(["E2", arm + " (seeds 7400-7401 only)", 2] + [pm(vals(runs, arm, m, S2)) for m in METRICS] + ["-"])
    add(table(["exp", "arm", "n", "reward_pct", "score_pct", "mean wall s"], rows))

    add("## Paired differences")
    pairs = [(a, "C0", S4) for a in E2_ARMS[1:] + E3_ARMS] + [("r2", "r1", S4), ("r4", "r2", S4)] + [(a, b, S4) for a in E3_ARMS for b in ("r2", "r4") if b == "r2" or "r4" in a]
    pairs += [("simvec", "simmap", S2)] + [(a, b, S2) for a in E5_ARMS for b in ("r1", "C0")]
    rows = []
    for a, b, seeds in pairs:
        r, c = (diff(runs, a, b, m, seeds) for m in METRICS)
        rows.append([f"{a} - {b}", len(seeds), " / ".join(f"{x:+.2f}" for x in r), pm(r, "+"), f"{st.mean(r) / se(r):+.1f}", " / ".join(f"{x:+.2f}" for x in c), pm(c, "+")])
    add(table(["difference", "n", "reward_pct per seed", "mean ± SE", "mean / SE", "score_pct per seed", "mean ± SE"], rows))

    add("## Decision lines of E2 and E3")
    d = diff(runs, "r4", "r2", "reward_pct")
    add(f"E2 trigger, r4 - r2 > {TRIGGER}: {st.mean(d):+.3f} ± {se(d):.3f}, distance {st.mean(d) - TRIGGER:+.3f} = {(st.mean(d) - TRIGGER) / se(d):+.2f} SE -> **{'yes' if st.mean(d) > TRIGGER else 'no'}**.")
    rows = []
    for arm in E3_ARMS + ("r1", "r2", "r4"):
        r, c = vals(runs, arm, "reward_pct"), vals(runs, arm, "score_pct")
        go = st.mean(r) >= GO_REWARD and st.mean(c) > GO_SCORE
        rows.append([arm + ("" if arm in E3_ARMS else " (ungated, not a candidate for the line)"), pm(r), f"{st.mean(r) - GO_REWARD:+.3f}", f"{(st.mean(r) - GO_REWARD) / se(r):+.1f}",
                     f"{max(r):.2f}", f"{st.mean(c):.3f}", f"{(st.mean(c) - GO_SCORE) / se(c):+.1f}", "GO" if go else "no"])
    add(f"E3, GO = mean reward_pct >= {GO_REWARD} and mean score_pct > {GO_SCORE}:", "",
        table(["arm", "reward_pct", "distance", "in SE", "best seed", "score_pct", "distance in SE", "meets both"], rows))

    add("## Discard shares of E3 (percent of imagined transitions)")
    rows = []
    for arm in E3_ARMS:
        for s in S4:
            g = row(runs["E3", arm, s])["dyna_diag"]
            rows.append([arm, s] + [f"{100 * g[k + '_mean']:.1f}" for k in ("gate_a", "gate_b", "gate_both", "gate_kept")] + [f"{g['gate_effective_ratio']:.2f}"])
    add(table(["arm", "seed", "rule (a)", "rule (b)", "both", "kept", "kept imagined : real"], rows))

    add("## Achievement rates (%, mean over the seeds)")
    arms = E2_ARMS + E3_ARMS + E5_ARMS
    cols = [rates(runs, a, S2 if a in E5_ARMS else S4) for a in arms]
    add(table(["achievement"] + [a + (" (2 seeds)" if a in E5_ARMS else "") for a in arms], [[n] + [f"{c[i]:.1f}" for c in cols] for i, n in enumerate(NAMES)]))

    add("## E1: headline (updates 172-244, 299,008 transitions)")
    rows = []
    for arm in E1_ARMS:
        ok = []
        for k, line, sgn in E1_LINES:
            v = [head(runs, arm, s)[k] for s in S2]
            m = st.mean(v)
            ok.append(m >= line if sgn > 0 else m <= line)
            rows.append([E1_HEAD[E1_ARMS.index(arm)], k, f"{'>=' if sgn > 0 else '<='} {line}", *(f"{x:.4f}" for x in v), f"{m:.4f} ± {se(v):.4f}",
                         f"{sgn * (m - line):+.4f}", f"{sgn * (m - line) / se(v):+.0f}", "yes" if ok[-1] else "**no**"])
        rows.append([E1_HEAD[E1_ARMS.index(arm)], "owner's line / validity / sufficient / 0.998", "", "", "", "", "", "", " / ".join(
            "yes" if x else "**no**" for x in (all(ok[:3]), ok[3], all(ok), st.mean(head(runs, arm, s)["success_accuracy"] for s in S2) >= 0.998))])
    add("Distance is positive on the passing side. The SE comes from two seeds (one degree of freedom) and only says how close the two seeds are.", "",
        table(["arm", "metric", "line", "7400", "7401", "mean ± SE", "distance", "in SE", "met"], rows))

    add("## E1: other headline measures (7400 / 7401)")
    keys = ("inv_exact", "intr_exact", "front_accuracy", "front_accuracy_changed", "failure_recall", "success_precision", "balanced_accuracy", "reward_on_events")
    two = lambda f, d=4, sc=1.0: " / ".join(fmt(f(s), d, sc) for s in S2)
    rows = [[k] + [two(lambda s: head(runs, a, s)[k]) for a in E1_ARMS] for k in keys]
    for k in ("accuracy", "success_recall"):
        rows.append([k + ", types that vary"] + [two(lambda s: head(runs, a, s)["pooled_types_that_vary"][k]) for a in E1_ARMS])
    add(table(["measure"] + E1_HEAD, rows))
    add("Baselines, success accuracy: always fails " + two(lambda s: head(runs, "W0", s)["pooled"]["always_fails"]) + ", pooled majority "
        + two(lambda s: head(runs, "W0", s)["pooled"]["majority"]) + ", majority of each type " + two(lambda s: head(runs, "W0", s)["pooled"]["majority_per_type"]) + ".")

    add("## E1: per event type (last 30 %, 7400 / 7401)")
    types = list(head(runs, "W0", 7400)["per_type"])
    pt = lambda a, s, t: head(runs, a, s)["per_type"][t]
    for k in ("success_recall", "failure_recall", "accuracy"):
        add(f"{k}, %:", "", table(["type", "attempts", "successes"] + E1_HEAD, [[t, " / ".join(str(pt("W0", s, t)["n"]) for s in S2), " / ".join(str(pt("W0", s, t)["successes"]) for s in S2)]
            + [two(lambda s: pt(a, s, t)[k], 1, 100.0) for a in E1_ARMS] for t in types]))

    add("## E1: learning curves (10 rollouts after each point, 7400 / 7401)")
    for k, _, _ in E1_LINES:
        add(f"{k}:", "", table(["transitions"] + E1_HEAD, [[f"{c['transitions']:,}"] + [two(lambda s: head(runs, a, s, "curve")[i]["score"][k]) for a in E1_ARMS]
            for i, c in enumerate(head(runs, "W0", 7400, "curve"))]))
    add("W2 on rollouts 50-73 (200,704-299,008): " + "; ".join(f"{k} " + two(lambda s: head(runs, "W2", s, "imagination_start_200k_300k")[k]) for k, _, _ in E1_LINES) + ".")

    add("## E1: cost and provenance")
    rows = []
    for a in E1_ARMS:
        for s in S2:
            d = runs["E1", a, s]
            p = d["predictor"]
            sec = p.get("fit_seconds_total") or p.get("train_seconds") or p.get("wall_seconds")
            rows.append([E1_HEAD[E1_ARMS.index(a)], s, f"{p['params']:,}", f"{d['params_total']:,}", f"{sec:.0f}", p["lane"], p.get("device", "cpu"), d["git_commit"][:8], d["provenance"]["code_sha256"][:8], d["log_sha256"][:8]])
    add(table(["arm", "seed", "predictor parameters (trees: tree_values)", "params_total", "training s", "lane", "device", "commit", "code", "log"], rows))
    add("Training seconds of different hardware are not comparable. W2 timing gate: " + two(lambda s: runs["E1", "W2", s]["predictor"]["timing"]["seconds_per_step"], 3) + " s per step (limit 0.4).")

    add("## C0 here and earlier (same recipe, other seeds)")
    rows = [["TASK-046 E2, Kaggle T4", "7400-7403", " / ".join(f"{x:.2f}" for x in vals(runs, "C0", "reward_pct")), pm(vals(runs, "C0", "reward_pct")), pm(vals(runs, "C0", "score_pct"))]]
    lr = [row(runs["E1", "translog", s]) for s in S2]
    rows.append(["TASK-046 E1 log runs, Kaggle T4", "7400-7401", " / ".join(f"{x['reward_pct']:.2f}" for x in lr)] + [pm([x[m] for x in lr]) for m in METRICS])
    for name, pat in (("TASK-041, PC GPU", "2026-11-25_dyna_g12/results/S1"), ("TASK-043, PC CPU", "2026-12-22_reuse_equal_steps/results"), ("TASK-044, PC GPU", "2026-12-22_reward_memory/results")):
        q = [row(load_result(f)) for f in sorted(glob.glob(os.path.join(OTHER, pat, "C0__s*.json")))]
        rows.append([name, f"{q[0]['seed']}-{q[-1]['seed']}", " / ".join(f"{x['reward_pct']:.2f}" for x in q)] + [pm([x[m] for x in q]) for m in METRICS])
    add(table(["runs", "seeds", "reward_pct per seed", "mean ± SE", "score_pct mean ± SE"], rows))
    f = [row(load_result(p)) for p in sorted(glob.glob(os.path.join(OTHER, "2026-11-25_dyna_g12/results/F/F_sim_sim__s*.json")))]
    a, b = vals(runs, "r1", "reward_pct"), [x["reward_pct"] for x in f]
    s = math.hypot(se(a), se(b))
    add(f"r1 (Kaggle, 4 seeds) {pm(a)} against `F_sim_sim` of TASK-041 (PC, 2 seeds) {pm(b)}: {st.mean(a) - st.mean(b):+.3f}, unpaired SE {s:.3f}, {(st.mean(a) - st.mean(b)) / s:+.1f} SE.")
    return "\n".join(out).rstrip() + "\n"


# ---- comparison with the reports ---------------------------------------------------------------------------------------
NUM = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?")


class Report:
    def __init__(self, name):
        self.name, self.n, self.bad, self.sec = name, 0, [], {}
        with open(os.path.join(EXP, name), encoding="utf-8") as h:
            self.text = h.read()
        cur = ""
        for line in self.text.splitlines():
            if line.startswith("#"):
                cur = line.lstrip("# ")
            self.sec.setdefault(cur, []).append(line)

    def rows(self, section, label):
        """Cells (without the first) of every table row of the sections whose heading starts with `section`."""
        clean = lambda c: c.strip().strip("*`").strip()
        return [[x.replace("**", "") for x in ln.strip().strip("|").split("|")[1:]] for k, v in self.sec.items() if k.startswith(section) for ln in v
                if ln.startswith("|") and clean(ln.strip().strip("|").split("|")[0]) == label]

    def compare(self, what, cells, values):
        """Each printed number must equal the recomputed one within half a unit of its last decimal."""
        got = [t.replace(",", "") for t in NUM.findall(cells.replace("−", "-"))]
        want = [v for v in values if v == v]
        if len(got) != len(want):
            self.bad.append(f"{what}: {len(got)} numbers printed, {len(want)} expected ({cells.strip()[:90]})")
        for t, v in zip(got, want):
            self.n += 1
            dec = len(t.split(".")[1]) if "." in t else 0
            if abs(float(t) - v) > 0.5 * 10 ** -dec + 1e-9 * max(1, abs(v)):
                self.bad.append(f"{what}: printed {t}, recomputed {v:.5f}")

    def row(self, section, label, values, nth=0, cols=None):
        r = self.rows(section, label)
        if len(r) <= nth:
            self.bad.append(f"{section} / {label}: row not found")
            return
        c = r[nth] if cols is None else [r[nth][i] for i in cols]
        self.compare(f"{section} / {label}", " | ".join(c), values)


def flat(*x):
    return [v for y in x for v in (flat(*y) if isinstance(y, (list, tuple)) else [y])]


def ms(v):
    return [st.mean(v), se(v)]


def check(runs, jobs):
    reps = {n: Report(n) for n in ("E1_LOG.md", "EVENTS.md", "E1_V3.md", "E1_W2.md", "E1_TREES.md", "E2.md", "E3.md", "E5.md")}
    names2 = {"C0": "C0 (none)", "r1": "r1 (1:1)", "r2": "r2 (2:1)", "r4": "r4 (4:1)"}
    # E2, E3
    for m in METRICS:
        for rep, arms, prs in (("E2.md", E2_ARMS, [("r1", "C0"), ("r2", "C0"), ("r4", "C0"), ("r2", "r1"), ("r4", "r2")]),
                               ("E3.md", ("C0", "r2", "r4") + E3_ARMS, [(a, b) for a in E3_ARMS for b in ("C0", "r2", "r4") if b != "r4" or "r4" in a])):
            for a in arms:
                v = vals(runs, a, m)
                reps[rep].row(f"`{m}` per seed", names2[a] if rep == "E2.md" else a, v + ms(v))
            for a, b in prs:
                v = diff(runs, a, b, m)
                reps[rep].row(f"`{m}` per seed", f"{a} − {b}", v + ms(v))
    r = {a: rates(runs, a) for a in E2_ARMS + E3_ARMS}
    for i, n in enumerate(NAMES):
        reps["E2.md"].row("Achievement", n, [r[a][i] for a in E2_ARMS] + [r[a][i] - r["C0"][i] for a in E2_ARMS[1:]])
        reps["E3.md"].row("Achievement", n, [r[a][i] for a in ("C0", "r2", "r4") + E3_ARMS] + flat([[r[a][i] - r["C0"][i], r[a][i] - r["r2"][i]] for a in E3_ARMS]))
    for rep, arms in (("E2.md", E2_ARMS), ("E3.md", E3_ARMS)):
        for a in arms:
            q = [row(runs[exp_of(a), a, s]) for s in S4]
            reps[rep].row("Cost" if rep == "E2.md" else "Wall times", names2.get(a, a), flat([[x["wall_seconds"], x["train_seconds"]] for x in q], st.mean(x["wall_seconds"] for x in q),
                          [runs["E2", a, 7400]["env_steps_auxiliary"]] if rep == "E2.md" else []))
    for a, label in zip(E3_ARMS, ("E3-adj 2:1 (`adj_r2`", "E3-view 2:1 (`view_r2`", "E3-adj 4:1 (`adj_r4`", "E3-view 4:1 (`view_r4`")):
        v, c = vals(runs, a, "reward_pct"), vals(runs, a, "score_pct")
        reps["E3.md"].row("E3: oracle", label + ")", [st.mean(v), st.mean(v) - GO_REWARD, (st.mean(v) - GO_REWARD) / se(v), st.mean(c)])
        g = [row(runs["E3", a, s])["dyna_diag"] for s in S4]
        mean = lambda k: st.mean(x[k] for x in g)
        ga, gb, gab, gk = (100 * mean(k + "_mean") for k in ("gate_a", "gate_b", "gate_both", "gate_kept"))
        reps["E3.md"].row("Discarded share", a, [ga, gb, gab, 100 - gk, gk, mean("gate_effective_ratio"), float(a[-1]), 1])
        for lab, k in (("(a)", "gate_a"), ("(b)", "gate_b"), ("both", "gate_both"), ("kept", "gate_kept")):
            reps["E3.md"].row("Discarded share", f"{a} {lab}", [100 * st.mean(x[k][i] for x in g) for i in range(10)])
    # E5
    for a, lab in (("simvec", "`obssimvec`"), ("simmap", "`obssimmap`"), ("C0", "E2 C0 (no imagination)"), ("r1", "E2 r1 (simulator for all, 1:1)")):
        reps["E5.md"].row("Per seed", lab.strip("`"), flat([[*vals(runs, a, m, S2), st.mean(vals(runs, a, m, S2))] for m in METRICS]))
    for a, b, lab in (("simvec", "simmap", "`obssimvec` − `obssimmap"), ("simvec", "r1", "`obssimvec` − r1"), ("simmap", "r1", "`obssimmap` − r1"), ("simvec", "C0", "`obssimvec` − C0"), ("simmap", "C0", "`obssimmap` − C0")):
        v = diff(runs, a, b, "reward_pct", S2)
        reps["E5.md"].row("Per seed", lab.strip("`"), v + [st.mean(v)])
    # E1
    for s in S2:
        a, b = row(runs["E1", "translog", s]), row(runs["E2", "C0", s])
        reps["E1_LOG.md"].row("Runs", str(s), [a["reward_pct"], a["score_pct"], b["reward_pct"], b["score_pct"], a["reward_pct"] - b["reward_pct"], a["score_pct"] - b["score_pct"]], cols=range(4))
    H = lambda a, k, sc=1.0: [sc * head(runs, a, s)[k] for s in S2]
    HM = lambda a, k, sc=1.0: H(a, k, sc) + [st.mean(H(a, k, sc))]
    labels = {"success_accuracy": "pooled success accuracy (deciding)", "reward_mse_ratio": "reward MSE ratio", "inv_intr_exact": "inventory + intrinsics exact", "success_recall": "success recall (validity)"}
    for k, _, _ in E1_LINES:
        reps["E1_V3.md"].row("Result", labels[k], HM("W0", k) + HM("W1", k), cols=range(1, 5))
        reps["E1_W2.md"].row("Result", labels[k], HM("W2", k), cols=(1, 2))
    other = {"inventory exact": "inv_exact", "intrinsics exact": "intr_exact", "front cell accuracy": "front_accuracy", "front cell accuracy, changed": "front_accuracy_changed",
             "predicted reward on reward steps (true about 1)": "reward_on_events"}
    for lab, k in other.items():
        reps["E1_V3.md"].row("Other measures", lab, H("W0", k) + H("W1", k), cols=(0, 1))
        reps["E1_W2.md"].row("Other measures", lab, HM("W2", k), cols=(0, 1))
    for a in ("W0", "W1"):
        reps["E1_V3.md"].row("Against the baselines", a, flat([H(a, k, 100) for k in ("success_accuracy", "success_recall", "failure_recall")]))
    tree = {"success accuracy, pooled (>= 0.95)": "success_accuracy", "reward MSE ratio (<= 0.30)": "reward_mse_ratio", "inventory + intrinsics exact (>= 0.80)": "inv_intr_exact",
            "success recall (validity, >= 0.95)": "success_recall", "failure recall": "failure_recall", "success precision": "success_precision", "balanced accuracy": "balanced_accuracy",
            "inventory exact": "inv_exact", "intrinsics exact": "intr_exact", "front cell accuracy": "front_accuracy", "front cell, changed cells": "front_accuracy_changed",
            "mean predicted reward on reward events": "reward_on_events"}
    for lab, k in tree.items():
        reps["E1_TREES.md"].row("Headline by seed", lab, HM("X0", k) + HM("X1", k))
    for lab, k in (("accuracy, types that vary", "accuracy"), ("success recall, types that vary", "success_recall")):
        v = [[head(runs, a, s)["pooled_types_that_vary"][k] for s in S2] for a in ("X0", "X1")]
        reps["E1_TREES.md"].row("Headline by seed", lab, flat([x + [st.mean(x)] for x in v]))
    P = lambda a, t, k, sc=100.0: [sc * (head(runs, a, s)[t] if t.startswith("pooled") else head(runs, a, s)["per_type"][t])[k] for s in S2]
    types = list(head(runs, "W0", 7400)["per_type"])
    ev = reps["EVENTS.md"]
    for t in types + ["pooled", "pooled_types_that_vary"]:
        n, y = P("W0", t, "n", 1), P("W0", t, "successes", 1)
        k3 = ("accuracy", "success_recall", "failure_recall")
        if not t.startswith("pooled"):
            reps["E1_V3.md"].row("Per event type", t, flat(n, P("W0", t, "success_rate"), P("W0", t, "majority"), [P(a, t, k) for a in ("W0", "W1") for k in k3]))
            for c, s in ((1, 7400), (3, 7401)):
                q = head(runs, "W0", s)["per_type"][t]
                ev.row("Excluded attempts", t, [q["excluded_episode_end"], q["excluded_asleep"], q["excluded_cap"]], cols=(c,))
        reps["E1_W2.md"].row("Per event type", "pooled, types that vary" if t.endswith("vary") else t, flat(n, y, P("W2", t, "majority"), [P("W2", t, k) for k in k3]))
        for a in ("X0", "X1"):
            mean = lambda v: v + [st.mean(v)]
            reps["E1_TREES.md"].row(f"Per event type, {a}", t, flat(n, y, [mean(P(a, t, k)) for k in k3]))
        for c, i in ((1, 0), (3, 1)):
            ev.row("Events: attempts", t, [n[i], P("W0", t, "success_rate")[i]], cols=(c,))
    for lab, k in (("always_fails",) * 2, ("majority",) * 2, ("majority_per_type",) * 2):
        ev.row("Baselines, pooled", lab, P("W0", "pooled", k), cols=(1, 3))
    C = lambda a, i, k: [head(runs, a, s, "curve")[i]["score"][k] for s in S2]
    order = ("success_accuracy", "success_recall", "reward_mse_ratio", "inv_intr_exact")
    for i, c in enumerate(head(runs, "W0", 7400, "curve")):
        lab = f"{c['transitions']:,}"
        reps["E1_V3.md"].row("Learning curve", lab, [st.mean(C(a, i, k)) for a in ("W0", "W1") for k in ("success_accuracy", "reward_mse_ratio", "inv_intr_exact", "success_recall")])
        reps["E1_W2.md"].row("Learning curve", lab, flat([C("W2", i, k) for k in order]))
        for j, k in enumerate(order):
            reps["E1_TREES.md"].row("Learning curve", lab, flat([C(a, i, k) + [st.mean(C(a, i, k))] for a in ("X0", "X1")]), nth=j)
    for lab, k in (("pooled success accuracy", "success_accuracy"), ("success recall", "success_recall"), ("reward MSE ratio", "reward_mse_ratio"), ("inventory + intrinsics exact", "inv_intr_exact")):
        v = [head(runs, "W2", s, "imagination_start_200k_300k")[k] for s in S2]
        reps["E1_W2.md"].row("Learning curve", lab, v + [st.mean(v)])
    pr = {(a, s): runs["E1", a, s]["predictor"] for a in E1_ARMS for s in S2}
    for s in S2:
        t = pr["W2", s]["timing"]
        reps["E1_W2.md"].row("Timing gate", str(s), [t["seconds_per_step"], t["steps"], t["limit"]])
    W = lambda k, sc=1.0: [sc * pr[a, s][k] for a in ("W0", "W1") for s in S2]
    reps["E1_V3.md"].row("Cost and settings", "training wall time, s (7400 / 7401)", W("wall_seconds"))
    reps["E1_V3.md"].row("Cost and settings", "of which first update with compilation, s", W("first_update_seconds"))
    reps["E1_V3.md"].row("Cost and settings", "peak GPU memory, GB", W("peak_device_bytes", 1e-9))
    X = [(a, s) for a in ("X0", "X1") for s in S2]
    for i, q in enumerate(pr["X0", 7400]["refits"]):
        reps["E1_TREES.md"].row("Time", f"{q['scored_rollouts'][0]} ({q['fit_rows']:,})", [pr[x]["refits"][i]["fit_seconds"] for x in X])
    reps["E1_TREES.md"].row("Time", "total fit", [pr[x]["fit_seconds_total"] for x in X])
    reps["E1_TREES.md"].row("Time", "total predict", [pr[x]["predict_seconds_total"] for x in X])
    for k in ("trees", "splits", "leaves", "nodes", "tree_values"):
        reps["E1_TREES.md"].row("Size", k, [pr[x]["size_last_refit"][k] for x in X])
    reps["E1_TREES.md"].row("Size", "params_total (policy + tree_values)", [runs["E1", *x]["params_total"] for x in X])
    # EVENTS.md repeats the tables of results/E1/events/tables.md
    with open(os.path.join(EXP, "results", "E1", "events", "tables.md"), encoding="utf-8") as h:
        src = set(h.read().split("### Action x class")[0].splitlines())
    for ln in ev.text.split("\n# Tables")[1].splitlines():
        if ln.startswith("|") and "---" not in ln:
            ev.n += 1
            if ln not in src:
                ev.bad.append(f"row differs from events/tables.md: {ln[:100]}")
    n_bad = 0
    for r in reps.values():
        print(f"{r.name}: {r.n} numbers compared, {len(r.bad)} mismatches")
        for b in r.bad:
            print("  MISMATCH", b)
        n_bad += len(r.bad)
    return n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the reports with the result files instead of printing TABLES.md")
    a = ap.parse_args()
    runs, jobs = load()
    if a.check:
        bad = problems(runs, jobs)
        print(f"{len(runs)} result files, {len(bad)} rule violations", *bad, sep="\n  ")
        sys.exit(1 if check(runs, jobs) + len(bad) else 0)
    sys.stdout.write(tables(runs, jobs))


if __name__ == "__main__":
    main()
