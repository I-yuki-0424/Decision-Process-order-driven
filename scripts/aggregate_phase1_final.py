"""TASK-048 block Z: write RESULTS.md and TABLES_Z.md of docs/experiments/2026-12-26_phase1_final from the 50 result files.
Standard library only; nothing is trained and no result file is changed.

  python3 scripts/aggregate_phase1_final.py           # write both files
  python3 scripts/aggregate_phase1_final.py --check   # compare every line with the result files, check the files and the statements; exit 1 on a mismatch

Rules: README.md of that directory. SE = sample standard deviation / sqrt(n); gates compare unrounded values. Reference values are read from
docs/core/MASTER_GUIDANCE.xml, earlier blocks from their plain copies under docs/experiments/.
"""
import glob
import hashlib
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_predab import NAMES, NUM  # noqa: E402
from result_schema import load_result, validate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs", "experiments")
EXP = os.path.join(DOCS, "2026-12-26_phase1_final")
SEEDS = range(192, 202)
SEED_OFFSET = 382
STEPS = 244 * 64 * 64
RW, SC = "reward_pct", "score_pct"
COMMIT = "f9158af4124f0a2bf83da9b14b5341353226b537"
EVALUATOR = "733a08606a8ef8ecf46e9396a2222e13a5d423da"
# arm string, params_total and gate as registered in README.md section 1
REGISTERED = {
    "Z0": ("gru256", 875538, None),
    "Z1": ("gru256+ln+skip", 1012884, "G1.0"),
    "Z2": ("gru256+ln+skip+tp1", 1254358, "G1.1"),
    "Z3": ("gru256+ln+skip+tp1+lp1k3", 1521622, "G1.2"),
    "Z4": ("tfgru64x2w128+mem+pa+hs+tp1h", 484117, None),
}
ARMS = tuple(REGISTERED)
PAIRS = (("Z1", "Z0"), ("Z2", "Z1"), ("Z3", "Z2"), ("Z4", "Z2"))
PARAM_LIMIT = 4_000_000   # G1.1
G10 = (42.7, 9.6)         # G1.0, both metrics
# Earlier blocks: id, task, directory, seed range of the block, dates, G1.1 status of GRU-TP in that block.
# Dates and status: README.md (amendments) and RESULTS.md of the experiment; the result files carry no time stamp.
T24, T25, T27 = "2026-10-05_truck_scale_study/results/final", "2026-10-08_phase1_push/results/final", "2026-10-22_sample_efficiency/results/final"
BLOCKS = (
    ("T024-1", "024", T24, (62, 71), "2026-10-07", ""),
    ("T024-2", "024", T24, (72, 81), "2026-10-07 to 10-08", ""),
    ("A", "025", T25 + "A", (82, 91), "2026-10-09 to 10-10", "**1st gate block**, registered before any of its results for this arm"),
    ("B", "025", T25 + "B", (92, 101), "2026-10-09", "not gate evidence: GRU-TP became a candidate after it"),
    ("C", "025", T25 + "C", (102, 111), "2026-10-09 to 10-10", "replication"),
    ("D", "025", T25 + "D", (112, 121), "2026-10-10", ""),
    ("E", "025", T25 + "E", (122, 131), "2026-10-09 to 10-10", ""),
    ("F", "025", T25 + "F", (132, 141), "2026-10-10", "replication; registered as unable to repair block A"),
    ("G", "025", T25 + "G", (142, 151), "2026-10-10", "replication"),
    ("H", "025", T25 + "H", (152, 161), "2026-10-10", "replication"),
    ("I", "025", T25 + "I", (162, 171), "2026-10-10", "**2nd gate block**, registered after A failed"),
    ("J", "027", T27 + "J", (172, 181), "2026-10-22", "same-seed control of another arm, no gate"),
)
OLD_NAMES = {"Z1": "G4", "Z2": "G4TP1", "Z3": "G_lp1", "Z4": "TP1h"}   # file names of the same arms in the earlier blocks
OTHER = (("E1", "Truck without the auxiliary loss"), ("TP1", "Truck, loss through the action tokens"), ("S2", "Truck, width 256"),
         ("S3", "Truck, model size 128, width 256"), ("X1", "Truck without candidate tokens"), ("X5", "Truck, plain Transformer + GRU"))


def se(v):
    return st.stdev(v) / math.sqrt(len(v))


def low(v):
    return st.mean(v) - 2 * se(v)


def load():
    runs = {}
    for f in sorted(glob.glob(os.path.join(EXP, "results", "Z", "Z?__s*.json"))):
        arm, seed = os.path.basename(f)[:-5].split("__s")
        runs[arm, int(seed)] = load_result(f)
    old = {}
    for name, _, folder, (a, b), _, _ in BLOCKS:
        for f in glob.glob(os.path.join(DOCS, folder, "*__s*.json")):
            arm, seed = os.path.basename(f)[:-5].split("__s")
            if a <= int(seed) <= b and "rs0" not in arm:   # rs0 arms: P5-contested, not reported here
                old.setdefault((name, arm), {})[int(seed)] = load_result(f)
    return runs, old


def references():
    with open(os.path.join(REPO, "docs", "core", "MASTER_GUIDANCE.xml"), encoding="utf-8") as h:
        text = h.read()
    out = {}
    for name in ("MFRL_4M_reimpl", "MFRL_best"):
        tag = re.search(rf'<ref id="{name}"[^>]*>', text)[0]
        out[name] = {k: re.search(rf'\b{k}="([^"]*)"', tag)[1] for k in (RW, "reward_se", SC, "score_se", "params")}
    return out


RUNS, OLD = load()
REFS = references()


def row(arm, seed):
    return RUNS[arm, seed]["per_seed"][0]


def vals(arm, key):
    return [row(arm, s)[key] for s in SEEDS]


def old_vals(block, arm, key):
    d = OLD[block, arm]
    return [d[s]["per_seed"][0][key] for s in sorted(d)]


def diff(a, b, key):
    return [x - y for x, y in zip(vals(a, key), vals(b, key))]


def jdiff(key):
    """Z3 arm - Z2 arm in block J, by seed."""
    return [x - y for x, y in zip(old_vals("J", "G_lp1", key), old_vals("J", "G4TP1", key))]


def line(ref):
    return float(REFS[ref][RW]), float(REFS[ref][SC])


def surpass(r, s, ref):
    """(reward met, score met) of the relation mean - 2 SE > reference."""
    a, b = line(ref)
    return low(r) > a, low(s) > b


def gates():
    """gate -> (reward met, score met, parameters met); unrounded."""
    r = {a: (vals(a, RW), vals(a, SC)) for a in ARMS}
    small = lambda a: RUNS[a, SEEDS[0]]["params_total"] <= PARAM_LIMIT
    return {
        "G1.0": (st.mean(r["Z1"][0]) >= G10[0], st.mean(r["Z1"][1]) >= G10[1], True),
        "G1.1": (*surpass(*r["Z2"], "MFRL_4M_reimpl"), small("Z2")),
        "G1.2": (*surpass(*r["Z3"], "MFRL_best"), True),
        "Z4": (*surpass(*r["Z4"], "MFRL_4M_reimpl"), small("Z4")),
    }


def f2(x):
    return f"{x:.2f}"


def pm(v, f="{:.2f}"):
    return f"{f.format(st.mean(v))} ± {f.format(se(v))}"


def sg(v):
    return f"{st.mean(v):+.2f} ± {se(v):.2f}"


def rng(v, f="{:.0f}"):
    return f"{f.format(st.mean(v))} ({f.format(min(v))} to {f.format(max(v))})"


def yes(x):
    return "yes" if x else "**no**"


def word(x):
    return "PASS" if all(x) else "FAIL"


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def lane(files):
    p = [x["provenance"] for x in files.values()]
    dev = {q["device"] for q in p}
    ver = {q["packages"]["craftax"] for q in p}
    assert len(dev) == len(ver) == 1
    return {"Tesla T4": "Kaggle T4", "NVIDIA GeForce RTX 3060 Ti": "local RTX 3060 Ti"}[dev.pop()], ver.pop()


def attempts(arm):
    """Earlier blocks of an arm, then block Z: (block tuple, reward values, score values, lane, craftax)."""
    out = [(b, old_vals(b[0], OLD_NAMES[arm], RW), old_vals(b[0], OLD_NAMES[arm], SC), *lane(OLD[b[0], OLD_NAMES[arm]])) for b in BLOCKS if (b[0], OLD_NAMES[arm]) in OLD]
    z = ("**Z**", "048", "", (192, 201), "2026-12-26 to 12-27", "**3rd gate block**, registered before its runs, after the pass of I")
    return out + [(z, vals(arm, RW), vals(arm, SC), *lane({s: RUNS[arm, s] for s in SEEDS}))]


def results_md():
    out = []
    add = lambda *x: out.extend([*x, ""])
    g = gates()
    m = lambda a, k: st.mean(vals(a, k))
    small, best = REFS["MFRL_4M_reimpl"], REFS["MFRL_best"]
    add("# Block Z: final Phase-1 gate block (TASK-20261226-048, b9)")
    add("Rules, fixed before the runs: [README.md](README.md). More tables: [TABLES_Z.md](TABLES_Z.md). Both files are written by `scripts/aggregate_phase1_final.py` from the 50 files in [results/Z](results/Z); "
        "do not edit them by hand. `python3 scripts/aggregate_phase1_final.py --check` compares every line with the files.")

    add("## Gate verdicts")
    rows = []
    for gate, arm, rule in (("G1.0", "Z1", f"mean >= {G10[0]} / {G10[1]}"),
                            ("G1.1", "Z2", f"mean - 2 SE > {small[RW]} / {small[SC]} (`MFRL_4M_reimpl`), `params_total` <= 4.0M"),
                            ("G1.2", "Z3", f"mean - 2 SE > {best[RW]} / {best[SC]} (`MFRL_best`)")):
        r, s = vals(arm, RW), vals(arm, SC)
        rows.append([f"**{gate} {word(g[gate])}**", f"{arm} `{REGISTERED[arm][0]}`", rule, pm(r), pm(s), f"{f2(low(r))} / {f2(low(s))}", f"{yes(g[gate][0])} / {yes(g[gate][1])}",
                     f"{RUNS[arm, 192]['params_total']:,}"])
    add(table(["verdict", "arm", "rule (`reward_pct` / `score_pct`)", "`reward_pct`", "`score_pct`", "mean - 2 SE", "reward / score met", "`params_total`"], rows))
    r3, s3 = vals("Z3", RW), vals("Z3", SC)
    add("\n".join([
        f"* **G1.2 fails on reward, as the README expected before the runs.** The bound is {f2(line('MFRL_best')[0] - low(r3))} points under the line, the mean {f2(line('MFRL_best')[0] - m('Z3', RW))}. The score part is met ({f2(low(s3))} > {best[SC]}). A gate needs both.",
        f"* **G1.1: this is the third pre-registered gate block of the same arm** (A failed, I passed, Z passes). Whether G1.1 is closed is the owner's ruling; see [Earlier attempts](#earlier-attempts).",
        f"* **Observation caveat for every comparison here:** the references (Dedieu et al. 2025, Table 1) use the image observation, our runs the 1345-d symbolic one. The rule also treats the reference as exact; its own SE is {small['reward_se']} / {small['score_se']} "
        f"(`MFRL_4M_reimpl`) and {best['reward_se']} / {best['score_se']} (`MFRL_best`).",
        "* No gate definition and no `current_phase` changes with this report. The roadmap closes a phase only when every gate passes; G1.2 does not."]))

    add("## All arms")
    add("10 seeds per arm, mean ± SE. SE = sample SD / sqrt(10).")
    rows = [[a, f"`{REGISTERED[a][0]}`", pm(vals(a, RW)), f2(st.stdev(vals(a, RW))), pm(vals(a, SC)), f2(low(vals(a, RW))), f2(low(vals(a, SC))), pm(vals(a, 'eval_mean_length'), '{:.1f}')] for a in ARMS]
    add(table(["id", "arm", "`reward_pct`", "SD", "`score_pct`", "reward - 2 SE", "score - 2 SE", "episode length"], rows))
    r4, s4 = vals("Z4", RW), vals("Z4", SC)
    add(f"**Information only, no gate:** read against the G1.1 rule, Z4 would be a **{word(g['Z4'])}** ({f2(low(r4))} / {f2(low(s4))} against {small[RW]} / {small[SC]}; reward {'met' if g['Z4'][0] else 'not met'}, score {'met' if g['Z4'][1] else 'not met'}). "
        f"Its mean is {'above' if m('Z4', RW) > line('MFRL_4M_reimpl')[0] else 'also under'} the reward line, and its seeds spread most: {f2(min(r4))} to {f2(max(r4))}.")

    add("## Every seed", "`reward_pct` / `score_pct`. The evaluation seed is the train seed + 382.")
    add(table(["seed", *ARMS], [[s, *(f"{f2(row(a, s)[RW])} / {f2(row(a, s)[SC])}" for a in ARMS)] for s in SEEDS]))

    add("## Paired differences", "By seed, mean ± SE of the 10 differences. **Descriptive: no line was registered.** The single differences are in [TABLES_Z.md](TABLES_Z.md).")
    notes = {"Z1": "network **and** recipe differ, so it shows the effect of neither", "Z2": "adds the transition-prediction auxiliary", "Z3": "adds the latent-prediction auxiliary",
             "Z4": "another network, 3 epochs instead of 4"}
    add(table(["difference", "`reward_pct`", "seeds above 0", "`score_pct`", "seeds above 0", "what differs"],
              [[f"{a} - {b}", sg(diff(a, b, RW)), sum(x > 0 for x in diff(a, b, RW)), sg(diff(a, b, SC)), sum(x > 0 for x in diff(a, b, SC)), notes[a]] for a, b in PAIRS]))

    add("## Earlier attempts")
    add("Shown beside block Z, **never pooled with it**: the earlier blocks ran with craftax 1.6.1 and other package versions, partly on another GPU. Each block has 10 seeds. Recomputed from the plain copies of the result files; "
        "every seed is in [TABLES_Z.md](TABLES_Z.md). Dates come from the task reports and the date of the recorded commit; the files carry none.")
    add("### G1.1: GRU-TP (`gru256+ln+skip+tp1`, the arm of Z2)")
    rows = []
    for b, r, s, dev, ver in attempts("Z2"):
        rows.append([b[0], b[1], b[4], f"{b[3][0]}-{b[3][1]}", dev, ver, pm(r), pm(s), f"{f2(low(r))} / {f2(low(s))}", yes(all(surpass(r, s, 'MFRL_4M_reimpl'))), b[5]])
    add(table(["block", "task", "date", "seeds", "lane", "craftax", "`reward_pct`", "`score_pct`", "mean - 2 SE", "G1.1 relation met", "status when it ran"], rows))
    ra = old_vals("A", "G4TP1", RW)
    old_met = [all(surpass(r, s, "MFRL_4M_reimpl")) for _, r, s, _, _ in attempts("Z2")[:-1]]
    add("Facts for the owner's ruling:", "\n".join([
        f"* **Block A, the first gate block, failed:** reward bound {f2(low(ra))} against {small[RW]}, short by {line('MFRL_4M_reimpl')[0] - low(ra):.3f}. Its score part was met.",
        "* **Block I, the second gate block, passed.** It was registered after the failure of A and after the first version of the TASK-025 report, before its own runs; the configuration was unchanged.",
        f"* **Block Z, the third gate block, {'passes' if all(g['G1.1']) else 'fails'}** on new seeds and another craftax version. By its registration, a pass here does not make it a first attempt.",
        f"* Over the earlier blocks the relation holds in {sum(old_met)} of {len(old_met)}. No block of this arm is left out.",
        "* The configuration was chosen on tuning seeds; no block was used to change it."]))
    add("Other arms that were read against the G1.1 relation in TASK-024 and TASK-025 (Truck variants, 10 seeds per block):")
    rows = []
    for arm, what in (*OTHER, ("TP1h", "Truck, loss through a separate head; the arm of Z4")):
        bs = [b[0] for b in BLOCKS if (b[0], arm) in OLD]
        met = [b for b in bs if all(surpass(old_vals(b, arm, RW), old_vals(b, arm, SC), "MFRL_4M_reimpl"))]
        rows.append([arm, what, ", ".join(bs), f"{len(met)} of {len(bs)}" + (f" ({', '.join(met)})" if met else "")])
    add(table(["arm", "what", "blocks", "relation met"], rows))
    add("TASK-024 first called block T024-1 of E1 a G1.1 pass, on its mean. Under the roadmap's relation it is a fail; TASK-025 corrected this. TP1 (block A) and TP1h (block I) also had a registered gate block, and both failed it.")

    add("### G1.0, G1.2 and Z4: the same arms in earlier blocks")
    rows = []
    for arm, gate in (("Z1", "G1.0"), ("Z3", "G1.2"), ("Z4", "none (G1.1 relation)")):
        for b, r, s, dev, ver in attempts(arm):
            ok = (st.mean(r) >= G10[0], st.mean(s) >= G10[1]) if arm == "Z1" else surpass(r, s, "MFRL_best" if arm == "Z3" else "MFRL_4M_reimpl")
            rows.append([arm, gate, b[0], b[4], f"{b[3][0]}-{b[3][1]}", dev, ver, pm(r), pm(s), f"{f2(low(r))} / {f2(low(s))}", yes(all(ok))])
    add(table(["arm", "gate", "block", "date", "seeds", "lane", "craftax", "`reward_pct`", "`score_pct`", "mean - 2 SE", "rule met"], rows))
    add("\n".join([
        "* Baselines with older recipes failed G1.0 before TASK-024 ([its RESULTS.md](../2026-10-05_truck_scale_study/RESULTS.md)). The Z0 block of TASK-020 is not shown: [EVIDENCE_STORE.md](EVIDENCE_STORE.md) marks its files as not quotable.",
        "* The mean of Z1 is above all its earlier blocks and the mean of Z4 below all of its own. Versions, lane and seeds differ, so neither is a finding.",
        "* Arms with a changed reward coefficient (P5-contested) are not gate evidence and are left out."]))

    add("## Efficiency (post hoc, not a registered gate)")
    rows = []
    for a in ARMS[1:]:
        t, w = vals(a, "train_seconds"), vals(a, "wall_seconds")
        x = RUNS[a, 192]
        rows.append([a, f"{x['params_total']:,}", f"{x['params_deployed']:,}", rng(t), rng(w), rng([v / 3600 for v in w], "{:.3f}"), rng([STEPS / v for v in t]), pm(vals(a, RW))])
    add(table(["arm", "`params_total`", "`params_deployed`", "`train_seconds`", "`wall_seconds`", "GPU-hours per run", "env steps per second", "`reward_pct`"], rows))
    add("Mean (minimum to maximum) over 10 runs, one Tesla T4 per run.")
    add(table(["reference", "parameters", "`reward_pct`", "`score_pct`", "source"],
              [[f"`{k}`", REFS[k]["params"], f"{REFS[k][RW]} ± {REFS[k]['reward_se']}", f"{REFS[k][SC]} ± {REFS[k]['score_se']}", "Dedieu et al. 2025, Table 1"] for k in REFS]))
    ratio = m("Z4", "train_seconds") / m("Z2", "train_seconds")
    add("\n".join([
        "* **A parameter ratio against these references is not a like-for-like efficiency gain.** They read images and need a visual encoder; our arms get the 1345-d symbolic observation, which already names the objects. So no ratio is given.",
        "* `params_total` includes the auxiliary heads, which are dropped after training (`params_deployed`).",
        f"* `train_seconds` includes compilation. `wall_seconds` adds the evaluation, not the start of the process or the queue. GPU-hours = `wall_seconds` / 3600. Env steps per second = {STEPS:,} / `train_seconds`.",
        "* Two runs shared one machine, so the times hold for this lane only. No training time of the references is recorded in the roadmap.",
        f"* **Fewer parameters did not mean less compute:** Z4 has the fewest and trains {ratio:.1f} times as long as Z2, with 3 epochs instead of 4."]))

    add("## What does not follow")
    add("\n".join([
        "* **Nothing here tests the proposed architecture.** No arm contains planning, search, a learned model used for decisions, or open-loop action proposals. Z2 and Z3 are recurrent PPO (a GRU) with auxiliary prediction losses; the auxiliary heads do not choose actions.",
        "* **G1.0 or G1.1 is not \"better than the paper's agent\".** Observation and network differ.",
        f"* **Z3 is not shown to be better than Z2.** `reward_pct`: {sg(diff('Z3', 'Z2', RW))}. `score_pct`: {sg(diff('Z3', 'Z2', SC))}, about 2 SE; block J had {sg(jdiff(SC))}. The score gain has the same sign in both blocks, but no line was registered for it, "
        "so it is a lead and not a result. Equality on reward is not shown either.",
        "* **Z4 with fewer parameters is not \"more efficient\".** See its time and its spread above.",
        "* **The G1.2 failure does not show that the line cannot be reached at 1M steps.** It covers this configuration.",
        "* **Tuning effort was not equal** (P9): about 30 configurations x 4 tuning seeds stand behind Z2 and Z3, 16 trials x 2 seeds behind Z0, and Z1 was not re-tuned afterwards. The arm differences carry this bias."]))

    add("## Conformity")
    add("\n".join([
        f"* 50 of 50 runs finished, none repeated ([RUNLOG.md](results/Z/RUNLOG.md)). Phase 1, protocol EP-A, role `final`, symbolic 1345-d observation, {STEPS:,} env steps per run and 0 auxiliary steps, 256 evaluation episodes per seed, no episode cut off, final parameters.",
        f"* Code `{COMMIT[:8]}` (clean), evaluator `{EVALUATOR[:8]}`, Kaggle Tesla T4, craftax 1.7.0, jax 0.12.1. The files record their tuning budget.",
        "* `--check` also recomputes both metrics from the 22 stored rates of every run and compares the files with their Git LFS ids under `output/phase1/final_t048/Z/`.",
        "* Seeds 192-201 / 574-583 are used up."]))
    return "\n".join(out).rstrip() + "\n"


def tables_md():
    out = []
    add = lambda *x: out.extend([*x, ""])
    add("# Block Z: detailed tables (TASK-20261226-048, b9)")
    add("Written by `scripts/aggregate_phase1_final.py`; do not edit by hand. Verdicts and reading: [RESULTS.md](RESULTS.md). Values are mean ± SE over 10 seeds unless said otherwise.")
    add("## Achievement unlock rates (%)", "Share of the 256 evaluation episodes in which the achievement is unlocked at least once.")
    rate = lambda a, i: [row(a, s)["achievement_rates_pct"][i] for s in SEEDS]
    add(table(["achievement", *ARMS], [[n, *(pm(rate(a, i), "{:.1f}") for a in ARMS)] for i, n in enumerate(NAMES)]
              + [["**episode length (steps)**", *(pm(vals(a, "eval_mean_length"), "{:.1f}") for a in ARMS)]]))
    never = [n for i, n in enumerate(NAMES) if not any(any(rate(a, i)) for a in ARMS)]
    add(f"Never unlocked by any arm on any seed: {', '.join(never)}.")
    add("`score_pct` of an arm is the mean of the ten per-seed scores. It is not the score of the mean rates in this table.")
    add("## Episode length per seed", table(["seed", *ARMS], [[s, *(f"{row(a, s)['eval_mean_length']:.1f}" for a in ARMS)] for s in SEEDS]))
    add("## Paired differences per seed", "`reward_pct` / `score_pct`.")
    d = {p: (diff(*p, RW), diff(*p, SC)) for p in PAIRS}
    add(table(["seed", *(f"{a} - {b}" for a, b in PAIRS)], [[s, *(f"{d[p][0][i]:+.2f} / {d[p][1][i]:+.2f}" for p in PAIRS)] for i, s in enumerate(SEEDS)]
              + [["**mean ± SE**", *(f"{sg(d[p][0])} / {sg(d[p][1])}" for p in PAIRS)]]))
    add("## Times per seed", "`train_seconds` / `wall_seconds` on one Tesla T4.")
    add(table(["seed", *ARMS], [[s, *(f"{row(a, s)['train_seconds']:.0f} / {row(a, s)['wall_seconds']:.0f}" for a in ARMS)] for s in SEEDS]
              + [["**GPU-hours, 10 runs**", *(f"{sum(vals(a, 'wall_seconds')) / 3600:.2f}" for a in ARMS)]]))
    add(f"All 50 runs: {sum(sum(vals(a, 'wall_seconds')) for a in ARMS) / 3600:.2f} GPU-hours.")
    add("## Earlier blocks of Z1 to Z4, every seed", "`reward_pct` / `score_pct`, seeds in ascending order. Not pooled with block Z. Lanes, versions and dates: [RESULTS.md](RESULTS.md#earlier-attempts).")
    for arm in ARMS[1:]:
        add(f"### {arm} (`{REGISTERED[arm][0]}`, file name `{OLD_NAMES[arm]}`)")
        rows = [[b[0], f"{b[3][0]}-{b[3][1]}", *(f"{x:.1f} / {y:.1f}" for x, y in zip(r, s))] for b, r, s, _, _ in attempts(arm)[:-1]]
        add(table(["block", "seeds", *(f"{i}." for i in range(1, 11))], rows))
    return "\n".join(out).rstrip() + "\n"


def crafter(rates):
    return math.exp(sum(math.log1p(r) for r in rates) / len(rates)) - 1


def lfs_id(name, folder="Z"):
    """sha256 that output/ has for this result: from the pointer, or of the file itself when it is pulled."""
    with open(os.path.join(REPO, "output", "phase1", "final_t048", folder, name), "rb") as h:
        blob = h.read()
    m = re.search(rb"oid sha256:([0-9a-f]{64})", blob) if blob.startswith(b"version https://git-lfs") else None
    return m[1].decode() if m else hashlib.sha256(blob).hexdigest()


def files():
    """Violations of the registration in the 50 files, and of the block layout in the earlier ones."""
    bad = [f"{a}__s{s} missing" for a in ARMS for s in SEEDS if (a, s) not in RUNS] + [f"unexpected {k}" for k in RUNS if k[0] not in ARMS or k[1] not in SEEDS]
    for (a, s), x in RUNS.items():
        q, p, name = x["per_seed"][0], x["provenance"], f"{a}__s{s}.json"
        with open(os.path.join(EXP, "results", "Z", name), "rb") as h:
            sha = hashlib.sha256(h.read()).hexdigest()
        rates = q["achievement_rates_pct"]
        tests = {
            "schema": validate(x) == [],
            "arm, parameters, gate": (x["arm"], x["params_total"], x["gate_id"]) == REGISTERED[a],
            "protocol": (x["phase"], x["protocol"], x["role"], x["observation"]) == (1, "EP-A", "final", "symbolic_1345"),
            "steps": (x["env_steps_total"], x["env_steps_auxiliary"]) == (STEPS, 0),
            "seeds": (len(x["per_seed"]), q["seed"], q["test_seed"]) == (1, s, s + SEED_OFFSET),
            "evaluation": (q["eval_episodes"], q["eval_censored"]) == (256, 0),
            "one config per arm": (x["config"], x["arm_kwargs"], x["params_deployed"]) == tuple(RUNS[a, 192][k] for k in ("config", "arm_kwargs", "params_deployed")),
            "reward coefficient unchanged": x["config"]["rew_small"] == 1.0,
            "commits": (p["git_commit"], p["git_dirty"], x["evaluator_commit"]) == (COMMIT, False, EVALUATOR),
            "lane": (p["device"], p["packages"]["craftax"], p["packages"]["jax"]) == ("Tesla T4", "1.7.0", "0.12.1"),
            "tuning budget": bool(x["tuning_budget"]),
            "reward from rates": len(rates) == 22 and abs(sum(rates) / 22 - q[RW]) < 1e-4,
            "score from rates": abs(crafter(rates) - q[SC]) < 1e-4,
            "LFS id": lfs_id(name) == sha,
        }
        bad += [f"{name}: {k}" for k, ok in tests.items() if not ok]
    for (b, arm), d in OLD.items():
        if len(d) != 10 or len({x["arm"] for x in d.values()}) != 1 or any(x["kind"] != "run" or x["protocol"] != "EP-A" or x["role"] != "final" for x in d.values()):
            bad.append(f"block {b} {arm}: not ten EP-A final runs of one arm")
        for z, name in OLD_NAMES.items():
            if arm == name and {(x["arm"], x["params_total"]) for x in d.values()} != {REGISTERED[z][:2]}:
                bad.append(f"block {b} {arm}: not the arm of {z}")
    return bad


def claims():
    """Statements of the fixed text that depend on the data."""
    m = lambda a, k: st.mean(vals(a, k))
    g = gates()
    before = lambda arm, k: [st.mean(r if k == RW else s) for _, r, s, _, _ in attempts(arm)[:-1]]
    met = {b[0]: surpass(r, s, "MFRL_4M_reimpl") for b, r, s, _, _ in attempts("Z2")}
    tests = {
        "verdicts named in the text": [all(g[k]) for k in ("G1.0", "G1.1", "G1.2")] == [True, True, False],
        "G1.2 fails on reward only": g["G1.2"][:2] == (False, True),
        "block A failed on reward only, I passed": met["A"] == (False, True) and all(met["I"]),
        "earlier blocks on craftax 1.6.1": all(lane(d)[1] == "1.6.1" for d in OLD.values()),
        "both lanes among them": len({lane(d)[0] for d in OLD.values()}) == 2,
        "TP1 failed A, TP1h failed I, E1 failed T024-1": not any(all(surpass(old_vals(b, a, RW), old_vals(b, a, SC), "MFRL_4M_reimpl")) for b, a in (("A", "TP1"), ("I", "TP1h"), ("T024-1", "E1"))),
        "E1 mean of T024-1 above the line": st.mean(old_vals("T024-1", "E1", RW)) > line("MFRL_4M_reimpl")[0],
        "all earlier arms listed": {a for _, a in OLD} == set(OLD_NAMES.values()) | {a for a, _ in OTHER},
        "Z1 above, Z4 below its earlier blocks, both metrics": all(m("Z1", k) > max(before("Z1", k)) and m("Z4", k) < min(before("Z4", k)) for k in (RW, SC)),
        "Z4 spreads most": all(st.stdev(vals("Z4", k)) > st.stdev(vals(a, k)) for a in ARMS[:4] for k in (RW, SC)),
        "Z4 has the fewest parameters": all(RUNS["Z4", 192][k] < RUNS[a, 192][k] for a in ARMS[:4] for k in ("params_total", "params_deployed")),
        "Z4 has 3 epochs, Z2 4": (RUNS["Z4", 192]["config"]["epochs"], RUNS["Z2", 192]["config"]["epochs"]) == (3, 4),
        "Z3 - Z2: reward within 1 SE, score about 2 SE, score above 0 in J too": abs(st.mean(diff("Z3", "Z2", RW))) < se(diff("Z3", "Z2", RW))
        and 1.9 < st.mean(diff("Z3", "Z2", SC)) / se(diff("Z3", "Z2", SC)) < 2.1 and st.mean(jdiff(SC)) > 0,
        "one recipe for Z1-Z3": RUNS["Z1", 192]["config"] == RUNS["Z2", 192]["config"] == RUNS["Z3", 192]["config"],
        "GRU-TP configuration equal in all blocks": all(x["arm_kwargs"] == RUNS["Z2", 192]["arm_kwargs"] and all(v == RUNS["Z2", 192]["config"][k] for k, v in x["config"].items())
                                                        for (_, a), d in OLD.items() if a == "G4TP1" for x in d.values()),
    }
    return [k for k, ok in tests.items() if not ok]


def main():
    check, failed = "--check" in sys.argv[1:], []
    for name, text in (("RESULTS.md", results_md()), ("TABLES_Z.md", tables_md())):
        path = os.path.join(EXP, name)
        if not check:
            with open(path, "w", encoding="utf-8") as h:
                h.write(text)
            continue
        with open(path, encoding="utf-8") as h:
            got = h.read()
        a, b = got.splitlines(), text.splitlines()
        bad = [f"{name}:{i + 1}: {x[:120]!r}, expected {y[:120]!r}" for i, (x, y) in enumerate(zip(a, b)) if x != y]
        bad += [f"{name}: {len(a)} lines, {len(b)} expected"] if len(a) != len(b) else []
        print(f"{name}: {len(NUM.findall(got))} numbers in {len(a)} lines compared, {len(bad)} mismatches")
        failed += bad
    fbad, cbad = files(), claims()
    print(f"result files: {len(RUNS)} of block Z, {sum(map(len, OLD.values()))} of earlier blocks, {len(fbad)} violations")
    print(f"statements: {len(cbad)} false")
    for x in failed + fbad + cbad:
        print("  MISMATCH", x)
    sys.exit(1 if failed or fbad or cbad else 0)


if __name__ == "__main__":
    main()
