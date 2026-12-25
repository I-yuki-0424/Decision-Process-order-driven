"""TASK-047: stage tables and pre-registered verdicts of the off-policy recurrent Q-learner (RQ) for G1.2.
Standard library only; nothing is trained and no result file is changed.

  python3 scripts/aggregate_rq.py --stage S1 > docs/experiments/2026-12-26_offpolicy_recurrent/TABLES_S1.md
  python3 scripts/aggregate_rq.py --stage S1 --check     # the committed TABLES_S1.md must equal the recomputed one

--stage S1|S2|FINAL reads <dir>/results/<stage>/<Q1..Q8|C0>__s<seed>.json. --dropped Q7,Q8 names the configurations removed by an
amendment (only from the end of the list; Q1-Q3 always stay). Exit 1 if the verdict is refused or --check finds a difference.
The rules are those of <dir>/README.md (sections 3-6 and 11); this file was committed before any result.
SE = sample standard deviation / sqrt(n). Lines are compared unrounded.
code_sha256 covers src/ and the runner script, and C0 has another runner than RQ: it must be identical among the RQ files of a
stage and among the C0 files of a stage, not between the two.
Not handled: a configuration or seed that failed twice (README section 6) shows up as a missing seed, so no verdict is printed.
"""
import argparse
import glob
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from result_schema import load_result, validate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "docs", "experiments", "2026-12-26_offpolicy_recurrent")

# id -> (U, resets, auxiliary), README section 4
CONFIGS = {"Q1": (128, True, True), "Q2": (32, True, True), "Q3": (128, False, True), "Q4": (128, True, False),
           "Q5": (8, False, True), "Q6": (32, False, True), "Q7": (32, True, False), "Q8": (32, False, False)}
ALWAYS_KEPT = ("Q1", "Q2", "Q3")
HIGH_U = (128, 96, 64)   # README section 8: an amendment before stage 1 may lower "128" in Q1, Q3 and Q4
CONTROL = "C0"
CONTROL_ARM, CONTROL_KEY, RQ_KEY = "gru256+ln+skip+tp1", "ppo_gru", "rq_gru"
SEEDS = {"S1": (7500, 7501), "S2": (7510, 7511, 7512, 7513), "FINAL": tuple(range(192, 202))}
TEST_OFFSET = {"S1": 0, "S2": 0, "FINAL": 382}   # FINAL: test seeds 574-583
LABELS = {"S1": ("EP-A-tuning", "tune", None), "S2": ("EP-A-tuning", "tune", None), "FINAL": ("EP-A", "final", "G1.2")}
ENV_STEPS, EVAL_EPISODES, DEVICE = 999_424, 256, "Tesla T4"
PHASES, COLLECTIONS = 240, 244   # U is applied after collections 5..244 (README section 3)

S1_REWARD = 54.0   # SOURCE: README.md of the experiment, section 4
S2_REWARD = 56.5   # SOURCE: README.md of the experiment, section 5
REF_REWARD = 55.49   # SOURCE: Dedieu et al. 2025, arXiv 2502.01591v3, Table 1, MFRL_best reward
REF_SCORE = 16.77   # SOURCE: Dedieu et al. 2025, arXiv 2502.01591v3, Table 1, MFRL_best score

# order of achievement_rates_pct (mlflow_ingest.ACHIEVEMENT_NAMES; copied because that module needs yaml)
NAMES = (
    "collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink", "make_wood_pickaxe", "make_wood_sword", "place_plant",
    "defeat_zombie", "collect_stone", "place_stone", "eat_plant", "defeat_skeleton", "make_stone_pickaxe", "make_stone_sword", "wake_up",
    "place_furnace", "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe", "make_iron_sword")


def row(d):
    return d["per_seed"][0]


def order(arm):
    return 9 if arm == CONTROL else int(arm[1:])


def label(utd, reset, aux):
    return f"gru256+ln+skip+rq_u{utd}" + ("+reset" if reset else "") + ("+tp1" if aux else "")


def utd_of(arm, d):
    """U of a run: the control's PPO epochs, else config.utd (None if not stored)."""
    return (d["config"] or {}).get("epochs" if arm == CONTROL else "utd")


def load(results_dir):
    """({(arm, seed): record}, [problems of files that cannot be used at all])."""
    runs, bad = {}, []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        name = os.path.basename(f)
        m = re.fullmatch(r"(C0|Q[1-8])__s(\d+)\.json", name)
        if not m:
            bad.append(f"{name}: unexpected file name")
            continue
        try:
            d = load_result(f)
        except ValueError as e:
            bad.append(f"{name}: unreadable ({e})")
            continue
        missing = validate(d)
        if d["kind"] != "run" or missing:
            bad.append(f"{name}: not a complete run record (kind {d['kind']}, missing: {', '.join(missing) or '-'})")
            continue
        r = d["per_seed"]
        need = ("seed", "test_seed", "reward_pct", "score_pct", "eval_episodes", "achievement_rates_pct")
        if len(r) != 1 or any(r[0].get(k) is None for k in need) or len(r[0]["achievement_rates_pct"]) != len(NAMES):
            bad.append(f"{name}: per_seed is not one complete row")
            continue
        if not all(math.isfinite(r[0][k]) for k in ("reward_pct", "score_pct")):
            bad.append(f"{name}: reward_pct or score_pct is not finite")
            continue
        runs[m[1], int(m[2])] = d
    return runs, bad


def problems(stage, runs, dropped):
    """Every reason to refuse a verdict that the stored files can decide."""
    bad = []
    tail = tuple(CONFIGS)[len(CONFIGS) - len(dropped):]
    if set(dropped) != set(tail) or set(dropped) & set(ALWAYS_KEPT):
        bad.append(f"--dropped {','.join(dropped)}: configurations are dropped only from the end of the list and Q1-Q3 always stay")
    present = sorted({a for a, _ in runs if a != CONTROL}, key=order)
    if stage == "S1":
        arms = [a for a in CONFIGS if a not in dropped]
    else:
        arms = present
        if len(present) != 1:
            bad.append(f"{stage} needs exactly one RQ configuration, found {', '.join(present) or 'none'}")
        bad += [f"{a}: listed in --dropped" for a in present if a in dropped]
    expected = {(a, s) for a in arms + [CONTROL] for s in SEEDS[stage]}
    bad += [f"{a}__s{s}: missing" for a, s in sorted(expected - set(runs), key=lambda k: (order(k[0]), k[1]))]
    bad += [f"{a}__s{s}: not expected in {stage}" for a, s in sorted(set(runs) - expected)]

    protocol, role, gate = LABELS[stage]
    for (arm, seed), d in runs.items():
        r, p = row(d), d["provenance"] or {}
        tests = {
            f"protocol is not {protocol}": d["protocol"] == protocol,
            f"role is not {role}": d["role"] == role,
            f"gate_id is not {gate}": d["gate_id"] == gate,
            "seed differs from the file name": d["seeds"] == [seed] and r["seed"] == seed,
            f"test seed is not {seed + TEST_OFFSET[stage]}": r["test_seed"] == seed + TEST_OFFSET[stage],
            f"env_steps_total is not {ENV_STEPS}": d["env_steps_total"] == ENV_STEPS,
            f"eval_episodes is not {EVAL_EPISODES}": r["eval_episodes"] == EVAL_EPISODES,
            "tree was dirty (provenance.git_dirty is not false)": p.get("git_dirty") is False,
            f"device is not {DEVICE}": p.get("device") == DEVICE,
            "no craftax version": bool((p.get("packages") or {}).get("craftax")),
            "no code_sha256": bool(p.get("code_sha256"))}
        if arm == CONTROL:
            tests["arm is not the control"] = (d["arm"], d["arm_key"]) == (CONTROL_ARM, CONTROL_KEY)
        else:
            u, reset, aux = CONFIGS[arm]
            stored = utd_of(arm, d)
            allowed = HIGH_U if u == HIGH_U[0] else (u,)
            tests[f"arm, arm_key or config.utd do not fit {arm}"] = (
                stored in allowed and d["arm"] == label(stored, reset, aux) and d["arm_key"] == RQ_KEY)
        bad += [f"{arm}__s{seed}: {n}" for n, ok in tests.items() if not ok]

    high = sorted({utd_of(a, d) for (a, _), d in runs.items() if a != CONTROL and CONFIGS[a][0] == HIGH_U[0] and utd_of(a, d)})
    if len(high) > 1:
        bad.append(f"Q1, Q3 and Q4 use different high ratios: {high}")
    provs = [(a == CONTROL, d["provenance"] or {}) for (a, _), d in runs.items()]
    versions = sorted({str((p.get("packages") or {}).get("craftax")) for _, p in provs})
    if len(versions) > 1:
        bad.append(f"craftax versions differ inside the stage: {', '.join(versions)}")
    for control, who in ((False, "RQ"), (True, CONTROL)):
        codes = sorted({str(p.get("code_sha256"))[:8] for c, p in provs if c == control})
        if len(codes) > 1:
            bad.append(f"code_sha256 differs between the {who} files of the stage: {', '.join(codes)}")
    return bad


def se(v):
    return st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pm(v, sign=""):
    return f"{st.mean(v):{sign}.3f} ± {se(v):.3f}" if len(v) > 1 else f"{v[0]:{sign}.3f} ± -"


def num(x, fmt):
    return "-" if x is None else format(x, fmt)


def verdict(stage, runs, arms):
    """Lines of the verdict section. Only called when problems() is empty."""
    def values(a, m):
        return [row(runs[a, s])[m] for s in SEEDS[stage]]

    if stage == "S1":
        best = min(arms, key=lambda a: (-st.mean(values(a, "reward_pct")), -st.mean(values(a, "score_pct")), utd_of(a, runs[a, SEEDS[stage][0]]), order(a)))
    else:
        best = arms[0]
    reward, score = values(best, "reward_pct"), values(best, "score_pct")
    name = f"{best} (`{runs[best, SEEDS[stage][0]]['arm']}`)"
    if stage == "FINAL":
        r, s = st.mean(reward) - 2 * se(reward), st.mean(score) - 2 * se(score)
        word = "G1.2 PASS" if r > REF_REWARD and s > REF_SCORE else "G1.2 FAIL"
        return [f"{name}, {len(reward)} seeds: reward_pct mean - 2 SE = {r:.6f} (line > {REF_REWARD}); score_pct mean - 2 SE = {s:.6f} (line > {REF_SCORE}).",
                "Reference: `MFRL_best`, Dedieu et al. 2025, arXiv 2502.01591v3, Table 1. It uses the image observation, ours is symbolic.",
                f"**Verdict: {word}**"]
    line = S1_REWARD if stage == "S1" else S2_REWARD
    r, s = st.mean(reward), st.mean(score)
    ok = r >= line and s > REF_SCORE
    word = ("CONTINUE" if ok else "NO-GO") if stage == "S1" else ("GO" if ok else "NO-GO")
    return [f"{'Best configuration: ' if stage == 'S1' else ''}{name}, {len(reward)} seeds: mean reward_pct = {r:.6f} (line >= {line}); "
            f"mean score_pct = {s:.6f} (line > {REF_SCORE}).", f"**Verdict: {word}**"]


def report(stage, results_dir, dropped=()):
    """(Markdown, verdict given)."""
    runs, unusable = load(results_dir)
    bad = unusable + problems(stage, runs, list(dropped))
    out = [f"# RQ stage {stage} (TASK-047)", "",
           f"Generated by `python3 scripts/aggregate_rq.py --stage {stage}" + (f" --dropped {','.join(dropped)}" if dropped else "")
           + f"` from `results/{stage}/*.json`. Do not edit. SE = sample standard deviation / sqrt(n). Differences are paired by seed.",
           "Dropped by amendment: " + (", ".join(dropped) if dropped else "none") + ".", ""]
    add = lambda *x: out.extend([*x, ""])
    keys = sorted(runs, key=lambda k: (order(k[0]), k[1]))
    arms = sorted({a for a, _ in keys}, key=order)
    seeds_of = {a: [s for b, s in keys if b == a] for a in arms}

    def values(a, m):
        return [row(runs[a, s])[m] for s in seeds_of[a]]

    add("## Every run",
        "U = trained transitions per new real transition after collection 5 (C0: PPO epochs); whole run = U x "
        f"{PHASES} / {COLLECTIONS} (C0: U).")
    rows = []
    for a, s in keys:
        d, r = runs[a, s], row(runs[a, s])
        p, u = d["provenance"] or {}, utd_of(a, d)
        whole = None if u is None else u if a == CONTROL else u * PHASES / COLLECTIONS
        target = d.get("params_target_copy", r.get("params_target_copy"))
        rows.append([a, f"`{d['arm']}`", s, r["test_seed"], f"{r['reward_pct']:.3f}", f"{r['score_pct']:.3f}", num(r.get("wall_seconds"), ".0f"),
                     num(r.get("train_seconds"), ".0f"), num(u, ""), num(whole, ".2f"), num(d["params_total"], ","), num(d["params_deployed"], ","),
                     num(target, ","), str(d["git_commit"])[:8], str(p.get("code_sha256"))[:8], p.get("device", "-")])
    add(table(["id", "arm", "seed", "test seed", "reward_pct", "score_pct", "wall s", "train s", "U", "whole-run U", "params_total",
               "params_deployed", "target copy", "commit", "code", "device"], rows))

    add("## Means")
    add(table(["id", "n", "reward_pct", "score_pct"], [[a, len(seeds_of[a]), pm(values(a, "reward_pct")), pm(values(a, "score_pct"))] for a in arms]))

    add("## Paired differences to C0 of the same seed")
    rows = []
    for a in arms:
        seeds = [s for s in seeds_of[a] if (CONTROL, s) in runs]
        if a == CONTROL or not seeds:
            continue
        cells = [a, len(seeds)]
        for m in ("reward_pct", "score_pct"):
            v = [row(runs[a, s])[m] - row(runs[CONTROL, s])[m] for s in seeds]
            cells += [" / ".join(f"{x:+.3f}" for x in v), pm(v, "+")]
        rows.append(cells)
    add(table(["id", "n", "reward_pct per seed", "mean ± SE", "score_pct per seed", "mean ± SE"], rows))

    add("## Achievement rates (%, mean over the seeds)")
    cols = [[st.mean(v) for v in zip(*values(a, "achievement_rates_pct"))] for a in arms]
    add(table(["achievement"] + arms, [[n] + [f"{c[i]:.1f}" for c in cols] for i, n in enumerate(NAMES)]))

    add("## Verdict")
    if bad:
        add("**Verdict: refused**", "\n".join(f"- {x}" for x in bad))
    else:
        add(*verdict(stage, runs, [a for a in arms if a != CONTROL]))
    return "\n".join(out).rstrip() + "\n", not bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=list(SEEDS))
    ap.add_argument("--check", action="store_true", help="compare <dir>/TABLES_<stage>.md with the recomputed text; print only the outcome")
    ap.add_argument("--dir", default=EXP, help="experiment directory holding results/ (default: the TASK-047 one)")
    ap.add_argument("--dropped", default="", help="comma-separated configurations removed by an amendment, e.g. Q7,Q8")
    a = ap.parse_args(argv)
    dropped = sorted({x.strip() for x in a.dropped.split(",") if x.strip()})
    unknown = [x for x in dropped if x not in CONFIGS]
    if unknown:
        ap.error(f"--dropped: unknown configuration {', '.join(unknown)}")
    text, given = report(a.stage, os.path.join(a.dir, "results", a.stage), dropped)
    if not a.check:
        sys.stdout.write(text)
        return 0 if given else 1
    path = os.path.join(a.dir, f"TABLES_{a.stage}.md")
    same = False
    if os.path.exists(path):
        with open(path, encoding="utf-8") as h:
            same = h.read() == text
    print(f"{path}: {'matches' if same else 'differs or is missing'}; verdict {'given' if given else 'refused'}")
    return 0 if same and given else 1


if __name__ == "__main__":
    sys.exit(main())
