"""TASK-048 reruns: write RESULTS_RERUN.md of docs/experiments/2026-12-26_phase1_final from the old and new result files.
Standard library only; nothing is trained and no result file is changed.

  python3 scripts/aggregate_phase1_rerun.py           # write the report
  python3 scripts/aggregate_phase1_rerun.py --check   # compare every line with the result files, check the files and the statements; exit 1 on a mismatch

Rules: README.md of that directory, section 3 and Amendment 1. SE = sample standard deviation / sqrt(n); rules compare unrounded values.
"""
import glob
import hashlib
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_phase1_final import DOCS, EVALUATOR, EXP, NUM, RW, SC, STEPS, crafter, f2, lfs_id, pm, se, sg, table  # noqa: E402
from result_schema import load_result, validate  # noqa: E402

S4, S2 = (7100, 7101, 7102, 7103), (7100, 7101)
T041, T044, T046 = "2026-11-25_dyna_g12/results", "2026-12-22_reward_memory/results", "2026-12-23_predictor_ab_oracle_limits/results"
COMMITS = {"r1": "c8761cc014ed5dd623bbad0f7a041f6d1e249ee2", "r2": "20858fac5e4514d86fcdf891d17f65a3441d1309"}
# arm: (directory of the old files, seeds, kernel, description)
ARMS = {
    "C0": (f"{T041}/S1", S4, "r1", "GRU-TP control"),
    "L1": (f"{T041}/S1", S4, "r1", "learned model v1"),
    "L2": (f"{T041}/S2", S4, "r1", "learned model v2"),
    "L3": (f"{T041}/S3", S4, "r1", "as L2, horizon 4"),
    "L4": (f"{T041}/S4", S4, "r1", "as L2, model reads the GRU state"),
    "O1": (f"{T041}/S1", S4, "r2", "**oracle**, 1:1"),
    "O2": (f"{T041}/S2", S4, "r2", "**oracle**, 2:1"),
    "F_sim_sim": (f"{T041}/F", S2, "r2", "**oracle**, horizon 1, 1:1"),
    "F_sim_model": (f"{T041}/F", S2, "r2", "simulator observation, learned reward v2"),
    "F_model_sim": (f"{T041}/F", S2, "r2", "learned observation, simulator reward"),
    "F_model_model": (f"{T041}/F", S2, "r2", "both learned, v2"),
    "F_sim_modelv3": (T044, S2, "r2", "simulator observation, reward model with memory"),
}
LEARNED = ("L1", "L2", "L3", "L4")
CELLS = tuple(a for a in ARMS if a.startswith("F_"))
E3 = ("adj_r2", "view_r2", "adj_r4", "view_r4")
LINE_E3, ORACLE_LIMIT, CONTROL_LIMIT = 56.5, 2.0, 1.0   # TASK-046 README; README.md section 3


def get(folder, arm, seed):
    return load_result(os.path.join(DOCS, folder, f"{arm}__s{seed}.json"))


NEW = {(a, s): get("2026-12-26_phase1_final/results/RERUN", a, s) for a, (_, seeds, _, _) in ARMS.items() for s in seeds}
OLD = {(a, s): get(d, a, s) for a, (d, seeds, _, _) in ARMS.items() for s in seeds}
T46 = {(a, s): get(f"{T046}/{'E2' if a in ('C0', 'r1') else 'E3'}", a, s) for a in ("C0", "r1", *E3) for s in range(7400, 7404)}
# the same recipe and seed twice on one lane: (lane, seed, first run, second run)
REPEATS = [("PC", s, OLD["C0", s], get(T044, "C0", s)) for s in S2]
REPEATS += [("Kaggle", s, T46["C0", s], get(f"{T046}/E1" if s < 7402 else "2026-12-26_phase1_final/results/E1", "translog", s)) for s in range(7400, 7404)]


def val(x, k):
    return x["per_seed"][0][k]


def vals(runs, arm, k, seeds=None):
    return [val(runs[arm, s], k) for s in seeds or ARMS[arm][1]]


def diff(runs, a, b, k):
    """a - b, paired, on the seeds of the arm with fewer seeds."""
    seeds = min(ARMS[a][1], ARMS[b][1], key=len)
    return [x - y for x, y in zip(vals(runs, a, k, seeds), vals(runs, b, k, seeds))]


def moved(a, k, seeds=None):
    """new - old, by seed."""
    return [x - y for x, y in zip(vals(NEW, a, k, seeds), vals(OLD, a, k, seeds))]


def each(v):
    return " / ".join(f"{x:+.2f}" for x in v)


def spread(d):
    """Standard deviation of one run around its seed's mean, from differences of pairs."""
    return math.sqrt(sum(x * x for x in d) / (2 * len(d)))


def repeats(k, lanes=("PC", "Kaggle")):
    return [val(b, k) - val(a, k) for lane, _, a, b in REPEATS if lane in lanes]


def lane_check():
    """PC - Kaggle of the oracle cell and of the control on 7100-7101, by seed."""
    return [-x for x in moved("F_sim_sim", RW, S2)], [-x for x in moved("C0", RW, S2)]


def reading(oracle, control):
    """README.md section 3, unrounded."""
    if st.mean(oracle) > ORACLE_LIMIT:
        return "lane difference" if abs(st.mean(control)) <= CONTROL_LIMIT else "not resolved"
    return "seed effect"


def report():
    m = lambda runs, a, k=RW, seeds=None: st.mean(vals(runs, a, k, seeds))
    pair = lambda a, b, k=RW: (sg(diff(OLD, a, b, k)), sg(diff(NEW, a, b, k)))
    out = []
    add = out.append
    o, c = lane_check()
    off = st.mean(o)
    rep = spread(repeats(RW))
    r1 = [val(T46["r1", s], RW) for s in range(7400, 7404)]
    e3 = {a: st.mean(val(T46[a, s], RW) for s in range(7400, 7404)) for a in E3}
    passing = [a for a in E3 if e3[a] + off >= LINE_E3]
    others = [-st.mean(moved(a, RW)) for a in CELLS[1:]]

    add(f"""# Reruns: old against new values, and the lane question (TASK-20261226-048)

Generated by `scripts/aggregate_phase1_rerun.py` from the result files; do not edit by hand. Rules: [README.md](README.md), section 3 and Amendment 1.

## Result

* **The four main conclusions of TASK-041 and TASK-044 hold on the new values:** learned one-step Dyna is below the control, the oracle gains at 1:1 and 2:1, the reward model
  is the larger error in the factorial, and the reward model with memory stays below the control.
* **Two side statements do not hold:** "learned observations with true rewards are above the control" ({pair('F_model_sim', 'C0')[1]} now, {pair('F_model_sim', 'C0')[0]} before), and "model v2 is
  better than v1" is no longer resolved ({pair('L2', 'L1')[1]} now, {pair('L2', 'L1')[0]} before).
* **Lane question: {reading(o, c)}.** `F_sim_sim` is {off:.2f} higher on the PC (limit {ORACLE_LIMIT}), but the control differs too, by {st.mean(c):+.2f} (limit {CONTROL_LIMIT} in absolute value).
  2 seeds, suggestive only.
* **E3 of TASK-046 stays NO-GO.** The lane doubt about it stays open, and its seed explanation has become less likely.
* **The same recipe and seed on one lane differs** by up to {max(map(abs, repeats(RW))):.2f} `reward_pct`; the standard deviation of a single run is about {rep:.2f}.

Tuning seeds, role `tune`, no gate. **O1, O2 and all F cells use the simulator: upper-bound or diagnostic controls (P3), never results of the method.** Metrics in percent;
± is the SE (sample standard deviation / sqrt(n)). With 2 seeds an SE only says how close the two seeds are.

## Old and new values

Old: PC (RTX 3060 Ti), TASK-041; `F_sim_modelv3` TASK-044. New: Kaggle T4, `results/RERUN/`. 38 runs, none failed. The paper uses the new values.
"One-step" means a model that predicts one step from the current observation; L1, L2, L4, O1 and O2 roll it (or the simulator) out for 16 steps, L3 for 4, the F cells for 1.
An old-new difference mixes lane, XLA flags (old L2-L4 and F cells had `--xla_gpu_autotune_level=0`) and GPU nondeterminism.
""")
    rows = []
    for a, (_, seeds, _, what) in ARMS.items():
        rows.append([f"`{a}`", what, len(seeds), *(x for k in (RW, SC) for x in (pm(vals(OLD, a, k)), pm(vals(NEW, a, k)), sg(moved(a, k))))])
    add(table(["arm", "what", "seeds", "`reward_pct` old", "new", "new - old", "`score_pct` old", "new", "new - old"], rows))
    add("\nPer seed:\n")
    rows = [[f"`{a}`", s, *(x for k in (RW, SC) for x in (f2(val(OLD[a, s], k)), f2(val(NEW[a, s], k)), f"{val(NEW[a, s], k) - val(OLD[a, s], k):+.2f}"))] for a, s in NEW]
    add(table(["arm", "seed", "`reward_pct` old", "new", "new - old", "`score_pct` old", "new", "new - old"], rows))
    big = max(NEW, key=lambda q: abs(val(NEW[q], RW) - val(OLD[q], RW)))
    add(f"""
The largest change is `{big[0]}` on seed {big[1]}: {val(NEW[big], RW) - val(OLD[big], RW):+.2f} `reward_pct`.

## Paired differences to the control

Old: against the C0 of TASK-041. New: against the rerun C0. Same seeds in each pair. `F_sim_modelv3` was compared in TASK-044 with the C0 rerun there
({sg([val(OLD['F_sim_modelv3', s], RW) - val(REPEATS[i][3], RW) for i, s in enumerate(S2)])}); against the C0 of TASK-041 it is the value below.
""")
    rows = [[f"`{a}`", len(ARMS[a][1]), *pair(a, "C0"), each(diff(NEW, a, "C0", RW)), *pair(a, "C0", SC)] for a in ARMS if a != "C0"]
    add(table(["arm - C0", "seeds", "`reward_pct` old", "new", "new, by seed", "`score_pct` old", "new"], rows))
    add("\nBetween arms:\n")
    rows = [[f"`{a}` - `{b}`", what, len(diff(NEW, a, b, RW)), *pair(a, b), each(diff(NEW, a, b, RW)), *pair(a, b, SC)] for a, b, what in (
        ("L2", "L1", "model v2 against v1"), ("L3", "L2", "shorter horizon"), ("L4", "L2", "model reads the GRU state"), ("O2", "O1", "2:1 against 1:1"),
        ("F_sim_model", "F_sim_sim", "learned reward, simulator observation"), ("F_model_model", "F_model_sim", "learned reward, learned observation"),
        ("F_model_sim", "F_sim_sim", "learned observation, simulator reward"), ("F_model_model", "F_sim_model", "learned observation, learned reward"),
        ("F_sim_modelv3", "F_sim_model", "memory against v2"), ("F_sim_modelv3", "F_sim_sim", "memory against the true reward"))]
    add(table(["difference", "what", "seeds", "`reward_pct` old", "new", "new, by seed", "`score_pct` old", "new"], rows))
    add(f"""
## Do the conclusions hold?

| | conclusion | on the new values | why |
|---|---|---|---|
| a | learned one-step Dyna is below the control (TASK-041) | **holds** | L1 to L4 are {', '.join(f'{st.mean(diff(NEW, a, "C0", RW)):+.2f}' for a in LEARNED)}; all 16 paired differences are negative, in both metrics |
| b | the oracle gains at 1:1 and 2:1 (TASK-041) | **holds** | {pair('O1', 'C0')[1]} and {pair('O2', 'C0')[1]}; all 8 differences are positive, in both metrics |
| c | the factorial blames the reward model (TASK-041) | **holds**, 2 seeds | learned reward costs {-st.mean(diff(NEW, 'F_sim_model', 'F_sim_sim', RW)):.2f} and {-st.mean(diff(NEW, 'F_model_model', 'F_model_sim', RW)):.2f}; learned observation costs {-st.mean(diff(NEW, 'F_model_sim', 'F_sim_sim', RW)):.2f} with true rewards and nothing visible with learned ones ({pair('F_model_model', 'F_sim_model')[1]}) |
| d | the reward model with memory stays below the control (TASK-044) | **holds**, 2 seeds | {pair('F_sim_modelv3', 'C0')[1]}, both seeds negative; it still improves on v2 by {pair('F_sim_modelv3', 'F_sim_model')[1]} |

What changes around them:

* **c, "with learned observations but true rewards it is above the control": does not hold.** The new difference is {pair('F_model_sim', 'C0')[1]} (seeds {each(diff(NEW, 'F_model_sim', 'C0', RW))}); in
  `score_pct` it is {pair('F_model_sim', 'C0', SC)[1]}. So a gain from true rewards alone is not shown.
* **The horizon-1 oracle gains less than before:** `F_sim_sim` - C0 is {pair('F_sim_sim', 'C0')[1]} instead of {pair('F_sim_sim', 'C0')[0]}, and {pair('F_sim_sim', 'C0', SC)[1]} in `score_pct`. A gain there is not shown by
  these 2 seeds. Conclusion b rests on O1 and O2, not on this cell.
* **L2 is no longer the best learned arm, and v2 against v1 is not resolved** ({pair('L2', 'L1')[1]}). L1 rose by {st.mean(moved('L1', RW)):.2f}, driven by seeds 7100 and 7101. The highest learned mean is now L3
  ({m(NEW, 'L3'):.2f}). No arm is selected from this.
* A shorter horizon (L3 - L2: {pair('L3', 'L2')[1]}) and the GRU state (L4 - L2: {pair('L4', 'L2')[1]}) still do not repair the learned model: both arms stay below the control.
* 2:1 against 1:1 (O2 - O1) is {pair('O2', 'O1')[1]} instead of {pair('O2', 'O1')[0]}: same sign, about {st.mean(diff(NEW, 'O2', 'O1', RW)) / se(diff(NEW, 'O2', 'O1', RW)):.1f} SE from 0.
* The held-out model diagnostics of the old reports (reward on achievement steps, block accuracy) are not re-evaluated here.

## Lane question

Rule (README.md, section 3): PC - Kaggle of `F_sim_sim` above {ORACLE_LIMIT} with the control within {CONTROL_LIMIT} (absolute) means that the lanes differ for the imagined-update path; otherwise a seed
effect. If the oracle is above {ORACLE_LIMIT} **and** the control is outside {CONTROL_LIMIT}, "seed effect" does not follow and the report says "not resolved".
""")
    rows = [[n, *(f2(val(r[a, s], RW)) for s in S2 for r in (OLD, NEW)), f"{m(OLD, a, RW, S2):.2f}", f"{m(NEW, a, RW, S2):.2f}", sg(d)] for n, a, d in (("`F_sim_sim`", "F_sim_sim", o), ("C0", "C0", c))]
    add(table(["`reward_pct`", "7100 PC", "7100 Kaggle", "7101 PC", "7101 Kaggle", "mean PC", "mean Kaggle", "PC - Kaggle"], rows))
    alt = st.mean(val(REPEATS[i][3], RW) - val(NEW["C0", s], RW) for i, s in enumerate(S2))
    add(f"""
**Reading: {reading(o, c)}.** The oracle condition is met ({off:.2f}). The control exceeds its limit by {abs(st.mean(c)) - CONTROL_LIMIT:.2f}, far less than the noise of such a difference, and in the other direction: the PC control is
lower. With the PC control of TASK-044 the control difference would be {alt:+.2f}, inside the limit. The registered control is the one of TASK-041, so the reading is not changed; this shows how little the
limit can carry with 2 seeds.

What the numbers suggest beyond the rule (post hoc):

* **Different seeds do not explain the gap.** On Kaggle, seeds 7100-7101 give {pm(vals(NEW, 'F_sim_sim', RW))}, the same level as `r1` of TASK-046 on seeds 7400-7403 ({pm(r1)}). The high value belongs to the PC runs, not
  to the seeds. A plain "seed effect" would be the wrong name for it.
* **It is not a general offset of imagined updates.** The horizon-16 oracles are not higher on the PC (PC - Kaggle: O1 {-st.mean(moved('O1', RW)):+.2f}, O2 {-st.mean(moved('O2', RW)):+.2f}). The other four F cells are higher there by only
  {min(others):.2f} to {max(others):.2f}.
* **The lane is confounded with an XLA flag.** All old F cells ran with `--xla_gpu_autotune_level=0`; the old C0, L1, O1 and O2 did not. GPU, flag and chance cannot be separated here.
* The planned check on the PC ([L0.md](L0.md): `r1` and C0 on seeds 7400-7401) was not run, because the owner's PC setting never allowed GPU jobs. It adds nothing in either direction.

### Consequence for the E3 NO-GO of TASK-046

* **The registered verdict stays NO-GO.** All its runs are on one lane, and Kaggle has now given the same horizon-1 oracle level on two disjoint seed sets.
* **The doubt in its [RELIABILITY.md](../2026-12-23_predictor_ab_oracle_limits/RELIABILITY.md) is narrowed, not removed.** It named seeds, GPU, code version and the unused v2 model as possible causes. The rerun
  kept seeds and model, and Amendment 1 found the same XLA program for old and new code. What is left is the lane (GPU and flag) or chance.
* The arithmetic of the doubt is unchanged: adding {off:.2f} to the E3 means would lift {len(passing)} of 4 above {LINE_E3} (""" + ", ".join(f"`{a}` {e3[a]:.2f} -> {e3[a] + off:.2f}" for a in E3) + f"""). That is not evidence for a GO: such an
  offset is not established, and O1 and O2 do not show it.
* So the NO-GO is a statement about horizon 1 on Kaggle T4. Deciding run, not planned: `F_sim_sim` on the PC with and without the flag, several repeats per seed.

## Same recipe, same seed, one lane: how far do runs repeat?

All repeated runs of an identical recipe and seed on one lane; every one is the GRU-TP control. PC: C0 of TASK-041 and of TASK-044 (the second with the XLA flag, so not strictly identical). Kaggle: C0 of
TASK-046 and the transition-log run of the same seed (7400-7401 TASK-046, 7402-7403 this task), which trains the same recipe. The rerun C0 has no second run on its lane.
""")
    rows = [[lane, s, *(x for k in (RW, SC) for x in (f2(val(a, k)), f2(val(b, k)), f"{val(b, k) - val(a, k):+.2f}"))] for lane, s, a, b in REPEATS]
    add(table(["lane", "seed", "`reward_pct` 1st", "2nd", "2nd - 1st", "`score_pct` 1st", "2nd", "2nd - 1st"], rows))
    add("\nStandard deviation of one run = sqrt(sum d^2 / 2n):\n")
    allm = {k: [x for a in ARMS for x in moved(a, k)] for k in (RW, SC)}
    rows = [[n, len(repeats(RW, l)), f2(spread(repeats(RW, l))), f"{max(map(abs, repeats(RW, l))):.2f}", f2(spread(repeats(SC, l))), f"{max(map(abs, repeats(SC, l))):.2f}"]
            for n, l in (("PC", ("PC",)), ("Kaggle", ("Kaggle",)), ("**both**", ("PC", "Kaggle")))]
    rows.append(["for comparison: old against new, all arms, lanes mixed", len(allm[RW]), f2(spread(allm[RW])), f"{max(map(abs, allm[RW])):.2f}", f2(spread(allm[SC])), f"{max(map(abs, allm[SC])):.2f}"])
    add(table(["pairs", "n", "`reward_pct` SD", "largest", "`score_pct` SD", "largest"], rows))
    add(f"""
* Seed 7400 repeated exactly on Kaggle, the other five did not. A seed does not fix the result on a GPU.
* If other arms repeat as well as the control, chance alone gives a paired difference between two arms an SD of {rep * math.sqrt(2) / math.sqrt(2):.2f} `reward_pct` on 2 seeds and {rep * math.sqrt(2) / 2:.2f} on 4 seeds. The control difference of the lane
  check ({st.mean(c):+.2f}) is of this size, and the oracle difference ({off:+.2f}) is about {off / rep:.0f} times larger.
* **That assumption is untested.** Only the control was repeated on one lane, with six pairs. The L1 change on seed 7100 ({moved('L1', RW)[0]:+.2f}) suggests that arms with a learned model may vary much more.

## Check

`python3 scripts/aggregate_phase1_rerun.py --check` recomputes this file from the result files and compares every line. It also checks each rerun against its old file (config, `arm_kwargs`, parameters, seeds,
role, protocol), its commit, lane and evaluator, recomputes both metrics from the achievement rates, compares the old means with the table in Amendment 1, and tests the statements above. The old reports are not edited.
""")
    return "\n".join(out)


def files():
    bad = []
    here = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(EXP, "results", "RERUN", "*__s*.json"))}
    bad += [f"file set differs: {x}" for x in here ^ {f"{a}__s{s}" for a, s in NEW}]
    for (a, s), x in NEW.items():
        old, q, p, name = OLD[a, s], x["per_seed"][0], x["provenance"], f"{a}__s{s}.json"
        with open(os.path.join(EXP, "results", "RERUN", name), "rb") as h:
            sha = hashlib.sha256(h.read()).hexdigest()
        same = ("arm", "arm_key", "arm_kwargs", "params_total", "params_deployed", "protocol", "role", "gate_id", "env_steps_total", "env_steps_auxiliary", "seeds", "episode_limit", "observation")
        tests = {
            "schema": validate(x) == [],
            **{f"{k} as in the old file": x[k] == old[k] for k in same},
            "config as in the old file": all(x["config"].get(k) == v for k, v in old["config"].items()),
            "seeds": (q["seed"], q["test_seed"]) == (s, old["per_seed"][0]["test_seed"]),
            "steps": x["env_steps_total"] == STEPS,
            "no gate": x["gate_id"] is None and x["gate_eligible"] is False,
            "oracle label": ("oracle" in x["protocol"]) == (a[0] in "OF"),
            "commits": (p["git_commit"], p["git_dirty"], x["evaluator_commit"]) == (COMMITS[ARMS[a][2]], False, EVALUATOR),
            "lanes": (p["device"], old["provenance"]["device"]) == ("Tesla T4", "NVIDIA GeForce RTX 3060 Ti"),
            "XLA flags": (p["xla_flags"], old["provenance"]["xla_flags"]) == ("", "" if a in ("C0", "L1", "O1", "O2") else "--xla_gpu_autotune_level=0"),
            "LFS id": lfs_id(name, "RERUN") == sha,
        }
        bad += [f"{name}: {k}" for k, ok in tests.items() if not ok]
    for n, x in [(f"new {k}", x) for k, x in NEW.items()] + [(f"old {k}", x) for k, x in OLD.items()] + [(f"TASK-046 {k}", x) for k, x in T46.items()] + [(f"repeat {l} {s}", b) for l, s, _, b in REPEATS]:
        q = x["per_seed"][0]
        r = q["achievement_rates_pct"]
        if len(r) != 22 or abs(sum(r) / 22 - q[RW]) > 1e-4 or abs(crafter(r) - q[SC]) > 1e-4 or (q["eval_episodes"], q["eval_censored"]) != (256, 0):
            bad.append(f"{n}: metrics do not follow from the rates, or evaluation incomplete")
    cut = lambda x: {k: v for k, v in x["config"].items() if k != "total_steps"}
    for l, s, a, b in REPEATS:
        if (cut(a), a["arm_kwargs"], a["env_steps_total"], a["per_seed"][0]["test_seed"], a["provenance"]["device"]) != (cut(b), b["arm_kwargs"], b["env_steps_total"], b["per_seed"][0]["test_seed"], b["provenance"]["device"]):
            bad.append(f"repeat {l} {s}: not the same recipe, seed and lane")
    with open(os.path.join(EXP, "README.md"), encoding="utf-8") as h:
        listed = re.findall(r"^\| r[12] \| (\w+).*?\]\([^)]*\) \| ([\d.]+) / ([\d.]+) \|", h.read(), re.M)
    if len(listed) != len(ARMS):
        bad.append(f"Amendment 1: {len(listed)} arms read")
    for a, r, c in listed:
        if (r, c) != (f2(st.mean(vals(OLD, a, RW))), f2(st.mean(vals(OLD, a, SC)))):
            bad.append(f"Amendment 1: old means of {a}")
    return bad


def claims():
    """Statements of the fixed text that depend on the data."""
    d = lambda a, b, k=RW: diff(NEW, a, b, k)
    mean = lambda a, b, k=RW: st.mean(d(a, b, k))
    o, c = lane_check()
    far = lambda v: abs(st.mean(v)) > 2 * se(v)
    r1 = [val(T46["r1", s], RW) for s in range(7400, 7404)]
    rep = spread(repeats(RW))
    tests = {
        "horizons": [NEW[a, 7100]["config"]["dyna_kwargs"].get("im_h", 16) for a in ("L2", "L3", "O1", "O2", "F_sim_sim")] == [16, 4, 16, 16, 1],
        "a": all(x < 0 for a in LEARNED for k in (RW, SC) for x in d(a, "C0", k)),
        "b": all(x > 0 for a in ("O1", "O2") for k in (RW, SC) for x in d(a, "C0", k)),
        "c: reward costs more than observation, both seeds": all(max(x, y) < min(z, w) for x, y, z, w in zip(
            d("F_sim_model", "F_sim_sim"), d("F_model_model", "F_model_sim"), d("F_model_sim", "F_sim_sim"), d("F_model_model", "F_sim_model"))),
        "c: learned observation costs nothing with learned rewards": mean("F_model_model", "F_sim_model") > 0,
        "d": all(x < 0 for k in (RW, SC) for x in d("F_sim_modelv3", "C0", k)) and all(x > 0 for x in d("F_sim_modelv3", "F_sim_model")),
        "F_model_sim was above, is not": st.mean(diff(OLD, "F_model_sim", "C0", RW)) > 0 > mean("F_model_sim", "C0") and mean("F_model_sim", "C0", SC) < 0,
        "v2 against v1 was resolved, is not": far(diff(OLD, "L2", "L1", RW)) and not far(d("L2", "L1")),
        "F_sim_sim gain not shown": not far(d("F_sim_sim", "C0")) and mean("F_sim_sim", "C0", SC) < 0,
        "L2 was the best learned arm, L3 is": all(max(LEARNED, key=lambda a: st.mean(vals(r, a, RW))) == b for r, b in ((OLD, "L2"), (NEW, "L3"))),
        "L1 rose on 7100 and 7101": min(moved("L1", RW)[:2]) > 5 > max(map(abs, moved("L1", RW)[2:])),
        "O2 - O1 same sign": mean("O2", "O1") > 0 and st.mean(diff(OLD, "O2", "O1", RW)) > 0,
        "lane reading": reading(o, c) == "not resolved" and st.mean(c) < 0,
        "control within noise, oracle not": abs(st.mean(c)) < 2 * rep < st.mean(o),
        "Kaggle level equals r1": abs(st.mean(vals(NEW, "F_sim_sim", RW)) - st.mean(r1)) < se(r1),
        "O1, O2 not higher on the PC": all(st.mean(moved(a, RW)) > 0 for a in ("O1", "O2")),
        "other F cells higher on the PC, by less": all(0 < -st.mean(moved(a, RW)) < ORACLE_LIMIT for a in CELLS[1:]),
        "E3 is NO-GO": all(st.mean(val(T46[a, s], RW) for s in range(7400, 7404)) < LINE_E3 for a in E3),
        "only seed 7400 repeats exactly": [s for _, s, a, b in REPEATS if val(a, RW) == val(b, RW) and val(a, SC) == val(b, SC)] == [7400],
    }
    return [k for k, ok in tests.items() if not ok]


def main():
    path, text, bad = os.path.join(EXP, "RESULTS_RERUN.md"), report(), []
    if "--check" not in sys.argv[1:]:
        with open(path, "w", encoding="utf-8") as h:
            h.write(text)
    with open(path, encoding="utf-8") as h:
        got = h.read()
    a, b = got.splitlines(), text.splitlines()
    bad += [f"line {i + 1}: {x[:120]!r}, expected {y[:120]!r}" for i, (x, y) in enumerate(zip(a, b)) if x != y]
    bad += [f"{len(a)} lines, {len(b)} expected"] if len(a) != len(b) else []
    print(f"RESULTS_RERUN.md: {len(NUM.findall(got))} numbers in {len(a)} lines compared, {len(bad)} mismatches")
    fbad, cbad = files(), claims()
    print(f"result files: {len(NEW)} reruns against their old files, {len(T46)} of TASK-046, {len(REPEATS)} repeated pairs, {len(fbad)} violations")
    print(f"statements: {len(cbad)} false")
    for x in bad + fbad + cbad:
        print("  MISMATCH", x)
    sys.exit(1 if bad or fbad or cbad else 0)


if __name__ == "__main__":
    main()
