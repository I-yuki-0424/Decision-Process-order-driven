#!/usr/bin/env python3
"""Tables of the Phase 5 G5.2 screening (TASK-20261230-052), standard library only.

    python3 docs/experiments/2026-12-30_phase5_g52_screening/report.py               # every table of RESULTS.md
    python3 docs/experiments/2026-12-30_phase5_g52_screening/report.py --self-check  # label functions only

Reads results/<arm>__s<seed>.json. Arms, seeds, field names and label rules: README.md sections 1 to 8.
Differences are paired by seed; SD with n - 1; SE = SD / sqrt(n); every comparison uses unrounded values.
Written before any run of the task. It stops on a missing, extra, unreadable or defective file.
"""
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

N_SEEDS = 10  # 8 only after a dated amendment of README.md (section 10)

HERE = Path(__file__).resolve().parent
SEEDS = range(8100, 8100 + N_SEEDS)
EVAL_OFFSET = 382
ARMS = ("P0", "R2", "L2", "R4", "L4")
RL = ARMS[1:]
KS = (2, 4)
METRICS = ("reward_pct", "score_pct")
ARM_NAMES = {"P0": "gru256+ln+skip+tp1", "R2": "gru256+ln+skip+tp1+commit2chk_rand", "L2": "gru256+ln+skip+tp1+commit2chk_learned",
             "R4": "gru256+ln+skip+tp1+commit4chk_rand", "L4": "gru256+ln+skip+tp1+commit4chk_learned"}
PARAMS = {"P0": (1254358, 879763), "R2": (1368297, 993702), "L2": (1368297, 993702),
          "R4": (1383785, 1009190), "L4": (1383785, 1009190)}
ENV_STEPS, EVAL_EPISODES, PHASE = 999424, 256, 5
PROTOCOL = "diag-phase5-g52-screening"
HELP_SMALL, F_GAP, MARGIN, GATE_D = 2.0, 0.02, -2.0, -0.58  # README.md section 2
SIZE_LIMIT = {2: 0.90, 4: 0.75}  # README.md section 3.4
ACH = ("collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink", "make_wood_pickaxe", "make_wood_sword",
       "place_plant", "defeat_zombie", "collect_stone", "place_stone", "eat_plant", "defeat_skeleton", "make_stone_pickaxe",
       "make_stone_sword", "wake_up", "place_furnace", "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe",
       "make_iron_sword")

TOP_FIELDS = ("phase", "gate_id", "gate_eligible", "protocol", "arm", "git_commit", "env_steps_total", "params_total",
              "params_deployed", "per_seed")
ROW_FIELDS = ("seed", "test_seed", "reward_pct", "score_pct", "eval_episodes", "eval_censored", "eval_mean_length",
              "achievement_rates_pct", "train_diag", "train_seconds", "wall_seconds")
COMMIT_FIELDS = ("commit_f", "decisions_per_env_step", "acting_macs_rel", "train_commit_f", "train_decisions_left_out",
                 "train_commit_f_post", "train_thr_f", "train_coin_share", "chk_threshold", "chk_threshold_curve",
                 "chk_labels_total", "chk_cut_share", "chk_loss_curve", "chk_grad_norm_curve", "head_entropy_curve",
                 "eval_harm_rank_corr", "eval_harm_pred_mean", "eval_harm_actual_mean", "eval_harm_commits", "eval_accept0")
ACCEPT0_FIELDS = ("reward_pct", "score_pct", "achievement_rates_pct", "eval_mean_length", "eval_censored", "commit_f")


# ---------------------------------------------------------------- readings (README.md section 2)

def stats(x):
    sd = stdev(x)
    return mean(x), sd, sd / math.sqrt(len(x))


def help_label(w, f_r, f_l):
    """Reading 1. w = L - R per seed; f_r, f_l = mean commit_f of R and of L."""
    m, _, se = stats(w)
    unmatched = f_r - f_l > F_GAP
    out = []
    if m - 2 * se > 0 and not unmatched:  # HELPS does not count when f is not matched
        out.append("HELPS")
    if m + 2 * se < HELP_SMALL:
        out.append("TOO SMALL")
    if not out and not m - 2 * se > 0:
        out.append("UNRESOLVED")
    if unmatched:
        out.insert(0, "f not matched")
    return ", ".join(out)


def margin_label(d):
    """Reading 2. d = L - P0 per seed."""
    m, _, se = stats(d)
    return "INSIDE" if m - 2 * se > MARGIN else "OUTSIDE" if m + 2 * se < MARGIN else "UNRESOLVED"


def gate_label(d):
    """Reading 3. d = L - P0 per seed."""
    m, _, se = stats(d)
    return "NOT JUSTIFIED" if m + 2 * se < GATE_D else "POSSIBLE"


def share(w, loss):
    """Reading 4. w = L - R, loss = P0 - R. None (not defined) where the loss is not positive."""
    return mean(w) / mean(loss) if mean(loss) > 0 else None


def self_check():
    def flat(v):  # ten equal differences: SE = 0, so mean -+ 2 SE is exactly v
        return [v] * 10

    def wide(m, h=1.0):  # mean m, SE = h / 3
        return [m - h] * 5 + [m + h] * 5

    eps = 1e-9
    assert math.isclose(stats(wide(0.0))[2], 1.0 / 3)
    same = (0.52, 0.52)
    for w, label in ((flat(0.0), "TOO SMALL"), (flat(eps), "HELPS, TOO SMALL"), (flat(-eps), "TOO SMALL"),
                     (flat(1.0), "HELPS, TOO SMALL"), (flat(2.0 - eps), "HELPS, TOO SMALL"), (flat(2.0), "HELPS"),
                     (flat(2.0 + eps), "HELPS"), (wide(0.67), "HELPS, TOO SMALL"), (wide(0.66), "TOO SMALL"),
                     (wide(1.33), "HELPS, TOO SMALL"), (wide(1.34), "HELPS"), (wide(0.5, 3.0), "UNRESOLVED"),
                     (wide(1.9, 3.0), "UNRESOLVED"), (wide(2.1, 3.0), "HELPS")):
        assert help_label(w, *same) == label, (w, help_label(w, *same), label)
    # f flag: L more than 0.02 below R. Here R = 0.02 and L = 0 give a gap of exactly the threshold.
    for w, f_r, f_l, label in ((flat(3.0), 0.02, 0.0, "HELPS"), (flat(3.0), 0.02 + eps, 0.0, "f not matched"),
                               (flat(3.0), 0.02 - eps, 0.0, "HELPS"), (flat(3.0), 0.0, 0.5, "HELPS"),
                               (flat(1.0), 0.55, 0.50, "f not matched, TOO SMALL"),
                               (flat(-1.0), 0.55, 0.50, "f not matched, TOO SMALL"),
                               (wide(0.5, 3.0), 0.55, 0.50, "f not matched, UNRESOLVED")):
        assert help_label(w, f_r, f_l) == label, (w, f_r, f_l, help_label(w, f_r, f_l), label)
    for d, label in ((flat(MARGIN), "UNRESOLVED"), (flat(MARGIN + eps), "INSIDE"), (flat(MARGIN - eps), "OUTSIDE"),
                     (wide(-1.34), "UNRESOLVED"), (wide(-1.33), "INSIDE"), (wide(-2.66), "UNRESOLVED"), (wide(-2.67), "OUTSIDE")):
        assert margin_label(d) == label, (d, margin_label(d), label)
    for d, label in ((flat(GATE_D), "POSSIBLE"), (flat(GATE_D + eps), "POSSIBLE"), (flat(GATE_D - eps), "NOT JUSTIFIED"),
                     (wide(-1.24), "POSSIBLE"), (wide(-1.25), "NOT JUSTIFIED")):
        assert gate_label(d) == label, (d, gate_label(d), label)
    assert margin_label(flat(-1.0)) == "INSIDE" and gate_label(flat(-1.0)) == "NOT JUSTIFIED"  # both can hold
    assert share(flat(1.0), flat(4.0)) == 0.25
    assert share(flat(1.0), flat(0.0)) is None and share(flat(1.0), flat(-eps)) is None
    print("self-check passed")


# ---------------------------------------------------------------- files

def check(ok, name, what):
    if not ok:
        sys.exit(f"STOP: {name}: {what}")


def load():
    folder = HERE / "results"
    names = {f"{a}__s{s}.json": (a, s) for a in ARMS for s in SEEDS}
    found = {p.name for p in folder.iterdir() if p.name not in ("SMOKE", "SMOKE2")} if folder.is_dir() else set()
    missing, extra = sorted(set(names) - found), sorted(found - set(names))
    if missing:
        sys.exit(f"STOP: missing {len(missing)} of {len(names)} result files in {folder}: {', '.join(missing[:5])}"
                 + (" ..." if len(missing) > 5 else ""))
    if extra:
        sys.exit(f"STOP: extra files in {folder}: {', '.join(extra)}")

    runs, commits = {}, set()
    for name, (arm, seed) in names.items():
        try:
            r = json.loads((folder / name).read_text(encoding="utf-8"))
            row, = r["per_seed"]
            lost = [k for k in TOP_FIELDS if k not in r] + [k for k in ROW_FIELDS if k not in row]
            if arm != "P0":
                lost += [k for k in COMMIT_FIELDS if k not in row]
                lost += [f"eval_accept0.{k}" for k in ACCEPT0_FIELDS if k not in (row.get("eval_accept0") or {})]
        except (OSError, ValueError, KeyError, TypeError) as e:
            sys.exit(f"STOP: {name}: unreadable ({type(e).__name__}: {e})")
        check(not lost, name, f"unreadable, fields missing: {', '.join(lost)}")
        check(r["env_steps_total"] == ENV_STEPS, name, f"env_steps_total {r['env_steps_total']}, not {ENV_STEPS}")
        check(r["gate_id"] is None, name, f"gate_id {r['gate_id']!r} is not null")
        check(r["gate_eligible"] is False, name, "gate_eligible is not false")
        check(r["phase"] == PHASE, name, f"phase {r['phase']!r}, not {PHASE}")
        check(r["protocol"] == PROTOCOL, name, f"protocol {r['protocol']!r}, not {PROTOCOL}")
        check(r["arm"] == ARM_NAMES[arm], name, f"arm {r['arm']!r}, not {ARM_NAMES[arm]}")
        check((r["params_total"], r["params_deployed"]) == PARAMS[arm], name, "parameter counts differ from README section 1")
        check((row["seed"], row["test_seed"]) == (seed, seed + EVAL_OFFSET), name, "seed or test_seed differs from the file name")
        check(row["eval_episodes"] == EVAL_EPISODES, name, f"eval_episodes is not {EVAL_EPISODES}")
        check(arm == "P0" or row["eval_accept0"]["commit_f"] == 0, name, "eval_accept0.commit_f is not 0 (defect)")
        commits.add(r["git_commit"])
        runs[arm, seed] = row
    check(len(commits) == 1, "results", f"more than one git commit: {', '.join(sorted(map(str, commits)))}")
    return runs, commits.pop()


# ---------------------------------------------------------------- tables

def table(title, head, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def num(v, spec=".2f"):
    return "null" if v is None else format(v, spec)


def summary(x, spec=".4f"):
    """mean, SD, SE, range over seeds; null if any seed has no value."""
    if any(v is None for v in x):
        n = sum(v is None for v in x)
        return (f"null in {n} of {len(x)}", "null", "null", "null")
    m, sd, se = stats(x)
    return (format(m, spec), format(sd, spec), format(se, spec), f"{format(min(x), spec)} to {format(max(x), spec)}")


def diff_cells(x):
    m, sd, se = stats(x)
    return (len(x), f"{m:+.3f}", f"{sd:.3f}", f"{se:.3f}", f"{m - 2 * se:+.3f}", f"{m + 2 * se:+.3f}")


def main():
    runs, commit = load()
    col = {a: [runs[a, s] for s in SEEDS] for a in ARMS}

    def get(arm, key):
        return [r[key] for r in col[arm]]

    def diff(a, b, key="reward_pct"):
        return [x - y for x, y in zip(get(a, key), get(b, key))]

    print(f"Runs: {len(runs)} ({N_SEEDS} seeds, {SEEDS[0]} to {SEEDS[-1]}), git commit {commit}")
    head = ("n", "mean", "SD", "SE", "mean - 2 SE", "mean + 2 SE")

    rows, notes = [], []
    for k in KS:
        r, l = f"R{k}", f"L{k}"
        w, d = diff(l, r), diff(l, "P0")
        f_r, f_l = mean(get(r, "commit_f")), mean(get(l, "commit_f"))
        over = [f"over the size limit ({a}: {mean(get(a, 'acting_macs_rel')):.4f} > {SIZE_LIMIT[k]:.2f})"
                for a in (r, l) if mean(get(a, "acting_macs_rel")) > SIZE_LIMIT[k]]
        size = "; ".join(over) if over else "-"
        rows.append((k, "1. Does the check help?", "w = L - R", *diff_cells(w), f"**{help_label(w, f_r, f_l)}**", size))
        rows.append((k, "2. Is the 2.0-point margin in reach?", "d = L - P0", *diff_cells(d), f"**{margin_label(d)}**", size))
        rows.append((k, "3. Would a gate be worth running?", "d = L - P0", *diff_cells(d), f"**{gate_label(d)}**", size))
        rows.append((k, "(no label)", "R - P0", *diff_cells(diff(r, "P0")), "-", size))
        notes.append(f"k = {k}: mean commit_f, evaluation: R {f_r:.4f}, L {f_l:.4f}, R - L {f_r - f_l:+.4f} (limit {F_GAP}).")
    table("T1. Registered readings (reward_pct)", ("k", "question", "difference", *head, "label", "size"), rows)
    print("\n" + "\n".join(notes))

    for i, m in enumerate(METRICS):
        pairs = [(a, "P0") for a in RL] + [(f"L{k}", f"R{k}") for k in KS]
        cols = [get(a, m) for a in ARMS] + [diff(a, b, m) for a, b in pairs]
        signed = [False] * len(ARMS) + [True] * len(pairs)
        rows = [[s] + [f"{c[j]:+.2f}" if sg else f"{c[j]:.2f}" for c, sg in zip(cols, signed)] for j, s in enumerate(SEEDS)]
        st = [stats(c) for c in cols]
        for j, name in enumerate(("mean", "SD", "SE")):
            rows.append([f"**{name}**"] + [f"{v[j]:+.2f}" if sg and j == 0 else f"{v[j]:.2f}" for v, sg in zip(st, signed)])
        table(f"T{i + 2}. {m} per seed" + (" (decides nothing)" if m == "score_pct" else ""),
              ["seed", *ARMS] + [f"{a} - {b}" for a, b in pairs], rows)

    rows, per_seed = [], {}
    for k in KS:
        w, loss = diff(f"L{k}", f"R{k}"), diff("P0", f"R{k}")
        per_seed[k] = [a / b if b > 0 else None for a, b in zip(w, loss)]
        v = share(w, loss)
        rows.append((k, f"{mean(w):+.3f}", f"{mean(loss):+.3f}", "not defined" if v is None else f"{v:.3f}"))
    table("T4. Reading 4, share won back = mean(w) / mean(P0 - R) (descriptive)", ("k", "mean w", "mean P0 - R", "share"), rows)
    print()
    print("| seed | " + " | ".join(f"k = {k}" for k in KS) + " |\n|---|" + "---|" * len(KS))
    for j, s in enumerate(SEEDS):
        print(f"| {s} | " + " | ".join("not defined" if per_seed[k][j] is None else f"{per_seed[k][j]:.3f}" for k in KS) + " |")

    quantities = (("commit_f", "f, evaluation"), ("train_commit_f", "f, training, all updates"),
                  ("train_commit_f_post", "f, training, updates 13 on"), ("train_thr_f", "f from threshold decisions, updates 13 on"),
                  ("train_coin_share", "coin decisions / decisions, updates 13 on"),
                  ("decisions_per_env_step", "decisions per env step (P0 = 1)"),
                  ("acting_macs_rel", "acting work per env step / P0"), ("train_decisions_left_out", "training decisions left out"))
    table("T5. Commit statistics", ("arm", "quantity", "mean", "SD", "SE", "range"),
          [(a, name, *summary(get(a, key))) for a in RL for key, name in quantities])

    rows = []
    for a in RL:
        zero = {m: [r["eval_accept0"][m] for r in col[a]] for m in METRICS}
        for m in METRICS:
            for name, x, sg in (("value", zero[m], ""),
                                ("minus P0", [v - p for v, p in zip(zero[m], get("P0", m))], "+"),
                                ("minus own normal evaluation", [v - p for v, p in zip(zero[m], get(a, m))], "+")):
                mu, sd, se = stats(x)
                rows.append((a, m, name, format(mu, sg + ".2f"), f"{sd:.2f}", f"{se:.2f}", f"{mu - 2 * se:{sg}.2f} to {mu + 2 * se:{sg}.2f}"))
    table("T6. Diagnostic (a): second evaluation with acceptance 0 (changes no label)",
          ("arm", "metric", "quantity", "mean", "SD", "SE", "mean -+ 2 SE"), rows)

    keys = (("eval_harm_rank_corr", "rank correlation of predicted and actual harm"), ("eval_harm_pred_mean", "predicted harm, mean"),
            ("eval_harm_actual_mean", "actual harm, mean"), ("eval_harm_commits", "accepted complete commits"))
    table("T7. Diagnostic (b): quality of the check (changes no label)", ("arm", "quantity", "mean", "SD", "SE", "range"),
          [(a, name, *summary(get(a, key))) for a in RL for key, name in keys])
    rows = []
    for k in KS:
        r, l = get(f"R{k}", "eval_harm_actual_mean"), get(f"L{k}", "eval_harm_actual_mean")
        x = [None if a is None or b is None else b - a for a, b in zip(r, l)]
        rows.append((k, *summary(x)))
    table("T7b. Mean actual harm of accepted commits, L - R, paired by seed", ("k", "mean", "SD", "SE", "range"), rows)
    print("\nThe rank correlation of R is the reading: R's commits were not selected by the check. L's is computed on commits the "
          "check selected and is not compared with R's. The two agents have different heads, so L - R is not due to selection alone.")

    rows = []
    for a in ARMS:
        w, t = get(a, "wall_seconds"), get(a, "train_seconds")
        rows.append((a, f"{PARAMS[a][0]:,}", f"{PARAMS[a][1]:,}", f"{mean(w) / 3600:.3f}", f"{min(w) / 3600:.3f} to {max(w) / 3600:.3f}",
                     f"{sum(w) / 3600:.2f}", f"{mean(t):.0f}", f"{mean(ENV_STEPS / x for x in t):,.0f}",
                     f"{mean(w) / mean(get('P0', 'wall_seconds')):.2f}"))
    table("T8. Size and time", ("arm", "params_total", "params_deployed", "GPU-h per run", "range", "GPU-h, all runs",
                                "train_seconds", "env steps per s", "wall / P0"), rows)
    for a in ARMS:
        for s in SEEDS:
            print(f"- {a} seed {s}: {runs[a, s]['wall_seconds'] / 3600:.3f} GPU-h")
    print(f"\nGPU-hours of all {len(runs)} runs: {sum(r['wall_seconds'] for r in runs.values()) / 3600:.2f}")

    def bins(arm, get_curve):
        """Mean over seeds of the last bin and of the mean of the non-null bins."""
        curves = [get_curve(r) for r in col[arm]]
        if any(c is None for c in curves):
            return "null", "null"
        last = [c[-1] for c in curves]
        means = [mean(v for v in c if v is not None) if any(v is not None for v in c) else None for c in curves]
        return tuple("null" if any(v is None for v in x) else f"{mean(x):.4f}" for x in (last, means))

    curves = [(k, lambda r, k=k: r["train_diag"][k]) for k in ("entropy", "value_loss", "approx_kl", "clip_frac", "grad_norm")]
    commit_curves = [(k, lambda r, k=k: r[k]) for k in ("head_entropy_curve", "chk_loss_curve", "chk_grad_norm_curve",
                                                       "chk_threshold_curve")]
    table("T9. Training diagnostics, mean over seeds", ("arm", "quantity", "last of 10 bins", "mean of the bins"),
          [(a, name, *bins(a, f)) for a in ARMS for name, f in curves + (commit_curves if a != "P0" else [])])
    rows = []
    for a in RL:
        for key in ("chk_threshold", "chk_labels_total", "chk_cut_share"):
            rows.append((a, key, *summary(get(a, key))))
    table("T9b. The check in training (R computes theta and does not use it)", ("arm", "quantity", "mean", "SD", "SE", "range"), rows)
    table("T9c. Evaluation episodes", ("arm", "episode length", "censored"),
          [(a, f"{mean(get(a, 'eval_mean_length')):.1f}", sum(get(a, "eval_censored"))) for a in ARMS])

    pairs = [(a, "P0") for a in RL] + [(f"L{k}", f"R{k}") for k in KS]
    rows = []
    for i, name in enumerate(ACH):
        v = {a: mean(x[i] for x in get(a, "achievement_rates_pct")) for a in ARMS}
        rows.append((name, *(f"{v[a]:.2f}" for a in ARMS), *(f"{v[a] - v[b]:+.2f}" for a, b in pairs)))
    table("T10. POST HOC, not registered: achievement rates, %, mean over seeds",
          ["achievement", *ARMS] + [f"{a} - {b}" for a, b in pairs], rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--self-check"]:
        self_check()
    elif not args:
        main()
    else:
        sys.exit("usage: report.py [--self-check]")
