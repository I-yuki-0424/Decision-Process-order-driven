"""Tables of ../DIAGNOSIS.md from the raw JSONs in this directory (standard library): python3 analyse.py"""
import glob
import json
import os
import statistics as S

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = "ABCEO"
runs = [json.load(open(f)) for f in sorted(glob.glob(HERE + "/*__s*.json"))]
F = lambda q, k: k * q / (k * q + 1 - q)
W = range(12, 24)   # rollouts 13-24


def shares(r, n):
    u = r["per_update"]
    return [u["below_" + n][i] / u["decisions"][i] for i in W]


def pooled(rs, n):
    return sum(r["per_update"]["below_" + n][i] for r in rs for i in W) / sum(r["per_update"]["decisions"][i] for r in rs for i in W)


def se(x):
    return S.stdev(x) / len(x) ** 0.5


def replay(r, gain=0.25):
    """The planned rule on the recorded rollouts (open loop: the rollouts themselves do not react). -> (pooled f 13-24, levels)."""
    p, lv, u = r["config"]["commit_accept"], r["levels"], r["per_update"]
    a, levels, num, den = p, [], 0.0, 0.0
    for i in range(1, 24):   # rollout i+1 is the first with a theta in force at i = 1
        x = (a - lv[0]) / (lv[1] - lv[0])
        j = min(int(x), len(lv) - 2)
        b = r["below_at_level"][i]
        below = b[j] + (x - j) * (b[j + 1] - b[j])
        if i in W:
            num, den = num + below, den + u["decisions"][i]
            levels.append(a)
        a = min(max(a + gain * (p - below / u["decisions"][i]), p / 2), 2 * p)
    return F(num / den, r["config"]["commit_k"]), levels


print("commits", {r["git_commit"][:8] for r in runs}, "dirty", {r["provenance"]["git_dirty"] for r in runs})
for r in runs:
    u, p = r["per_update"], r["config"]["commit_accept"]
    print(r["arm"], r["seed"], "O-p max", max(abs(u["below_O"][i] - p * u["decisions"][i]) for i in range(24)), "decisions; a_check max", max(u["a_check"]),
          "thr_A = theta", u["thr_A"][1:] == u["theta_after"][:-1], "mismatch", sum(u["accept_mismatch"]), "train_thr_f", r["train_thr_f"], "f_post", r["train_commit_f_post"], "sec", round(r["train_seconds"]))
groups = [(f"{r['arm']} {r['seed']}", [r]) for r in runs] + [(a + " both", [r for r in runs if r["arm"] == a]) for a in ("L2", "L4")]
print("\n| run | p | " + " | ".join(f"{n}: q / f" for n in NAMES) + " |")
for name, rs in groups:
    k = rs[0]["config"]["commit_k"]
    print(f"| {name} | {rs[0]['config']['commit_accept']:.4f} | " + " | ".join(f"{pooled(rs, n):.4f} / {F(pooled(rs, n), k):.3f}" for n in NAMES) + " |")
print("\nSD of per-rollout q")
for name, rs in groups:
    print(f"| {name} | " + " | ".join(f"{S.stdev([q for r in rs for q in shares(r, n)]):.4f}" for n in NAMES) + " |")
print("\ndifferences in q: mean over rollouts +- SE (SD)")
for name, rs in groups:
    p, cells = rs[0]["config"]["commit_accept"], []
    s = {n: [q for r in rs for q in shares(r, n)] for n in "ABCE"}
    for a, b in (("B", "A"), ("C", "B"), ("E", "C"), ("p", "E"), ("p", "A")):
        d = [(p if a == "p" else s[a][i]) - s[b][i] for i in range(len(s["A"]))]
        cells.append(f"{S.mean(d):+.4f} +- {se(d):.4f} ({S.stdev(d):.4f})")
    print(f"| {name} | " + " | ".join(cells) + " |")
print("\nfeedback replay: f, level range / p; level_for_p / p: median, range, outside [0.5, 2]; f without feedback (level p)")
for r in runs:
    f, lv = replay(r)
    p = r["config"]["commit_accept"]
    need = [r["per_update"]["level_for_p"][i] / p for i in W]
    print(f"| {r['arm']} {r['seed']} | {replay(r, 0.0)[0]:.3f} | {f:.3f} | {min(lv) / p:.2f}-{max(lv) / p:.2f} | {S.median(need):.2f} ({min(need):.2f}-{max(need):.2f}) | {sum(x < .5 or x > 2 for x in need)} |")
