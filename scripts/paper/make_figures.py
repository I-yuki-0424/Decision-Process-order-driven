"""Draw the figures of the interim paper: generated/figdata/*.json -> figures/*.pdf (vector, fixed metadata).

Reads nothing but figdata (written by build_numbers.py). Needs matplotlib; the Makefile supplies a container without it.
Colours: the validated categorical slots blue, orange, aqua (at most three series that share a panel); identity is also
carried by marker shape and a legend, reference lines are named with their value.

    python3 scripts/paper/make_figures.py
"""
import datetime
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

PAPER = Path(__file__).resolve().parents[2] / "docs/Latex/phase1_interim"
SERIES = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "D")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
EPOCH = datetime.datetime(2026, 12, 26, tzinfo=datetime.timezone.utc)
STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
         "grid.color": GRID, "grid.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False}


def limit(series, name):
    if len(series) > len(SERIES):
        sys.exit(f"make_figures: {name}: at most {len(SERIES)} series share a panel; split the figure")


def seed_points(data):
    """One panel per metric, one row per arm: seeds as dots, mean and +-2 SE below them, references as named lines."""
    arms = len(data["panels"][0]["series"])
    fig, axes = plt.subplots(1, len(data["panels"]), figsize=(6.3, 0.9 + 0.55 * arms), sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], data["panels"]):
        for i, s in enumerate(panel["series"]):
            ax.plot(s["values"], [i - 0.12] * len(s["values"]), "o", ms=5, mfc=SERIES[0], mec="white", mew=0.8, alpha=0.75)
            ax.errorbar(s["mean"], i + 0.2, xerr=2 * s["se"], fmt="D", ms=4, color=INK, elinewidth=1.4, capsize=2.5)
        refs = sorted(panel["references"], key=lambda r: r["value"])
        for j, r in enumerate(refs):
            ax.axvline(r["value"], color=MUTED, lw=1.1, ls=(0, (6, 4)), zorder=0)
            ax.annotate(f"{r['label']} {r['value']:.2f}", (r["value"], 1), xycoords=("data", "axes fraction"),
                        xytext=(0, 3 + 9 * (j % 2)), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=MUTED)
        ax.set_xlabel(panel["label"])
        ax.grid(axis="x")
        ax.margins(x=0.12)
        ax.tick_params(length=0)
        ax.set_ylim(arms - 0.5, -0.5)
    axes[0][0].set_yticks(range(arms), [s["label"] for s in data["panels"][0]["series"]], color=INK)
    return fig


def curve(data):
    limit(data["series"], data["name"])
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for s, c, m in zip(data["series"], SERIES, MARKERS):
        ax.fill_between(s["x"], [a - b for a, b in zip(s["mean"], s["se"])], [a + b for a, b in zip(s["mean"], s["se"])],
                        color=c, alpha=0.12, lw=0)
        ax.plot(s["x"], s["mean"], color=c, lw=1.6, marker=m, ms=4, mec="white", mew=0.6, label=s["label"])
    ax.set_xlabel(data["x_label"])
    ax.set_ylabel(data["y_label"])
    ax.grid(axis="y")
    ax.tick_params(length=0)
    if len(data["series"]) > 1:
        ax.legend(loc="best")
    return fig


def achievements(data):
    limit(data["series"], data["name"])
    n, k = len(data["labels"]), len(data["series"])
    fig, ax = plt.subplots(figsize=(5.6, 0.7 + 0.19 * n))
    for j, (s, c, m) in enumerate(zip(data["series"], SERIES, MARKERS)):
        y = [i + 0.24 * (j - (k - 1) / 2) for i in range(n)]
        ax.errorbar(s["mean"], y, xerr=[2 * e for e in s["se"]], fmt=m, ms=4.5, color=c, mec="white", mew=0.6, elinewidth=1,
                    label=s["label"])
    ax.set_yticks(range(n), data["labels"], color=INK)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Success rate (%)")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    if k > 1:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=k)
    return fig


def why_scaling(data):
    """Section 4: reward against env steps, one arm at four budgets; the budget is read from the label (500k, 1M)."""
    panel, unit = data["panels"][0], {"k": 1e-3, "M": 1.0}
    x = [float(s["label"][:-1]) * unit[s["label"][-1]] for s in panel["series"]]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for xi, s in zip(x, panel["series"]):
        ax.plot([xi * 0.95] * len(s["values"]), s["values"], "o", ms=4.5, mfc=SERIES[0], mec="white", mew=0.8, alpha=0.75)
    ax.errorbar(x, [s["mean"] for s in panel["series"]], yerr=[2 * s["se"] for s in panel["series"]], fmt="-D", ms=4, color=INK,
                lw=1.2, elinewidth=1.4, capsize=2.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [s["label"] for s in panel["series"]])
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(panel["label"])
    ax.grid(axis="y")
    ax.tick_params(length=0)
    return fig


KINDS = {"seed_points": seed_points, "curve": curve, "achievements": achievements}
OWN = {"WhyScaling": why_scaling}        # figures with a drawing of their own, by name


def main():
    out = PAPER / "figures"
    out.mkdir(exist_ok=True)
    names = set()
    plt.rcParams.update(STYLE)
    plt.rcParams["figure.constrained_layout.use"] = True
    for path in sorted((PAPER / "generated" / "figdata").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        fig = OWN.get(data["name"], KINDS[data["kind"]])(data)
        names.add(data["name"] + ".pdf")
        fig.savefig(out / f"{data['name']}.pdf", bbox_inches="tight", pad_inches=0.03,
                    metadata={"CreationDate": EPOCH, "ModDate": EPOCH, "Creator": None, "Producer": None})
        plt.close(fig)
    for old in out.glob("*.pdf"):
        if old.name not in names:
            old.unlink()
    print(f"make_figures: {len(names)} figures")


if __name__ == "__main__":
    main()
