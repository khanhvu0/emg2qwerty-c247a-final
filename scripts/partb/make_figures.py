"""Part (b) figures from the CSVs in results/partb/. Needs matplotlib.

Usage: python -m scripts.partb.make_figures [results_dir]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "batchnorm": ("Baseline (BatchNorm)", "#257de0", "o"),
    "rtn": ("RTN", "#f47230", "s"),
    "acm": ("ACM", "#00b894", "^"),
    "rtn_acm": ("RTN + ACM", "#f2a600", "D"),
    "rtn_acm_rsg": ("RTN + ACM + RSG", "#ee7fac", "v"),
}
SPLIT_LABEL = {"train": "train", "val": "VAL", "test": "TEST"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": TEXT,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "savefig.dpi": 200,
    }
)


def read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def runs_in(rows: list[dict]) -> list[str]:
    present = {r["run"] for r in rows}
    return [r for r in STYLE if r in present]


def val_curves(results: Path, out: Path) -> None:
    rows = read(results / "curves.csv")
    ends = []
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.1, 1]})
    for run in runs_in(rows):
        name, color, marker = STYLE[run]
        pts = [(int(r["epoch"]), float(r["val_CER"])) for r in rows if r["run"] == run]
        xs, ys = zip(*pts)
        for ax in (full, zoom):
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=4, markevery=5, label=name)
        ends.append((ys[-1], name))
    placed = []
    for y, name in sorted(ends):
        y_text = max([y] + [p + 0.75 for p in placed[-1:]])
        placed.append(y_text)
        zoom.annotate(f"{y:.1f} {name}", xy=(39, y), xytext=(41.5, y_text), fontsize=8.5,
                      color=TEXT, va="center", arrowprops={"arrowstyle": "-", "color": GRID})
    full.axvspan(0, 9.5, color="#f3f3f3", lw=0, zorder=0)
    full.text(4.75, 103, "LR warm-up", ha="center", fontsize=9, color=TEXT2)
    full.set_ylim(0, 110)
    full.text(0.3, 60, "epoch 0 off scale\n(>1000%, mostly\ninsertions)", fontsize=8, color=TEXT2)
    full.set_title("All 40 epochs", loc="left", fontsize=11)
    zoom.set_xlim(24.5, 52)
    zoom.set_xticks(range(25, 40, 5))
    zoom.set_ylim(20, 34)
    zoom.set_title("Epochs 25 to 39", loc="left", fontsize=11)
    for ax in (full, zoom):
        ax.set_xlabel("Epoch")
    full.set_ylabel("Val CER (%)")
    full.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_val_curves.png")
    plt.close(fig)


def final_cer(results: Path, out: Path) -> None:
    rows = read(results / "final.csv")
    runs = runs_in(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        for i, run in enumerate(runs):
            name, color, _ = STYLE[run]
            cer = next(float(r["CER"]) for r in rows if r["run"] == run and r["split"] == split)
            ax.bar(i, cer, width=0.6, color=color)
            ax.text(i, cer + 0.3, f"{cer:.2f}", ha="center", fontsize=9.5, color=TEXT)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([STYLE[r][0].replace(" + ", "\n+ ").replace(" (", "\n(") for r in runs], fontsize=9)
        ax.set_title(f"{split} CER (%)", loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, max(float(r["CER"]) for r in rows) * 1.15)
    fig.tight_layout()
    fig.savefig(out / "fig_final_cer.png")
    plt.close(fig)


def session_drift(results: Path, out: Path) -> None:
    rows = sorted(read(results / "session_drift.csv"), key=lambda r: r["session"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    xs = range(len(rows))
    for key, run, label in (("offset_batchnorm", "batchnorm", "Global normalization (what BatchNorm sees)"),
                            ("offset_rtn", "rtn", "After RTN")):
        _, color, marker = STYLE[run]
        ax.plot(xs, [float(r[key]) for r in rows], color=color, lw=0, marker=marker, ms=8,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
    for i, r in enumerate(rows):
        if r["split"] != "train":
            ax.axvspan(i - 0.4, i + 0.4, color="#f3f3f3", lw=0, zorder=0)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r['date'][5:]}\n{SPLIT_LABEL[r['split']]}" for r in rows], fontsize=8)
    ax.set_ylabel("Offset from train mean\n(RMS, train-std units)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.3), fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_session_drift.png")
    plt.close(fig)


def electrode_dropout(results: Path, out: Path) -> None:
    rows = read(results / "electrode_dropout.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for run in runs_in(rows):
        name, color, marker = STYLE[run]
        by_k = defaultdict(list)
        for r in rows:
            if r["run"] == run:
                by_k[int(r["k"])].append(float(r["CER"]))
        ks = sorted(by_k)
        means = [sum(by_k[k]) / len(by_k[k]) for k in ks]
        lo = [m - min(by_k[k]) for k, m in zip(ks, means)]
        hi = [max(by_k[k]) - m for k, m in zip(ks, means)]
        ax.errorbar(ks, means, yerr=[lo, hi], color=color, lw=2, marker=marker, ms=6,
                    capsize=3, label=name)
        ax.annotate(f"{means[-1]:.1f}", xy=(ks[-1], means[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xticks([0, 2, 4, 8])
    ax.set_xlim(-0.5, 9.2)
    ax.set_xlabel("Electrodes zeroed at test time (of 32)")
    ax.set_ylabel("Test CER (%)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_electrode_dropout.png")
    plt.close(fig)


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results" / "partb"
    for make, needs in ((val_curves, "curves.csv"), (final_cer, "final.csv"),
                        (session_drift, "session_drift.csv"), (electrode_dropout, "electrode_dropout.csv")):
        if (results / needs).exists():
            make(results, results)
            print(f"{make.__name__}: ok")


if __name__ == "__main__":
    main()
