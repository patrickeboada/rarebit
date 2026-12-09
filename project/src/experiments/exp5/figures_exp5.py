#!/usr/bin/env python3
"""Experiment 5 figure: recall and precision of the three types by method, clean beside noisy. Written after the
scores were read; hashed before use. It draws only the values in describe_exp5.py's describe_types.csv and computes
nothing new.

Rows: recall, precision. Columns: 2B's run with all labels correct, then the two 20%-wrong-label draws.
Each dot is one method's pooled value over the held-out cells of a set (8 donor folds); the call is the most
probable type, before any release step. Method colors and markers are the report figures' (src/figures.py).
Usage: python -I figures_exp5.py --types data/results/exp1B/describe/describe_types.csv --out figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
METHODS = {"Rarebit": ("#2a78d6", "o"), "scANVI": ("#eb6834", "s"), "CellTypist": ("#1baf7a", "^")}
OFFSETS = {"Rarebit": -0.18, "scANVI": 0.0, "CellTypist": 0.18}
RARE = ["HSPC", "pDC", "Plasmablast"]
SETS = [("citeseq_cap1000 (Experiment 3, clean)", "All labels correct\n(Experiment 3's run)"),
        ("citeseq_cap1000_uni20", "20% wrong labels\n(draw 1)"),
        ("citeseq_cap1000_uni20b", "20% wrong labels\n(draw 2)")]
ROWS = [("recall", "Recall", (0.80, 1.008)), ("precision", "Precision", (0.30, 1.02))]

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False, "savefig.dpi": 300,
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(a.types)
    want = {d for d, _ in SETS}
    if set(s.dataset) != want or set(s.method) != set(METHODS) or set(s.type) != set(RARE) or len(s) != 27:
        raise ValueError("describe_types.csv does not hold the expected 3 sets x 3 methods x 3 types")
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.9), sharey="row")
    plotted = []
    for j, (ds, title) in enumerate(SETS):
        for i, (meas, label, ylim) in enumerate(ROWS):
            ax = axes[i, j]
            for m, (color, marker) in METHODS.items():
                v = [float(s[(s.dataset == ds) & (s.method == m) & (s.type == t)][meas].iloc[0]) for t in RARE]
                ax.scatter(np.arange(3) + OFFSETS[m], v, s=46, color=color, marker=marker, edgecolor="white",
                           linewidth=0.8, zorder=3, label=m)
                plotted += [dict(set=ds, measure=meas, method=m, type=t, value=x) for t, x in zip(RARE, v)]
            ax.set_xticks(range(3), RARE)
            ax.set_xlim(-0.5, 2.5)
            ax.set_ylim(*ylim)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(title, fontsize=9, color=INK2)
    axes[0, 0].legend(loc="lower left", fontsize=8, handletextpad=0.3)
    fig.suptitle("Larger CITE-seq set: with 20% wrong labels, Rarebit's precision on the three rare types stayed at "
                 "0.97 or above;\nscANVI's and CellTypist's fell", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"fig_exp5_rare_types.{ext}", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(plotted).to_csv(a.out / "fig_exp5_rare_types_values.csv", index=False)


if __name__ == "__main__":
    main()
