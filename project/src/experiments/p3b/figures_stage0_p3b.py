#!/usr/bin/env python3
"""P3b: the Stage 0 figure, written after Stage 0's tables existed (display only; the
stop rule was decided by stage0_p3b.py). Hashed before use.

usage: figures_stage0_p3b.py STAGE0_DIR OUT_DIR
Reads STAGE0_DIR/stage0_sets.csv and stage0_trust_by_type.csv. Writes stage0_purity.{png,svg,csv}:
- left: on the seven sets with 20% wrong labels, the wrong share (weight on wrongly labeled cells among the weight on
  rare-labeled cells; three-root mean) under R1, R3 and R4; a short dashed line marks half of R1's share, the
  stop rule's purity bar; an arm's dot at or under it meets part (i) on that set;
- right: the mean trust of rare-labeled training cells whose label is right (filled) and wrong (hollow), pooled over
  the set's rare types, final fits, folds, families and roots.
Colors: R1 orange, R3 aqua, R4 violet; trust panel in ink (filled and hollow markers).

Revised after its first use for layout only (plotted values unchanged, the CSV is byte-identical): wider figure,
shorter tick labels, captions on two lines.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"R1": "#eb6834", "R3": "#1baf7a", "R4": "#7c5cd6"}
LABELS = {"R1": "R1 (equal group weights)", "R3": "R3: trust-weighted", "R4": "R4: agreement-filtered"}
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e0", "#8a8983"
NOISY = ["ifnb_uni20", "citeseq_noise20", "ifnb_nbr20", "g2_nb_noise20_s11", "g2_nb_noise20_s12",
         "g2_lnzi_noise20_s11", "g2_lnzi_noise20_s12"]
NAMES = {"ifnb_uni20": "IFNB\nrandom", "citeseq_noise20": "CITE-seq\nrandom", "ifnb_nbr20": "IFNB\nsimilar",
         "g2_nb_noise20_s11": "G2 nb s11\nsimilar", "g2_nb_noise20_s12": "G2 nb s12\nsimilar",
         "g2_lnzi_noise20_s11": "G2 lnzi s11\nsimilar", "g2_lnzi_noise20_s12": "G2 lnzi s12\nsimilar"}


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main(stage0, out):
    stage0, out = Path(stage0), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = pd.read_csv(stage0 / "stage0_sets.csv").set_index(["set", "arm"])
    trust = pd.read_csv(stage0 / "stage0_trust_by_type.csv")
    rows = []
    for s in NOISY:
        r1 = sets.loc[(s, "R1"), "wrong_share"]
        for a in ("R1", "R3", "R4"):
            v = sets.loc[(s, a), "wrong_share"]
            rows.append(dict(set=s, panel="wrong share", series=a, value=v, half_of_r1=r1 / 2,
                             meets_purity=bool(a != "R1" and v <= r1 / 2)))
        t = trust[(trust.set == s) & trust.rare]
        for good, name in ((True, "label right"), (False, "label wrong")):
            u = t[t.label_correct == good]
            rows.append(dict(set=s, panel="mean trust", series=name, value=u.trust_sum.sum() / u.n.sum(),
                             cell_fit_pairs=int(u.n.sum())))
    tab = pd.DataFrame(rows)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.0, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.22))
    offs = {"R1": -0.18, "R3": 0.0, "R4": 0.18}
    for i, s in enumerate(NOISY):
        half = sets.loc[(s, "R1"), "wrong_share"] / 2
        ax.plot([i - 0.05, i + 0.32], [half, half], color=REF, linestyle=(0, (3, 2)), linewidth=1.0, zorder=2)
        for a, off in offs.items():
            v = sets.loc[(s, a), "wrong_share"]
            ax.scatter([i + off], [v], s=34, color=COLORS[a], edgecolor="white", linewidth=1.0, zorder=5)
    ax.axvline(2.5, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xticks(range(len(NOISY)), [NAMES[s] for s in NOISY])
    ax.set_ylim(0, 0.72)
    style(ax, "Wrong share of rare-labeled draws")
    ax.set_title("Purity: share of the draws on rare labels that are wrong", fontsize=10, color=INK, loc="left", pad=30)
    ax.text(0, 1.02, "Dashed: half of R1's share (stop rule, part i). A dot of R3 or R4 at or under it meets the part "
            "on that set;\n5 of the 7 sets were needed. Random: a random other type; similar: a swap to a similar "
            "type.", transform=ax.transAxes, fontsize=7.2, color=INK2, va="bottom")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[a], label=LABELS[a]) for a in offs]
    handles.append(plt.Line2D([], [], color=REF, linestyle=(0, (3, 2)), label="half of R1"))
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4)
    for i, s in enumerate(NOISY):
        right = tab[(tab.set == s) & (tab.series == "label right")].value.iloc[0]
        wrong = tab[(tab.set == s) & (tab.series == "label wrong")].value.iloc[0]
        if np.isfinite(wrong):
            bx.plot([i, i], [wrong, right], color=GRID, linewidth=1.6, zorder=1)
            bx.scatter([i], [wrong], s=34, facecolor="white", edgecolor=INK, linewidth=1.2, zorder=5)
        bx.scatter([i], [right], s=34, color=INK, edgecolor="white", linewidth=1.0, zorder=5)
    bx.axvline(2.5, color=GRID, linewidth=0.8, zorder=0)
    bx.set_xticks(range(len(NOISY)), [NAMES[s] for s in NOISY])
    bx.set_ylim(0, 1)
    style(bx, "Mean trust (in-sample)")
    bx.set_title("Trust of rare-labeled training cells", fontsize=10, color=INK, loc="left", pad=30)
    bx.text(0, 1.02, "Trust: the five default members' mean probability of the cell's training label, on their own "
            "training\ncells (pooled over the set's rare types, final fits, folds, families and seed roots).",
            transform=bx.transAxes, fontsize=7.2, color=INK2, va="bottom")
    h2 = [plt.Line2D([], [], marker="o", linestyle="", color=INK, label="label right"),
          plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK,
                     label="label wrong")]
    bx.legend(handles=h2, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.savefig(out / "stage0_purity.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "stage0_purity.svg", bbox_inches="tight", facecolor="white")
    tab.to_csv(out / "stage0_purity.csv", index=False)
    plt.close(fig)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
