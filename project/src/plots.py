"""The project's plots, drawn from the tables of `results.py` and `model.py`. Each function returns its figure.

    benchmark(results.benchmark())
    wrong_labels(results.wrong_labels())
    scarce_labels(results.scarce_labels())
    architecture_changes(results.architecture_changes())
    rare_type_f1({run: model.rare_type_scores(...)})
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

METHODS = {"Rarebit": ("#2a78d6", "o"), "scANVI": ("#eb6834", "s"), "CellTypist": ("#1baf7a", "^")}
GROUPS = {"titration": ("#8c9ced", "^"), "CITE-seq": ("#47cdb1", "s"), "natural": ("#6757cc", "o")}
INK, SHADE, GRID = "#192344", "#f1efe8", "#e6e5e1"


def _style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _method_legend(ax, **kwargs):
    ax.legend(handles=[plt.Line2D([], [], color=c, marker=m, lw=0, label=name) for name, (c, m) in METHODS.items()],
              frameon=False, fontsize=8, **kwargs)


def benchmark(table):
    """Macro-F1 of the three methods per benchmark row (shaded: rare-type F1 and wrong-label rows)."""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    n_confirmation = int((table.group == "confirmation").sum())
    y = np.array([len(table) - i + (0.6 if i < n_confirmation else 0) for i in range(len(table))])
    for yi, row in zip(y, table.index):
        if "rare-type" in row or "wrong" in row or "similar" in row:
            ax.axhspan(yi - 0.45, yi + 0.45, color=SHADE, lw=0)
    for method, (color, marker) in METHODS.items():
        ax.scatter(table[method], y, color=color, marker=marker, s=46, edgecolor="white", lw=0.6, zorder=3,
                   label=method)
    ax.set_yticks(y, table.index, fontsize=9)
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(y.min() - 0.6, y.max() + 1.0)
    ax.text(0.601, y[0] + 0.55, "10 CONFIRMATION SETS (held out from development)", fontsize=8, color="#5c647c")
    ax.text(0.601, y[n_confirmation] + 0.55, "DEVELOPMENT SETS", fontsize=8, color="#5c647c")
    ax.set_xlabel("macro-F1 on held-out subjects")
    ax.set_title("Benchmark (shaded: rare types, and 20% wrong labels)", loc="left", fontsize=11)
    _style(ax, "x")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    return fig


def wrong_labels(results):
    """Experiment 1: HSPC calls in 1B against the true HSPC, and macro-F1 from clean to 20% wrong labels."""
    hspc, macro = results["hspc_calls"], results["macro_f1"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(hspc))
    for k, (column, alpha) in enumerate([("clean labels", 0.35), ("draw 1", 1.0), ("draw 2", 1.0)]):
        a.bar(x + (k - 1) * 0.26, hspc[column], 0.24, color=[METHODS[m][0] for m in hspc.index], alpha=alpha)
        for xi, v in zip(x + (k - 1) * 0.26, hspc[column]):
            a.text(xi, v + 8, str(v), ha="center", fontsize=8)
    a.axhline(hspc.attrs["true HSPC"], color=INK, lw=1, ls="--")
    a.set_xticks(x, list(hspc.index))
    a.set_ylabel("HSPC calls")
    a.set_title(f"HSPC calls; dashed: {hspc.attrs['true HSPC']} true HSPC\n"
                "(light: clean labels; solid: wrong-label draws 1 and 2)", loc="left", fontsize=10)
    _style(a)
    groups = macro.columns.get_level_values(0).unique()
    for gi, group in enumerate(groups):
        part = macro[group]
        for j, method in enumerate(part.index):
            color, marker = METHODS[method]
            yy = gi * 4 + j
            b.plot([part.loc[method].iloc[0], part.loc[method].iloc[1:].min()], [yy, yy], color=color, lw=1, alpha=0.5)
            b.scatter(part.loc[method].iloc[0], yy, facecolor="white", edgecolor=color, marker=marker, s=40, zorder=3)
            b.scatter(part.loc[method].iloc[1:], [yy] * (part.shape[1] - 1), color=color, marker=marker, s=40, zorder=3)
    b.set_yticks([gi * 4 + 1 for gi in range(len(groups))], groups, fontsize=9)
    b.invert_yaxis()
    b.set_xlim(0.5, 0.95)
    b.set_xlabel("macro-F1 (open: clean labels; filled: 20% wrong labels)")
    b.set_title("Macro-F1 over all types: clean to 20% wrong labels", loc="left", fontsize=10)
    _style(b, "x")
    _method_legend(b, loc="upper left")
    fig.tight_layout()
    return fig


def scarce_labels(results):
    """Experiment 2: recall of a simulated type as its labels are cut (2A), and the rare blood types' F1 and recall and
    the macro-F1 over all types as their labels are cut (2B). Shaded, with *: levels outside the preset rule."""
    recall, share = results["recall_2a"], results["recall_2a"].attrs["share of a subject's cells"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})

    def outside(ax, table):
        for i, level in enumerate(table.index):
            if level in table.attrs.get("outside the rule", []):
                ax.axvspan(i - 0.4, i + 0.4, color=SHADE, lw=0)

    ax = axes[0]
    outside(ax, recall)
    for method, (color, marker) in METHODS.items():
        ax.plot(range(len(recall)), recall[method], color=color, marker=marker, lw=2, ms=6, label=method)
    by_seed = results["recall_2a_by_seed"].reset_index()
    for method, (color, marker) in METHODS.items():
        ax.scatter(by_seed["labels per subject"].map({v: i for i, v in enumerate(recall.index)}), by_seed[method],
                   color=color, marker=marker, s=14, alpha=0.45, zorder=3)
    ax.set_xticks(range(len(recall)), [f"{n}\n({share[n]:g}%)" + ("*" if n in recall.attrs["outside the rule"] else "")
                                       for n in recall.index])
    ax.set_xlabel("labeled cells per training subject (share of its 3,000)")
    ax.set_ylabel("recall")
    ax.set_title("2A: simulated type (lines: mean of 2 seeds)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    for ax, table, title in [(axes[1], results["rare_f1_2b"], "2B: rare-type F1 (HSPC, pDC, plasmablasts)"),
                             (axes[2], results["recall_2b"], "2B: rare-type recall"),
                             (axes[3], results["macro_f1_2b"], "2B: macro-F1, all 31 types")]:
        outside(ax, table)
        for method, (color, marker) in METHODS.items():
            ax.plot(range(len(table)), table[method], color=color, marker=marker, lw=2, ms=6)
        ax.set_xticks(range(len(table)),
                      [n + ("*" if n in table.attrs["outside the rule"] else "") for n in table.index])
        ax.set_xlabel("labels per donor")
        ax.set_title(title, loc="left", fontsize=10)
        _style(ax)
    axes[1].set_ylabel("mean over the three types")
    fig.tight_layout()
    return fig


def architecture_changes(table):
    """Experiment 3: each change's recall gain by data group, its rule gain across the seed sets, and the bar."""
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for i, (label, r) in enumerate(table.iterrows()):
        y = -i
        for group, (color, marker) in GROUPS.items():
            ax.scatter(r[group], y + 0.18, color=color, marker=marker, s=50, zorder=3, label=group if i == 0 else None)
        ax.plot([r["lowest seed set"], r["highest seed set"]], [y - 0.18, y - 0.18], color=INK, lw=1.5)
        ax.scatter(r["rule gain"], y - 0.18, color=INK, marker="D", s=50, zorder=3,
                   label="rule gain" if i == 0 else None)
        ax.text(0.071, y, f"{r['rule gain']:+.3f}", va="center", fontsize=9)
    bar = float(table.bar.iloc[0])
    ax.axvline(0, color="#9aa2b8", lw=1)
    ax.axvline(bar, color=INK, lw=1)
    ax.text(bar, 0.55, f"{bar:+.3f} bar", ha="center", fontsize=8)
    ax.text(0.071, 0.55, "rule gain", fontsize=8)
    ax.set_yticks([-i for i in range(len(table))], [f"{c} ({table.loc[c, 'experiment']})" for c in table.index])
    ax.set_xlim(-0.02, 0.078)
    ax.set_ylim(-len(table) + 0.4, 0.8)
    ax.set_xlabel("recall gain over the retrained default")
    ax.set_title("Each marker: a group's mean gain over its sets and 3 seed sets; the line spans the seed sets",
                 loc="left", fontsize=10)
    _style(ax, "x")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4)
    return fig


def rare_type_f1(scores_by_labels):
    """F1 of each rare type for each method on one donor, clean against wrong training labels
    ({labels: model.rare_type_scores(...)})."""
    labels = list(scores_by_labels)
    types = list(dict.fromkeys(next(iter(scores_by_labels.values())).type))
    fig, axes = plt.subplots(1, len(types), figsize=(11, 3.2), sharey=True)
    for ax, t in zip(axes, types):
        for method, (color, marker) in METHODS.items():
            f1 = [s[(s.type == t) & (s.method == method)].f1.iloc[0] for s in scores_by_labels.values()]
            ax.plot(range(len(labels)), f1, color=color, marker=marker, ms=7, lw=2, label=method)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.3, len(labels) - 0.7)
        ax.set_title(t)
        _style(ax)
    axes[0].set_ylabel("F1 on the held-out donor")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Rare-type F1 on one held-out donor, clean against 20% wrong training labels", x=0.01, ha="left")
    fig.tight_layout()
    return fig
