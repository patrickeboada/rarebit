#!/usr/bin/env python3
"""P3: the three figures, adapted from Experiment 2's figures_exp2.py and written
before any P3 result exists.

usage: figures_p3.py RESULTS_DIR OUT_DIR
Reads RESULTS_DIR/scores.csv, per_type.csv and rules.json (written once by score_p3.py score). Writes, for each
figure, a PNG, an SVG and a CSV with the plotted values (the table view):

1. fig1_titration_recall: recall of `Common_A` on held-out subjects by training-label level, for B0*, R1 and R2; one
   dot per simulation seed (41, 42) and seed root (A, B, C), the marker shape giving the simulation seed; a short line
   marks the mean of the six; a thin bar beside the dots spans the range across seed roots (lowest to highest of the
   three root values, each the mean of the two simulation seeds). The 0.1% level is drawn last and labeled "reported
   only": no rule reads it.
2. fig2_rare_recall_gains: rare-type recall gain over B0* by group (T, P, N) and Delta, for R1 and R2; one dot per
   seed root; a short line marks the three-root mean; the K1 bar (+0.020, Delta) and K3 floor (-0.010, groups) are
   drawn.
3. fig3_macro_f1_guards: macro-F1 gain over B0* on each guard item (H1 and H2 sets, H3 simulation groups), for R1 and
   R2; one dot per seed root; the three-root mean; the guard limit (minus the tolerance) as a dashed tick; an x marks
   each guard that is not met.

Colors as in Experiment 2: B0* blue, R1 orange, R2 aqua.
Aqua is below 3:1 contrast on white, so every series is also labeled directly and every figure has a CSV table.

Revised after scoring for layout only (plotted values unchanged):
Figure 2's "K1 bar" label moved from above its line to just under it, where R1's marks no longer cover it.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"B0s": "#2a78d6", "R1": "#eb6834", "R2": "#1baf7a"}
LABELS = {"B0s": "Default (B0*)", "R1": "R1: classifier re-training", "R2": "R2: normalized class weights"}
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e0", "#8a8983"
SEED_MARKERS = {41: "o", 42: "^"}
ROOTS = ["A", "B", "C"]
LEVELS = [("2.5", "2.5%\n(75 cells)"), ("1.0", "1%\n(30)"), ("0.5", "0.5%\n(15)"), ("0.25", "0.25%\n(8)"),
          ("0.1", "0.1%\n(3)\nreported only")]
RULE_LEVELS = ("2.5", "1.0", "0.5", "0.25")  # the 8 titration sets of group T and the H3 titration guard
TITR = {(s, p): f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p, _ in LEVELS}
H_ITEMS = [("H1", "ifnb_clean", "IFNB"), ("H1", "lake_epi_devA", "Lake A"), ("H1", "lake_epi_devB", "Lake B"),
           ("H1", "citeseq_clean", "CITE-seq"), ("H2", "ifnb_uni20", "IFNB\nrandom"),
           ("H2", "ifnb_nbr20", "IFNB\nsimilar"), ("H2", "citeseq_noise20", "CITE-seq\nrandom"),
           ("H3", "sims_clean", "G2 clean\n(4 sets)"), ("H3", "sims_noisy", "G2 noisy\n(4 sets)"),
           ("H3", "titration", "Titration\n(8 sets)")]
H_GROUPS = [(0, 3, "H1: real data, correct labels"), (4, 6, "H2: real data, 20% wrong labels"),
            (7, 9, "H3: simulations (group means)")]
SIM_SETS = {"sims_clean": [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")],
            "sims_noisy": [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")],
            "titration": [v for (s, p), v in TITR.items() if p in RULE_LEVELS]}


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def mean_tick(ax, x, y, color, half=0.13):
    ax.plot([x - half, x + half], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=4)


def dots(ax, x, ys, color, jitter=0.05):
    ys = np.asarray(ys, float)
    xs = x + np.linspace(-jitter, jitter, len(ys)) if len(ys) > 1 else np.array([x])
    ax.scatter(xs, ys, s=26, color=color, edgecolor="white", linewidth=1.0, zorder=5)


def spread(values, gap):
    """Label positions: the values, moved apart to at least ``gap`` (same order), centered on the originals."""
    order = np.argsort(values)
    pos = np.asarray(values, float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos -= (pos.mean() - np.mean(np.asarray(values, float)[order]))
    out = np.empty_like(pos)
    out[order] = pos
    return out


def direct_labels(ax, x, values, arms, gap_frac=0.07):
    lo, hi = ax.get_ylim()
    ys = spread(values, gap_frac * (hi - lo))
    for arm, y in zip(arms, ys):
        ax.text(x, y, LABELS[arm], fontsize=7.5, color=INK, va="center", ha="left")


def legend_below(ax, handles, ncol, y=-0.2):
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def key_line(ax, text):
    """The figure's key: what each mark is, under the title."""
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=7.2, color=INK2, va="bottom", ha="left")


def save(fig, out, name, table):
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="white")
    table.to_csv(out / f"{name}.csv", index=False)
    plt.close(fig)


def fig1(per_type, out):
    d = per_type[(per_type.type == "Common_A") & per_type.set.isin(TITR.values())]
    rows = []
    for (seed, p), s in TITR.items():
        for _, r in d[d.set == s].iterrows():
            rows.append(dict(level=p, sim_seed=seed, arm=r.arm, root=r.root, recall=r.recall))
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    offs = {"B0s": -0.25, "R1": 0.0, "R2": 0.25}
    ranges = []
    for i, (p, _) in enumerate(LEVELS):
        for arm, off in offs.items():
            cell = t[(t.level == p) & (t.arm == arm)]
            by_root = cell.groupby("root").recall.mean()
            ax.plot([i + off - 0.1, i + off - 0.1], [by_root.min(), by_root.max()], color=COLORS[arm], linewidth=2.2,
                    solid_capstyle="round", zorder=3)
            for seed, marker in SEED_MARKERS.items():
                v = cell[cell.sim_seed == seed].sort_values("root").recall.to_numpy()
                xs = i + off + (-0.035 if seed == 41 else 0.035) + np.linspace(-0.025, 0.025, len(v))
                ax.scatter(xs, v, s=24, marker=marker, color=COLORS[arm], edgecolor="white", linewidth=0.8, zorder=5)
            mean_tick(ax, i + off + 0.01, cell.recall.mean(), COLORS[arm], half=0.08)
            ranges.append(dict(level=p, arm=arm, root_min=by_root.min(), root_max=by_root.max(),
                               mean=cell.recall.mean()))
    last = len(LEVELS) - 1
    ax.set_xticks(range(len(LEVELS)), [lab for _, lab in LEVELS])
    ax.axvline(last - 0.5, color=GRID, linewidth=0.8, zorder=0)  # the reported-only level sits apart
    ax.set_xlim(-0.6, last + 0.6)
    ax.set_ylim(-0.02, 1.02)
    top = t[t.level == LEVELS[last][0]].recall.max()
    for arm, off in offs.items():  # direct labels over the columns of the last level
        ax.text(last + off, top + 0.05, {"B0s": "B0*", "R1": "R1", "R2": "R2"}[arm], fontsize=7.5, color=INK, ha="center",
                va="bottom")
    style(ax, "Recall of Common_A\n(held-out subjects)")
    ax.set_xlabel("Labeled Common_A cells per training subject (share of the subject's 3,000 cells)", color=INK,
                  fontsize=9)
    ax.set_title("Titration: recall of a type made rare in the training labels", fontsize=10, color=INK, loc="left",
                 pad=26)
    key_line(ax, "Columns left to right: B0*, R1, R2. Circles: simulation seed 41; triangles: seed 42; "
                 "one per seed root.\n"
                 "Short line: mean of the six. Bar: range of the three root means.")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[a], label=LABELS[a]) for a in offs]
    handles += [plt.Line2D([], [], marker=m, linestyle="", color=INK2, label=f"simulation seed {s}")
                for s, m in SEED_MARKERS.items()]
    legend_below(ax, handles, 5, y=-0.3)
    save(fig, out, "fig1_titration_recall", t)
    pd.DataFrame(ranges).to_csv(out / "fig1_titration_recall_ranges.csv", index=False)


def fig2(rules, out):
    rows = []
    for key, arm in (("R1", "R1"), ("R2", "R2")):
        v = rules["variants"][key]
        for g in ("T", "P", "N"):
            for r in ROOTS:
                rows.append(dict(variant=key, arm=arm, quantity=g, root=r, gain=v["groups_by_root"][g][r]))
        for r in ROOTS:
            rows.append(dict(variant=key, arm=arm, quantity="Delta", root=r, gain=v["parts"]["K2"]["value"][r]))
    t = pd.DataFrame(rows)
    names = {"T": "Titration (T)", "P": "Protein-\nconfirmed (P)", "N": "Natural (N)", "Delta": "Delta\n(mean of 3)"}
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    offs = {"R1": -0.15, "R2": 0.15}
    for i, q in enumerate(names):
        for arm, off in offs.items():
            v = t[(t.quantity == q) & (t.arm == arm)].sort_values("root").gain
            dots(ax, i + off, v, COLORS[arm])
            mean_tick(ax, i + off, v.mean(), COLORS[arm], half=0.09)
    ax.axhline(0, color=REF, linewidth=0.8, zorder=1)
    ax.plot([-0.4, 2.4], [-0.010, -0.010], color=REF, linestyle=(0, (3, 2)), linewidth=1.0)
    ax.text(-0.42, -0.010, "K3 floor -0.010 ", fontsize=7, color=INK2, va="center", ha="right")
    ax.plot([2.6, 3.4], [0.020, 0.020], color=REF, linestyle=(0, (3, 2)), linewidth=1.0)
    ax.text(3.0, 0.0183, "K1 bar +0.020", fontsize=7, color=INK2, va="top", ha="center")
    ax.set_xticks(range(len(names)), list(names.values()))
    ax.set_xlim(-1.3, 4.6)
    direct_labels(ax, 3.45, [t[(t.quantity == "Delta") & (t.arm == a)].gain.mean() for a in offs], list(offs))
    style(ax, "Rare-type recall gain over B0*")
    ax.set_title("Rare-type recall: gain over the default, by group", fontsize=10, color=INK, loc="left", pad=16)
    key_line(ax, "Dots: gain at each seed root (A, B, C). Short line: mean of the three roots, which the rule judges.")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[a], label=LABELS[a]) for a in offs]
    legend_below(ax, handles, 2)
    save(fig, out, "fig2_rare_recall_gains", t)


def fig3(scores, rules, out):
    v = scores.set_index(["set", "arm", "root"])
    tol, met = {}, {}
    for key, arm in (("R1", "R1"), ("R2", "R2")):
        for part in ("H1", "H2", "H3"):
            for item in rules["variants"][key]["parts"][part]["items"]:
                tol[item["key"]] = item["tolerance"]
                met[arm, item["key"]] = item["met"]
    rows = []
    for part, item, label in H_ITEMS:
        sets = SIM_SETS.get(item, [item])
        for arm in ("R1", "R2"):
            for r in ROOTS:
                g = np.mean([v.loc[(s, arm, r), "macro_f1"] for s in sets]) - \
                    np.mean([v.loc[(s, "B0s", r), "macro_f1"] for s in sets])
                rows.append(dict(part=part, item=item, label=label, arm=arm, root=r, gain=g, limit=-tol[item]))
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    offs = {"R1": -0.15, "R2": 0.15}
    for i, (part, item, label) in enumerate(H_ITEMS):
        lim = t[t.item == item].limit.iloc[0]
        ax.plot([i - 0.35, i + 0.35], [lim, lim], color=REF, linestyle=(0, (3, 2)), linewidth=1.0)
        for arm, off in offs.items():
            g = t[(t.item == item) & (t.arm == arm)].sort_values("root").gain
            dots(ax, i + off, g, COLORS[arm])
            mean_tick(ax, i + off, g.mean(), COLORS[arm], half=0.09)
            if not met[arm, item]:  # the three-root mean is below its limit
                ax.scatter([i + off - 0.15], [g.mean()], marker="x", s=30, color=INK, linewidths=1.3, zorder=6)
    ax.axhline(0, color=REF, linewidth=0.8, zorder=1)
    ax.set_xticks(range(len(H_ITEMS)), [lab for _, _, lab in H_ITEMS], fontsize=7.5)
    ax.set_xlim(-0.6, len(H_ITEMS) + 0.9)
    style(ax, "Macro-F1 gain over B0*")
    lo, hi = ax.get_ylim()
    for a, b, caption in H_GROUPS:
        ax.text((a + b) / 2, hi, caption, fontsize=7.5, color=INK2, ha="center", va="bottom")
        if b < len(H_ITEMS) - 1:
            ax.axvline(b + 0.5, color=GRID, linewidth=0.8, zorder=0)
    last = len(H_ITEMS) - 1
    direct_labels(ax, last + 0.42, [t[(t.item == H_ITEMS[last][1]) & (t.arm == a)].gain.mean() for a in offs],
                  list(offs))
    ax.set_title("Macro-F1 guards: gain over the default\n", fontsize=10, color=INK, loc="left", pad=6)
    ax.set_xlabel("Dots: gain at each seed root. Short line: three-root mean, which the rule judges. "
                  "Dashed: the limit, "
                  "minus max(floor, B0* range).\nx: the three-root mean is below its limit (guard not met).",
                  fontsize=7.2, color=INK2)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[a], label=LABELS[a]) for a in offs]
    handles.append(plt.Line2D([], [], color=REF, linestyle=(0, (3, 2)), label="guard limit"))
    handles.append(plt.Line2D([], [], marker="x", linestyle="", color=INK, label="guard not met"))
    legend_below(ax, handles, 4, y=-0.3)
    save(fig, out, "fig3_macro_f1_guards", t)


def main(res, out):
    res, out = Path(res), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(res / "scores.csv")
    per_type = pd.read_csv(res / "per_type.csv")
    rules = json.loads((res / "rules.json").read_text())
    fig1(per_type, out)
    fig2(rules, out)
    fig3(scores, rules, out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
