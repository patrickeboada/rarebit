#!/usr/bin/env python3
"""The report's figures, drawn from the scored tables in data/results/ (the same drawing code the report used).

Figure 1   the pipeline diagram (no data)
Figure 2   Experiment 1, 20% wrong labels: HSPC calls in 1B, and macro-F1 over all types from clean to wrong labels
Figure 3   Experiment 2B: real rare blood types with 10 to 1 training labels per donor
Figure 4   Experiment 3: gain in rare-type recall of four MLP changes, by data group and under the keep rule
Figure A1  the benchmark: macro-F1 on held-out subjects in each row of Appendix Table A1
Figure A2  Experiment 1B: recall and precision of the three rare types, clean and 20% wrong labels
Figure A3  Experiment 1C: the urethra atlas model on Jasmine et al. and scMuscle
Figure A4  Experiment 2A: recall of a simulated type as its training labels become scarce
Figure A5  Experiment 2B: rare-type macro-F1 and macro-F1 over all 31 types as the rare types' labels are cut

Run from project/: python src/figures.py [--out figures]. Writes PNG and PDF files
(Figure 1 as PNG) and, for Figures 2, 4, A1, A2 and A5, the plotted values as CSV.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
METHODS = {"Rarebit": ("#2a78d6", "o"), "scANVI": ("#eb6834", "s"), "CellTypist": ("#1baf7a", "^")}
DATASETS = {"Atlas, held-out mice": ("#6250d6", "o"), "Jasmine et al. (urethra)": ("#e87ba4", "D"),
            "scMuscle (muscle FAPs)": ("#008300", "s")}
RARE = ["HSPC", "pDC", "Plasmablast"]
STATES = ["FAP (Pi16+)", "MSC (Tnfaip6+)", "Fibroblast, Lsamp+", "Hhip+ Bmp5+", "Rxfp1+"]
STATE_LABEL = {"FAP (Pi16+)": "FAP", "MSC (Tnfaip6+)": "MSC", "Fibroblast, Lsamp+": "Lsamp+",
               "Hhip+ Bmp5+": "Hhip+", "Rxfp1+": "Rxfp1+"}

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False, "savefig.dpi": 300,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def method_lines(ax, x, values_by_method, shade=None):
    """values_by_method: {method: list (per x) of arrays of per-seed values}. Dots per seed, line through means. Stops
    if a method has no values at some x (a renamed method or setting in the table would otherwise draw nothing)."""
    empty = [f"{m} at {xi}" for m, per_x in values_by_method.items() for xi, v in zip(x, per_x) if len(v) == 0]
    if empty:
        raise ValueError(f"no scores to draw for {', '.join(empty[:4])}: check the table's method and setting names")
    offsets = {"Rarebit": -0.12, "scANVI": 0.0, "CellTypist": 0.12}
    if shade is not None:
        ax.axvspan(shade - 0.4, shade + 0.4, color="#f1efe8", zorder=0, lw=0)
    for m, per_x in values_by_method.items():
        color, marker = METHODS[m]
        means = [np.mean(v) for v in per_x]
        ax.plot(np.asarray(x) + offsets[m], means, color=color, lw=1.6, zorder=2)
        for xi, v in zip(x, per_x):
            ax.scatter(np.full(len(v), xi + offsets[m]), v, s=34, color=color, marker=marker,
                       edgecolor="white", linewidth=0.8, zorder=3, label=m if xi == x[0] else None)


OFFSETS = {"Rarebit": -0.18, "scANVI": 0.0, "CellTypist": 0.18}
SETS = [("citeseq_cap1000 (Experiment 3, clean)", "All labels correct\n(Experiment 2B's run)"),
        ("citeseq_cap1000_uni20", "20% wrong labels\n(draw 1)"),
        ("citeseq_cap1000_uni20b", "20% wrong labels\n(draw 2)")]
ROWS = [("recall", "Recall", (0.80, 1.008)), ("precision", "Precision", (0.30, 1.02))]
SHADE = "#f1efe8"
# Appendix Table A1's rows in its order (Parse kept, as in the table): the sets.csv table1_row each mean is taken
# over, or the measure whose mean over the 10 confirmation sets it shows
BENCHMARK_ROWS = [("Simulations, 8 sets (mean)", "Simulations, 8 sets (mean)"),
                  ("Kidney endothelium", "Kidney endothelium"),
                  ("Kidney", "Kidney"),
                  ("Mean macro-F1, 10 sets", "macro_f1"),
                  ("Mean rare-type F1, 10 sets", "rare_f1"),
                  ("IFNB, clean labels", "IFNB, clean labels"),
                  ("IFNB, 20% random wrong labels", "IFNB, 20% random wrong labels"),
                  ("IFNB, 20% swapped to a similar type", "IFNB, 20% swapped to a similar type"),
                  ("IFNB, marker-derived labels", "IFNB, marker-derived labels"),
                  ("Skin fibroblasts", "Skin fibroblasts"),
                  ("Parse blood cells", "Parse blood cells")]
# Experiment 3's four MLP changes that change size or rebalance: (label, scores table, arm, the arm it is compared to)
EXP3_CHANGES = {"D": ("Deeper MLPs, 4 layers (3A)", "3A", "A2", "B0"),
                "D6": ("Six layers of 512 (3B)", "3B", "D6", "B0"),
                "H6": ("Same, parent head (3B)", "3B", "H6", "B0"),
                "R1": ("Balanced final layer (3C)", "3C", "R1", "B0s")}
EXP3_GROUPS = {"T": ("Titrated simulated type", "#8c9ced", "^"), "P": ("Protein-confirmed types", "#47cdb1", "s"),
               "N": ("Natural rare types", "#6757cc", "o")}


def record(values, figure, panel, row, method, value):
    values.append(dict(figure=figure, panel=panel, row=row, method=method, value=float(value)))


def save_values(values, out, name):
    pd.DataFrame(values).to_csv(out / f"{name}_values.csv", index=False, float_format="%.6f")


def legend_handles():
    return [plt.Line2D([], [], color=c, marker=mk, lw=0, markersize=6, label=m) for m, (c, mk) in METHODS.items()]


def benchmark_table(src):
    """The benchmark's scores of the three methods, named as in the figures: Rarebit is 1.0.0 (`method`) in
    table1_scores.csv and 1.1 (`nbcvae_1.1`) in rerun_scores.csv; scANVI ran on Rarebit's gene panel."""
    bench = pd.concat([pd.read_csv(src / "benchmark" / "table1_scores.csv"),
                       pd.read_csv(src / "benchmark" / "rerun_scores.csv")])
    bench["method"] = bench.method.replace({"method": "Rarebit", "nbcvae_1.1": "Rarebit", "scanvi_cvae_genes": "scANVI",
                                            "celltypist": "CellTypist"})
    return bench[bench.method.isin(METHODS)]


def exp3_group(name):
    """T: the titrated simulated type (0.1% left out of the rule), P: CITE-seq, N: natural rare types; None for the
    guard-only kidney epithelial sets."""
    if "__Common_A__p" in name:
        return None if name.endswith("__p0.1") else "T"
    return "P" if name.startswith("citeseq") else None if name.startswith("lake_epi") else "N"


def figure_1(src, out):
    """The pipeline diagram (no data)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    W, H = 6.5, 1.95
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    TRAIN = ("#E8F0FA", "#4A6FA5")
    COMBINE = ("#EAF5EA", "#4C8C4A")
    OUT = ("#FDEBD9", "#C8762B")

    w, gap = 1.36, 0.27
    xs = [0.04 + i * (w + gap) for i in range(4)]
    bh = 0.80
    y_top, y_bot = 1.10, 0.05


    def box(x, y, colors, title, body):
        fill, edge = colors
        ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0,rounding_size=0.06", facecolor=fill,
                                    edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + bh - 0.08, title, ha="center", va="top", fontsize=8.6, fontweight="bold",
                color="#1a1a1a")
        ax.text(x + w / 2, y + bh - 0.29, body, ha="center", va="top", fontsize=7.6, color="#1a1a1a",
                linespacing=1.2)


    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, linewidth=1.2, color="#333333",
                                     shrinkA=0, shrinkB=0))


    top = [("Input", "count matrix\n(cells × genes),\nlabels, subject IDs"),
           ("Split by subject", "test subjects held out;\ncalibration and\ntraining subjects"),
           ("Gene panel", "1,000 genes per fit,\nmarker genes first"),
           ("Six models", "2 generative CVAEs,\n4 discriminative MLPs;\nrare types upweighted")]
    bottom = [("Output per cell", "cell type, confidence,\nrelease status,\nnovelty flag"),
              ("Release per type", "report a call only if\nthe type's estimated\nerror is under 10%"),
              ("Calibration", "one temperature\nrescales the\nconfidences"),
              ("Ensemble", "weights the six\nmodels on out-of-fold\npredictions")]
    for i, (t, b) in enumerate(top):
        box(xs[i], y_top, TRAIN, t, b)
    for i, (t, b) in enumerate(bottom):
        box(xs[i], y_bot, OUT if i == 0 else COMBINE, t, b)

    mid_top, mid_bot = y_top + bh / 2, y_bot + bh / 2
    for i in range(3):
        arrow((xs[i] + w, mid_top), (xs[i + 1], mid_top))
        arrow((xs[i + 1], mid_bot), (xs[i] + w, mid_bot))
    arrow((xs[3] + w / 2, y_top), (xs[3] + w / 2, y_bot + bh))
    fig.savefig(out / "figure_1_pipeline.png", dpi=300)
    plt.close(fig)


def figure_2(src, out):
    e1a = pd.read_csv(src / "exp1A" / "scores.csv")
    e1b = pd.read_csv(src / "exp1B" / "rule" / "scores.csv")
    e1b_types = pd.read_csv(src / "exp1B" / "describe" / "describe_types.csv")
    e1b_summary = pd.read_csv(src / "exp1B" / "describe" / "describe_summary.csv")
    bench = benchmark_table(src)
    clean_1b = "citeseq_cap1000 (Experiment 3, clean)"                   # 1B's clean comparison: 2B's run, all labels
    draws = {"citeseq_cap1000_uni20": "draw 1", "citeseq_cap1000_uni20b": "draw 2"}
    values = []
    true_hspc = int(e1b[e1b.type == "HSPC"].n_true.iloc[0])
    hspc = pd.DataFrame({m: [int(e1b_types[(e1b_types.dataset == clean_1b) & (e1b_types.method == m)
                                           & (e1b_types.type == "HSPC")].n_called.iloc[0])]
                            + [int(e1b[(e1b.setting == s) & (e1b.method == m) & (e1b.type == "HSPC")].n_pred.iloc[0])
                               for s in draws] for m in METHODS}, index=["clean labels", "draw 1", "draw 2"]).T
    ifnb = bench[bench.dataset.isin(["ifnb_clean", "ifnb_uni20"])].pivot_table(index="method", columns="dataset",
                                                                                values="macro_f1")
    m1a = e1a.groupby(["method", "setting"]).macro_f1.first().unstack()
    m1b = e1b[e1b.setting.isin(draws)].groupby(["method", "setting"]).macro_f1.first().unstack()
    m1b_clean = e1b_summary[e1b_summary.dataset == clean_1b].set_index("method").macro_f1
    groups = {"IFNB (benchmark)": [ifnb["ifnb_clean"], ifnb["ifnb_uni20"]],
              "CITE-seq, capped at 300 (1A)": [m1a["citeseq_clean"], m1a["citeseq_noise20"]],
              "CITE-seq, capped at 1,000 (1B)": [m1b_clean, m1b["citeseq_cap1000_uni20"],
                                                 m1b["citeseq_cap1000_uni20b"]]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1, 1.2]})
    x = np.arange(len(METHODS))
    for k, (col, alpha) in enumerate([("clean labels", 0.35), ("draw 1", 1.0), ("draw 2", 1.0)]):
        a.bar(x + (k - 1) * 0.27, hspc[col], 0.25, color=[METHODS[m][0] for m in METHODS], alpha=alpha, zorder=2)
        for xi, m in zip(x + (k - 1) * 0.27, METHODS):
            a.text(xi, hspc.loc[m, col] + 10, str(hspc.loc[m, col]), ha="center", fontsize=6.5)
            record(values, "2", "HSPC calls", col, m, hspc.loc[m, col])
    a.axhline(true_hspc, color=INK, lw=0.9, ls="--", zorder=3)
    a.legend(handles=[plt.Line2D([], [], color=INK, lw=0.9, ls="--", label=f"{true_hspc} true HSPC")], loc="upper left",
             fontsize=7.5, handlelength=2.2)
    a.set_xticks(x, list(METHODS))
    a.set_ylim(0, 820)
    a.set_ylabel("HSPC calls (Experiment 1B)")
    a.grid(axis="x", visible=False)
    for gi, (grp, cols) in enumerate(groups.items()):
        for j, method in enumerate(METHODS):
            color, marker = METHODS[method]
            yy = gi * 4.2 + j
            clean, wrong = float(cols[0][method]), [float(c[method]) for c in cols[1:]]
            b.plot([clean, min(wrong)], [yy, yy], color=color, lw=1.2, alpha=0.6, zorder=2)
            b.scatter(clean, yy, facecolor="white", edgecolor=color, marker=marker, s=36, lw=1.2, zorder=3)
            b.scatter(wrong, [yy] * len(wrong), color=color, marker=marker, s=36, edgecolor="white", lw=0.6, zorder=3)
            record(values, "2", "macro-F1", grp + ", clean", method, clean)
            for k, w in enumerate(wrong):
                record(values, "2", "macro-F1", grp + (", 20% wrong" if len(wrong) == 1 else f", draw {k + 1}"),
                       method, w)
        b.text(0.505, gi * 4.2 - 0.85, grp, fontsize=8, color=INK, va="center")
    b.set_yticks([])
    b.set_ylim(len(groups) * 4.2 - 1.6, -1.5)
    b.set_xlim(0.5, 0.95)
    b.set_xlabel("Macro-F1, all types (open: clean; filled: 20% wrong)")
    b.grid(axis="y", visible=False)
    b.legend(handles=legend_handles(), fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3,
             handletextpad=0.2, borderaxespad=0.1)
    a.set_title(" ", fontsize=7.5)   # keeps both panels' tops level with the right panel's legend
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "figure_2_exp1")
    save_values(values, out, "figure_2_exp1")


def figure_3(src, out):
    s = pd.read_csv(src / "exp2B" / "scores.csv")
    s["level"] = s.setting.str.extract(r"rare(\d+)__")[0].fillna("all")
    levels = ["all", "10", "5", "2", "1"]
    x = list(range(len(levels)))
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.0), sharey="row")
    for j, t in enumerate(RARE):
        for i, (meas, lab) in enumerate([("recall", "Recall"), ("precision", "Precision")]):
            ax = axes[i, j]
            vals = {m: [s[(s.method == m) & (s.level == lv) & (s.type == t)][meas].to_numpy() for lv in levels]
                    for m in METHODS}
            method_lines(ax, x, vals, shade=4)
            ax.set_xticks(x, levels)
            if i == 0:
                ax.set_title(t, fontsize=9, color=INK2)
                ax.set_ylim(0.2, 1.04)
            else:
                ax.set_ylim(0.86, 1.006)
                ax.set_xlabel("Labeled cells per donor")
            if j == 0:
                ax.set_ylabel(lab)
    axes[0, 0].text(4, 0.22, "reported\nonly", ha="center", va="bottom", fontsize=7, color=INK2)
    axes[0, 0].legend(loc="lower left", fontsize=8, handletextpad=0.3)
    fig.suptitle("Rare blood types, scarce labels: Rarebit keeps pace down to 5 per donor, precision at least "
                 "0.988; at 2, 4 of 6 checks fail on recall", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "figure_3_exp2B")


def figure_4(src, out):
    rules = {}
    for name in ("3A_rules.json", "3B_rules.json", "3C_rules.json"):
        rules.update(json.loads((src / "exp3" / name).read_text())["variants"])
    per_set = {k: pd.read_csv(src / "exp3" / f"{k}_scores.csv") for k in ("3A", "3B", "3C")}
    values, rows = [], []
    for key, (label, table, arm, base) in EXP3_CHANGES.items():
        w = per_set[table].pivot_table(index=["set", "root"], columns="arm", values="rare_recall")
        d = (w[arm] - w[base]).rename("gain").reset_index()
        d["group"] = d.set.map(exp3_group)
        d = d.dropna(subset=["group"])
        by_group = d.groupby(["group", "set"]).gain.mean().groupby("group").mean()
        by_root = d.groupby(["root", "group"]).gain.mean().unstack()[["T", "P", "N"]].mean(axis=1)
        rows.append(dict(change=label, T=by_group["T"], P=by_group["P"], N=by_group["N"],
                         rule=by_group[["T", "P", "N"]].mean(), lo=by_root.min(), hi=by_root.max(),
                         n_sets=d.set.nunique()))
        assert abs(rows[-1]["rule"] - rules[key]["delta"]) < 1e-12   # the per-set tables give the rule file's gain
        assert rules[key]["parts"]["K1"]["limit"] == 0.02 and not rules[key]["kept"]
    exp3 = pd.DataFrame(rows).set_index("change")
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for i, (label, r) in enumerate(exp3.iterrows()):
        yy = -i
        for g, (gname, color, marker) in EXP3_GROUPS.items():
            ax.scatter(r[g], yy + 0.17, color=color, marker=marker, s=40, edgecolor="white", lw=0.6, zorder=3,
                       label=gname if i == 0 else None)
            record(values, "4", "group gain", label, gname, r[g])
        ax.plot([r.lo, r.hi], [yy - 0.17, yy - 0.17], color=INK, lw=1.4, zorder=2)
        ax.scatter(r.rule, yy - 0.17, color=INK, marker="D", s=34, zorder=3,
                   label="Rule gain (line: seed roots)" if i == 0 else None)
        ax.text(0.0735, yy, f"{r.rule:+.3f}", va="center", fontsize=8)
        record(values, "4", "rule gain", label, "mean", r.rule)
        record(values, "4", "rule gain", label, "lowest root", r.lo)
        record(values, "4", "rule gain", label, "highest root", r.hi)
    ax.axvline(0, color="#9aa2b8", lw=0.9, zorder=1)
    ax.axvline(0.02, color=INK, lw=0.9, ls="--", zorder=1)
    ax.text(0.0205, 0.62, "+0.020 bar", ha="left", fontsize=7.5)
    ax.text(0.0735, 0.62, "Rule gain", fontsize=7.5)
    ax.set_yticks([-i for i in range(len(exp3))], exp3.index)
    ax.set_xlim(-0.02, 0.08)
    ax.set_ylim(-len(exp3) + 0.45, 0.85)
    ax.set_xlabel("Gain in rare-type recall over the retrained default")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handletextpad=0.2)
    save(fig, out, "figure_4_exp3")
    save_values(values, out, "figure_4_exp3")


def figure_A1(src, out):
    sets = pd.read_csv(src / "benchmark" / "sets.csv").set_index("set")
    bench = benchmark_table(src)
    confirm = sets.index[sets.role == "confirmation"]

    def mean_of(names, value="macro_f1"):
        return bench[bench.dataset.isin(names)].groupby("method")[value].mean()[list(METHODS)]

    values, rows = [], {}
    for name, row in BENCHMARK_ROWS:
        rows[name] = (mean_of(confirm, row) if row in ("macro_f1", "rare_f1")
                      else mean_of(sets.index[sets.table1_row == row]))
    rows = pd.DataFrame(rows).T
    assert len(rows) == 11 and rows.notna().all().all()
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    y = np.array([len(rows) - i + (0.7 if i < 5 else 0) for i in range(len(rows))])   # a gap between the groups
    for yi, name in zip(y, rows.index):
        if "rare" in name or "wrong" in name or "similar" in name:
            ax.axhspan(yi - 0.45, yi + 0.45, color=SHADE, lw=0, zorder=0)
    for method, (color, marker) in METHODS.items():
        ax.scatter(rows[method], y, color=color, marker=marker, s=40, edgecolor="white", lw=0.7, zorder=3, label=method)
        for name in rows.index:
            record(values, "A1", "benchmark", name, method, rows.loc[name, method])
    ax.set_yticks(y, rows.index)
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(y.min() - 0.6, y.max() + 1.1)
    ax.set_xlabel("Macro-F1 on held-out subjects")
    ax.text(0.602, y[0] + 0.62, "CONFIRMATION SETS", fontsize=7.5, color=INK2)
    ax.text(0.602, y[5] + 0.62, "DEVELOPMENT SETS", fontsize=7.5, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=legend_handles(), loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8,
              handletextpad=0.2, borderaxespad=0.1)
    save(fig, out, "figure_A1_benchmark")
    save_values(values, out, "figure_A1_benchmark")


def figure_A2(src, out):
    s = pd.read_csv(src / "exp1B" / "describe" / "describe_types.csv")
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
    fig.suptitle("Experiment 1B, CITE-seq capped at 1,000: with 20% wrong labels, Rarebit's precision on the "
                 "three rare types stayed at 0.97 or above;\nscANVI's and CellTypist's fell", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    save(fig, out, "figure_A2_exp1B")
    pd.DataFrame(plotted).to_csv(out / "figure_A2_exp1B_values.csv", index=False)


def figure_A3(src, out):
    js = pd.read_csv(src / "exp1C" / "jasmine_states.csv")
    jm = pd.read_csv(src / "exp1C" / "jasmine_marker_summary.csv")
    ss = pd.read_csv(src / "exp1C" / "scmuscle_states.csv")
    sm = pd.read_csv(src / "exp1C" / "scmuscle_marker_summary.csv")
    series = {"Atlas, held-out mice": (js[js.group == "atlas_heldout_reference"],
                                       jm[jm.group == "atlas_heldout_reference"]),
              "Jasmine et al. (urethra)": (js[js.group == "jasmine"], jm[jm.group == "jasmine"]),
              "scMuscle (muscle FAPs)": (ss[ss.group == "scmuscle"], sm[sm.group == "scmuscle"])}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    offsets = dict(zip(series, (-0.2, 0.0, 0.2)))
    panels = [("share", "Share of cells called the state", 0, None),
              ("novelty_flag_rate", "Share flagged as novel", 1, None),
              ("mean_difference", "Off-panel marker detection:\ncalled minus other cells", 2, 0.0)]
    for col, lab, k, ref in panels:
        ax = axes[k]
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=0.8)
        for name, (st, mk) in series.items():
            color, marker = DATASETS[name]
            tab = (mk if col == "mean_difference" else st).set_index("state")
            v = [tab.loc[s_, col] for s_ in STATES]
            ax.scatter(np.arange(len(STATES)) + offsets[name], v, s=40, color=color, marker=marker,
                       edgecolor="white", linewidth=0.8, zorder=3, label=name)
        ax.set_xticks(range(len(STATES)), [STATE_LABEL[s_] for s_ in STATES], fontsize=8)
        ax.set_ylabel(lab)
        ax.axvspan(1.5, 4.5, color="#f1efe8", zorder=0, lw=0)
    axes[0].text(0.5, axes[0].get_ylim()[1], "adventitial", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].text(3.0, axes[0].get_ylim()[1], "parenchymal", ha="center", va="bottom", fontsize=8, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Adventitial-state calls carry their markers (urethra MSC: only 20 cells); parenchymal-state "
                 "calls partly in urethra, not in muscle", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, handletextpad=0.3, bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "figure_A3_exp1C")


def figure_A4(src, out):
    s = pd.read_csv(src / "exp2A" / "scores.csv")
    s["level"] = s.setting.str.extract(r"__(p[\d.]+)$")[0]
    s["seed"] = s.setting.str.extract(r"_s(\d+)_")[0]
    levels = ["p2.5", "p1.0", "p0.5", "p0.25", "p0.1"]
    ticks = ["75\n(2.5%)", "30\n(1%)", "15\n(0.5%)", "8\n(0.25%)", "3\n(0.1%)"]
    x = list(range(len(levels)))
    vals = {m: [s[(s.method == m) & (s.level == lv)].recall.to_numpy() for lv in levels] for m in METHODS}
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    method_lines(ax, x, vals, shade=4)
    ax.text(4, 1.03, "outside the rule", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, ticks)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel("Labeled cells of the type per training subject (share of the subject's 3,000 cells)")
    ax.set_ylabel("Recall of the type")
    ax.set_title("Simulations: at 1% to 0.25% labeled, Rarebit's recall was above both tools'", loc="left")
    ax.legend(loc="lower left", fontsize=8, handletextpad=0.3)
    save(fig, out, "figure_A4_exp2A")


def figure_A5(src, out):
    e2b = pd.read_csv(src / "exp2B" / "scores.csv")
    e2b["level"] = e2b.setting.str.extract(r"__rare(\d+)__")[0].fillna("all")
    levels = ["all", "10", "5", "2"]
    values = []
    rare_seed = (e2b[e2b.type.isin(RARE)].groupby(["method", "level", "setting"])
                 .f1.mean())                                                  # the mean F1 of the three rare types
    macro_seed = e2b.groupby(["method", "level", "setting"]).macro_f1.first()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    offsets = {"Rarebit": -0.1, "scANVI": 0.0, "CellTypist": 0.1}
    for ax, data, label in [(axes[0], rare_seed, "Rare-type macro-F1"),
                            (axes[1], macro_seed, "Macro-F1, all 31 types")]:
        for method, (color, marker) in METHODS.items():
            per_x = [data[method][lv].to_numpy() for lv in levels]
            ax.plot(np.arange(len(levels)) + offsets[method], [v.mean() for v in per_x], color=color, lw=1.6, zorder=2)
            for xi, v in enumerate(per_x):
                ax.scatter(np.full(len(v), xi + offsets[method]), v, s=30, color=color, marker=marker,
                           edgecolor="white", lw=0.7, zorder=3, label=method if xi == 0 else None)
                record(values, "A5", label, levels[xi] + " (mean of seeds)", method, v.mean())
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlabel("Training labels per donor")
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=7.5, loc="lower left", handletextpad=0.2)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "figure_A5_exp2B")
    save_values(values, out, "figure_A5_exp2B")


def main():
    ap = argparse.ArgumentParser(description="Draw the report's figures from data/results/.")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    src = Path(__file__).resolve().parents[1] / "data" / "results"
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (figure_1, figure_2, figure_3, figure_4, figure_A1, figure_A2, figure_A3, figure_A4, figure_A5):
        f(src, a.out)
        print("drew", f.__name__.replace("figure_", "Figure "))


if __name__ == "__main__":
    main()
