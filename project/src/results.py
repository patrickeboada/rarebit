"""The project's results, read from the scored tables in `data/results/` (the experiments' outputs).

Every function returns tables (pandas DataFrames, or a dict of them) with one column per method where methods are
compared: Rarebit, scANVI and CellTypist, trained in the same donor folds with the same labels and scored on held-out
donors (CellTypist fits all of a fold's development donors; scANVI and Rarebit's final members leave out its
checkpoint donor).

    benchmark()              the benchmark (Appendix Table A1): 10 confirmation sets and the development sets
    simulated_sets()         the simulated sets (benchmark and Experiment 2A) and their seeds
    simulation_scores()      the benchmark's simulations row, set by set
    simulation_calls()       the stored per-cell calls on the 8 simulated confirmation sets
    simulation_calls_scores()  scores recomputed from those calls: the check, each rare type's F1, the rare cells' calls
    wrong_labels()           Experiments 1A and 1B: 20% wrong training labels
    scarce_labels()          Experiment 2: few training labels
    architecture_changes()   Experiment 3: changes tested to raise rare-type recall
    other_changes()          Experiment 3's other changes
    release()                the release step: what it released and how often it was wrong
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "data" / "results"
METHODS = ["Rarebit", "scANVI", "CellTypist"]
RARE = ["HSPC", "pDC", "Plasmablast"]
NAMES = {"method": "Rarebit", "nbcvae_1.1": "Rarebit", "scanvi_cvae_genes": "scANVI", "celltypist": "CellTypist"}


def _read(path, **kwargs):
    return pd.read_csv(RESULTS / path, **kwargs)


# --------------------------------------------------------------------------------------------------- benchmark
# Appendix Table A1's rows: (row, the table1_row of its sets in sets.csv, or the measure averaged over the 10
# confirmation sets)
BENCHMARK_ROWS = [
    ("Simulations, 8 sets (mean)", "Simulations, 8 sets (mean)", None),
    ("Kidney endothelium (Lake 2025)", "Kidney endothelium", None),
    ("Kidney (Xu 2023)", "Kidney", None),
    ("Mean macro-F1, 10 confirmation sets", None, "macro_f1"),
    ("Mean rare-type F1, 10 confirmation sets", None, "rare_f1"),
    ("Blood, IFNB (Kang 2018), clean labels", "IFNB, clean labels", None),
    ("IFNB, 20% random wrong labels", "IFNB, 20% random wrong labels", None),
    ("IFNB, 20% swapped to a similar type", "IFNB, 20% swapped to a similar type", None),
    ("IFNB, marker-derived labels", "IFNB, marker-derived labels", None),
    ("Skin fibroblasts (Steele 2025)", "Skin fibroblasts", None),
    ("Parse blood cells (Oesinghaus 2025)", "Parse blood cells", None),
]


def benchmark_scores() -> pd.DataFrame:
    """Every benchmark set's scores (one row per set and method) with its description from `sets.csv`.
    Rarebit 1.0.0 in table1_scores.csv, 1.1 in rerun_scores.csv."""
    sets = _read("benchmark/sets.csv").set_index("set")
    scores = pd.concat([_read("benchmark/table1_scores.csv"), _read("benchmark/rerun_scores.csv")])
    scores["method"] = scores.method.replace(NAMES)
    return scores[scores.method.isin(METHODS)].join(sets.drop(columns="cells"), on="dataset")


def benchmark() -> pd.DataFrame:
    """Macro-F1 on held-out subjects for each row of Appendix Table A1 (rare-type F1 in its row), with each row's size
    and the best method."""
    scores = benchmark_scores()
    sets = _read("benchmark/sets.csv").set_index("set")
    confirmation = sets.index[sets.role == "confirmation"]
    rows = {}
    for name, row, measure in BENCHMARK_ROWS:
        names = confirmation if row is None else sets.index[sets.table1_row == row]
        f1 = scores[scores.dataset.isin(names)].groupby("method")[measure or "macro_f1"].mean()
        confirming = row is None or sets.loc[names[0], "role"] == "confirmation"
        info = {"group": "confirmation" if confirming else "development", "cells": "", "subjects": "", "types": ""}
        if row is not None and not row.startswith("IFNB, 2") and row != "IFNB, marker-derived labels":
            s = sets.loc[names]
            unit = " studies" if s.subject_unit.iloc[0] == "study" else ""
            info.update(cells=f"{s.cells.iloc[0]:,}" + (" each" if len(s) > 1 else ""),
                        subjects=f"{s.subjects.iloc[0]}{unit}", types=int(s.types.iloc[0]))
        rows[name] = {**info, **f1[METHODS].to_dict()}
    table = pd.DataFrame(rows).T[["group", "cells", "subjects", "types"] + METHODS]
    table[METHODS] = table[METHODS].astype(float)
    table["best"] = table[METHODS].idxmax(axis=1)
    return table


def simulated_sets() -> pd.DataFrame:
    """The simulated sets: the benchmark's (from sets.csv) and Experiment 2A's, by role, simulator and training labels,
    with their seeds. src/simulations.py regenerates each from its seed."""
    sets = _read("benchmark/sets.csv")
    sims = sets[sets.source == "simulation, this work"]
    table = sims.groupby(["role", "simulator", "training_labels"], sort=False).agg(
        sets=("set", "size"), seeds=("seed", lambda s: ", ".join(str(int(v)) for v in sorted(set(s)))))
    seeds = sorted(set(_read("exp2A/scores.csv").setting.str.extract(r"_s(\d+)_c")[0].astype(int)))
    table.loc[("Experiment 2A", "G2, negative binomial", "Common_A's labels cut to 75 to 3 per subject"), :] = (
        len(seeds), ", ".join(map(str, seeds)))
    return table.astype({"sets": int}).rename_axis(["role", "simulator", "training labels"])


def simulation_scores() -> pd.DataFrame:
    """The benchmark's simulations row (Appendix Table A1) set by set: macro-F1 and rare-type F1 on held-out subjects
    of each of the 8 confirmation simulations, and their mean (the table's row is the macro-F1 mean)."""
    scores = benchmark_scores()
    sims = scores[scores.table1_row == BENCHMARK_ROWS[0][1]]
    order = _read("benchmark/sets.csv").set.tolist()
    table = sims.pivot_table(index=["dataset", "simulator", "training_labels"], columns="method",
                             values=["macro_f1", "rare_f1"])
    table = table[[(v, m) for v in ("macro_f1", "rare_f1") for m in METHODS]]
    table = table.reindex(sorted(table.index, key=lambda row: order.index(row[0])))   # sets in sets.csv's order
    table.loc[("mean", "", ""), :] = table.mean()
    return table.rename(columns={"macro_f1": "macro-F1", "rare_f1": "rare-type F1"}, level=0).rename_axis(
        index=["set", "simulator", "training labels"], columns=[None, None])


CALLS = {"Rarebit": "rarebit", "scANVI": "scanvi", "CellTypist": "celltypist"}   # columns of simulation_calls.csv.gz


def simulation_calls() -> pd.DataFrame:
    """The stored per-cell calls on the benchmark's 8 simulated confirmation sets: per cell its set, subject and true
    type, and the most probable type of Rarebit (version 1.0.0, as scored in Appendix Table A1), scANVI and
    CellTypist. The cells are those src/simulations.py regenerates."""
    return _read("benchmark/simulation_calls.csv.gz")


def simulation_calls_scores() -> dict:
    """Scores recomputed from the stored calls of the 8 simulated confirmation sets, as the benchmark's scorer computed
    them: macro-F1 over the types present, and rare-type F1, the mean F1 of the types under 3% of a set's cells
    (Rare and UltraRare).

    check        per set and method: macro-F1 and rare-type F1 recomputed and as stored (table1_scores.csv), and
                 whether both are equal to the stored 4 decimals
    rare_f1      per set and rare type: each method's F1
    rare_calls   the Rare and UltraRare cells of all 8 sets: the share of them each method called each type
    """
    from sklearn.metrics import f1_score

    calls = simulation_calls()
    stored = benchmark_scores().set_index(["dataset", "method"])
    check, rare_f1 = [], {}
    for name, g in calls.groupby("set", sort=False):
        share = g.true_label.value_counts(normalize=True)
        rare, present = sorted(share[share < 0.03].index), sorted(share.index)
        for method, column in CALLS.items():
            macro = f1_score(g.true_label, g[column], labels=present, average="macro")
            per_type = f1_score(g.true_label, g[column], labels=rare, average=None)
            rare_f1[(name, method)] = dict(zip(rare, per_type))
            s = stored.loc[(name, method)]
            row = {"set": name, "method": method, "macro-F1": macro, "stored macro-F1": s.macro_f1,
                   "rare-type F1": per_type.mean(), "stored rare-type F1": s.rare_f1}
            recomputed = pd.Series([macro, per_type.mean()]).round(4).tolist()
            row["equal"] = recomputed == [s.macro_f1, s.rare_f1]
            check.append(row)
    set_order = list(dict.fromkeys(calls.set))
    by_method = pd.DataFrame(rare_f1).T.rename_axis(["set", "method"])     # rows: set, method; columns: types
    rare_f1 = by_method.stack().unstack("method")[METHODS]                 # rows: set, type; columns: methods
    rare_f1 = rare_f1.rename_axis(["set", "type"]).reset_index()
    rare_f1["position"] = rare_f1.set.map(set_order.index)
    rare_f1 = rare_f1.sort_values(["type", "position"]).drop(columns="position")
    rare_f1 = rare_f1.set_index(["type", "set"]).rename_axis(columns=None)
    rare = calls[calls.true_label.isin(["Rare", "UltraRare"])]
    rare_calls = pd.concat({method: pd.crosstab(rare.true_label, rare[column], normalize="index")
                            for method, column in CALLS.items()}, names=["method", "true type"]).fillna(0.0)
    rare_calls = rare_calls.swaplevel().sort_index(level=0, sort_remaining=False).reindex(
        columns=["Common_A", "Common_B", "Common_C", "Sibling", "Rare", "UltraRare"], fill_value=0.0)
    return dict(check=pd.DataFrame(check).set_index(["set", "method"]), rare_f1=rare_f1,
                rare_calls=rare_calls.rename_axis(columns="called"))


# --------------------------------------------------------------------------------------------- Experiment 1
CLEAN_1B = "citeseq_cap1000 (Experiment 3, clean)"   # 1B's clean comparison: Experiment 2B's run with all labels
DRAWS = {"citeseq_cap1000_uni20": "draw 1", "citeseq_cap1000_uni20b": "draw 2"}


def wrong_labels() -> dict:
    """Experiment 1: three protein-confirmed rare blood types (HSPC, pDC, plasmablasts) with 20% of training labels
    set to a random wrong type. 1A: capped at 300 cells per donor and label; 1B: capped at 1,000, two draws.

    hspc_calls     HSPC calls in 1B (327 true HSPC) by each method: clean, then the two draws
    precision      rare-type precision with wrong labels, per type, and the lowest per method
    macro_f1       macro-F1 over all types, clean and with wrong labels (IFNB from the benchmark, 1A, 1B)
    rule_checks    Rarebit's recall and F1 minus the better published tool's in the preset rule's 12 checks
    """
    e1a = _read("exp1A/scores.csv")
    e1b = _read("exp1B/rule/scores.csv")
    types_1b = _read("exp1B/describe/describe_types.csv")
    summary_1b = _read("exp1B/describe/describe_summary.csv")

    true_hspc = int(e1b[e1b.type == "HSPC"].n_true.iloc[0])
    hspc = pd.DataFrame({m: [int(types_1b[(types_1b.dataset == CLEAN_1B) & (types_1b.method == m)
                                           & (types_1b.type == "HSPC")].n_called.iloc[0])]
                         + [int(e1b[(e1b.setting == s) & (e1b.method == m) & (e1b.type == "HSPC")].n_pred.iloc[0])
                            for s in DRAWS] for m in METHODS}, index=["clean labels", "draw 1", "draw 2"]).T
    hspc.attrs["true HSPC"] = true_hspc

    wrong = pd.concat([e1a[e1a.setting == "citeseq_noise20"].assign(labels="1A"),
                       e1b[e1b.setting.isin(DRAWS)].assign(labels=lambda f: "1B, " + f.setting.map(DRAWS))])
    wrong = wrong[wrong.type.isin(RARE)]
    precision = wrong.pivot_table(index=["labels", "type"], columns="method", values="precision")[METHODS]
    precision.loc[("lowest", ""), :] = precision.min()

    bench = benchmark_scores()
    ifnb = bench[bench.dataset.isin(["ifnb_clean", "ifnb_uni20"])].pivot_table(index="method", columns="dataset",
                                                                                 values="macro_f1")
    m1a = e1a.groupby(["method", "setting"]).macro_f1.first().unstack()
    m1b = e1b[e1b.setting.isin(DRAWS)].groupby(["method", "setting"]).macro_f1.first().unstack()
    clean_1b = summary_1b[summary_1b.dataset == CLEAN_1B].set_index("method").macro_f1
    macro = pd.DataFrame({
        ("IFNB blood cells (benchmark)", "clean"): ifnb["ifnb_clean"],
        ("IFNB blood cells (benchmark)", "20% wrong"): ifnb["ifnb_uni20"],
        ("CITE-seq, capped at 300 (1A)", "clean"): m1a["citeseq_clean"],
        ("CITE-seq, capped at 300 (1A)", "20% wrong"): m1a["citeseq_noise20"],
        ("CITE-seq, capped at 1,000 (1B)", "clean"): clean_1b,
        ("CITE-seq, capped at 1,000 (1B)", "draw 1"): m1b["citeseq_cap1000_uni20"],
        ("CITE-seq, capped at 1,000 (1B)", "draw 2"): m1b["citeseq_cap1000_uni20b"]}).loc[METHODS]

    checks = []
    for (setting, t), g in e1a[e1a.type.isin(RARE) & e1a.in_rule].groupby(["setting", "type"], sort=False):
        g = g.set_index("method")
        checks.append({"check": "1A, " + ("clean" if setting == "citeseq_clean" else "20% wrong"), "type": t,
                       "recall margin": g.recall["Rarebit"] - g.recall[["scANVI", "CellTypist"]].max(),
                       "F1 margin": g.f1["Rarebit"] - g.f1[["scANVI", "CellTypist"]].max()})
    rule_1b = _read("exp1B/rule/rule.csv")
    checks += [{"check": "1B, " + DRAWS[r.setting], "type": r.type, "recall margin": r.recall_margin,
                "F1 margin": r.f1_margin} for r in rule_1b[rule_1b.in_rule].itertuples()]
    checks = pd.DataFrame(checks)
    checks["within 0.02"] = checks[["recall margin", "F1 margin"]].ge(-0.02).all(axis=1)
    return dict(hspc_calls=hspc, precision=precision, macro_f1=macro, rule_checks=checks)


# --------------------------------------------------------------------------------------------- Experiment 2
def scarce_labels() -> dict:
    """Experiment 2: few training labels. The levels set outside the preset rule in advance (3 labels per subject in
    2A, 1 label per donor in 2B; reported only) are in each table's attrs["outside the rule"]; the plots mark them *.

    recall_2a           2A: recall of a simulated type as its labels go from 75 to 3 per subject (mean of two seeds)
    recall_2a_by_seed   the same per seed
    rule_2a             2A: the preset rule at its 8 settings (Rarebit's recall and F1 minus the better tool's)
    rare_f1_2b          2B: mean F1 of the three rare blood types with all labels and at most 10, 5, 2 and 1 labels
                        per donor (mean of the titration seeds)
    recall_2b           2B: their mean recall at the same levels
    macro_f1_2b         2B: macro-F1 over all 31 types at the same levels
    rule_2b             2B: the preset rule's 21 checks (Rarebit's recall and F1 minus the better tool's)
    precision_2b        2B: Rarebit's lowest and highest rare-type precision over all levels
    """
    e2a = _read("exp2A/scores.csv")
    e2a["seed"] = e2a.setting.str.extract(r"_s(\d+)_")[0]
    share = e2a.setting.str.extract(r"__p([\d.]+)$")[0].astype(float)
    e2a["labels per subject"] = (share / 100 * 3000).round().astype(int)
    levels = sorted(e2a["labels per subject"].unique(), reverse=True)
    recall_2a = e2a.pivot_table(index="labels per subject", columns="method", values="recall")[METHODS].loc[levels]
    recall_2a.attrs["share of a subject's cells"] = dict(zip(e2a["labels per subject"], share))
    recall_2a.attrs["outside the rule"] = sorted(set(e2a.loc[~e2a.in_rule, "labels per subject"]))
    by_seed = e2a.pivot_table(index=["labels per subject", "seed"], columns="method", values="recall")[METHODS]
    rule_2a = []
    for (n, seed), g in e2a[e2a.in_rule].groupby(["labels per subject", "seed"], sort=False):
        g = g.set_index("method")
        rule_2a.append({"labels per subject": n, "seed": seed,
                        "recall margin": g.recall["Rarebit"] - g.recall[["scANVI", "CellTypist"]].max(),
                        "F1 margin": g.f1["Rarebit"] - g.f1[["scANVI", "CellTypist"]].max()})
    rule_2a = pd.DataFrame(rule_2a)
    rule_2a["passes"] = rule_2a[["recall margin", "F1 margin"]].ge(-0.02).all(axis=1)

    e2b = _read("exp2B/scores.csv")
    e2b["level"] = e2b.setting.str.extract(r"__rare(\d+)__")[0].fillna("all")
    order = ["all", "10", "5", "2", "1"]
    per_run = e2b[e2b.type.isin(RARE)].groupby(["method", "level", "setting"])

    def by_level(values):
        table = values.groupby(["level", "method"]).mean().unstack()[METHODS].loc[order]
        table.attrs["outside the rule"] = ["1"]
        return table.rename_axis("labels per donor")

    rule = _read("exp2B/rule.csv")
    rule = rule[rule.in_rule][["setting", "type", "recall_margin", "f1_margin", "passes"]].reset_index(drop=True)
    p = e2b[(e2b.method == "Rarebit") & e2b.type.isin(RARE)].precision
    return dict(recall_2a=recall_2a, recall_2a_by_seed=by_seed, rule_2a=rule_2a, rare_f1_2b=by_level(per_run.f1.mean()),
                recall_2b=by_level(per_run.recall.mean()), macro_f1_2b=by_level(per_run.macro_f1.first()),
                rule_2b=rule, precision_2b=(p.min(), p.max()))


# --------------------------------------------------------------------------------------------- Experiment 3
# labels as in the report's Figure 4; 3B was scored against 3A's retrained default (B0), 3C against its own (B0s)
CHANGES = {"D": ("Deeper MLPs, 4 layers", "3A", "A2", "B0"), "D6": ("Six layers of 512", "3B", "D6", "B0"),
           "H6": ("Same, parent head", "3B", "H6", "B0"), "R1": ("Balanced final layer", "3C", "R1", "B0s")}
GUARDS = {"ifnb_nbr20": "IFNB, similar-type swaps", "ifnb_uni20": "IFNB, random swaps",
          "citeseq_noise20": "CITE-seq, 20% wrong labels", "sims_noisy": "simulations, 20% wrong labels",
          "N": "natural rare-type precision"}


def _group(name):
    """T: the titrated simulated type (0.1% left out of the rule), P: CITE-seq, N: natural rare types; None for the
    guard-only kidney epithelial sets."""
    if "__Common_A__p" in name:
        return None if name.endswith("__p0.1") else "T"
    if name.startswith("citeseq"):
        return "P"
    if name.startswith("lake_epi"):
        return None
    return "N"


def _rules():
    rules = {}
    for f in ("3A_rules.json", "3B_rules.json", "3C_rules.json"):
        rules.update(json.loads((RESULTS / "exp3" / f).read_text())["variants"])
    return rules


def architecture_changes() -> pd.DataFrame:
    """Experiment 3: each change's gain in rare-type recall over the retrained default (3B: 3A's), by data group
    (titration: 2A's simulated type, 8 sets; CITE-seq: 2 sets; natural rare types: 11 sets; each a mean over its sets
    and three seed sets), the rule gain (the groups' mean) with its lowest and highest seed set, the +0.020 bar,
    whether it was kept, and the guards it failed."""
    rules, rows = _rules(), []
    for key, (label, part, arm, base) in CHANGES.items():
        w = _read(f"exp3/{part}_scores.csv").pivot_table(index=["set", "root"], columns="arm", values="rare_recall")
        d = (w[arm] - w[base]).rename("gain").reset_index()
        d["group"] = d.set.map(_group)
        d = d.dropna(subset=["group"])
        groups = d.groupby(["group", "set"]).gain.mean().groupby("group").mean()
        roots = d.groupby(["root", "group"]).gain.mean().unstack()[["T", "P", "N"]].mean(axis=1)
        failed = []
        for part_name, rule_part in rules[key]["parts"].items():
            if part_name.startswith("H"):   # the guard parts of the rule
                failed += [GUARDS.get(it["key"], it["key"]) for it in rule_part.get("items", []) if not it["met"]]
        rows.append({"change": label, "experiment": part, "titration": groups["T"], "CITE-seq": groups["P"],
                     "natural": groups["N"], "rule gain": groups[["T", "P", "N"]].mean(),
                     "lowest seed set": roots.min(), "highest seed set": roots.max(),
                     "bar": rules[key]["parts"]["K1"]["limit"], "kept": rules[key]["kept"],
                     "failed guards": "; ".join(failed)})
    return pd.DataFrame(rows).set_index("change")


def other_changes() -> pd.DataFrame:
    """Experiment 3's other changes: CVAE features (3A, G), class weights of unit length (3C, R2) and a
    semi-supervised first CVAE (on 2B's titration)."""
    rules = _rules()
    semi = json.loads((RESULTS / "exp3" / "semisupervised_summary.json").read_text())
    rows = [("CVAE latent code and error as inputs (3A, G)", rules["G"]["delta"], rules["G"]["kept"]),
            ("class weights normalized to unit length (3C, R2)", rules["R2"]["delta"], rules["R2"]["kept"]),
            ("semi-supervised first CVAE (2B's titration)", semi["parts"]["S1"]["value"], not semi["failing"])]
    return pd.DataFrame(rows, columns=["change", "gain in rare-type recall", "kept"]).set_index("change")


# ------------------------------------------------------------------------------------------------ the release
def release() -> pd.DataFrame:
    """The release step: the share of cells released as their type and the error among them, with clean labels
    (Experiment 3's retrained default), with 20% wrong labels (1B) and on stimulated cells after training on
    unstimulated ones (IFNB transfer). All under the every-donor bound, the default calibration since 1.1.0 (on the
    transfer test 1.0.0's held-out calibration released 81.3% of cells, 13.3% of them wrong: transfer_release.csv)."""
    default = _read("exp3/3A_scores.csv")
    default = default[default.arm == "B0"].groupby("set")[["released", "error_released"]].mean()
    described = _read("exp1B/describe/describe_release.csv")
    transfer = _read("benchmark/transfer_release.csv")
    transfer = transfer[(transfer.method == "nbcvae") & (transfer.calibration == "every_donor_bound")].iloc[0]
    rows = [(name, default.loc[s].released, default.loc[s].error_released)
            for name, s in (("IFNB, clean labels", "ifnb_clean"), ("CITE-seq, clean labels", "citeseq_clean"))]
    for r in described[described.method == "Rarebit"].itertuples():
        if r.dataset in DRAWS:   # nothing released: no error to report
            error = r.error_among_released if r.released_share > 0 else float("nan")
            rows.append((f"CITE-seq, 20% wrong labels ({DRAWS[r.dataset]})", r.released_share, error))
    rows.append(("IFNB transfer: trained unstimulated, tested stimulated", transfer.released, transfer.error_released))
    return pd.DataFrame(rows, columns=["test", "released as their type", "wrong among them"]).set_index("test")
