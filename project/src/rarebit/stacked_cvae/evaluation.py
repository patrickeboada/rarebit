"""Per-donor and per-class metrics of the predictions; doublet mixtures and unknown types are scored apart."""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from rarebit.prepare import EXCLUDED  # the label of cells that are never fitted

# the columns of the two tables of prediction_tables, for a frame without a labeled cell
CLASS_COLUMNS = ["scenario", "method", "donor_id", "class_name", "n_truth", "weighted_truth", "weighted_calls",
                 "weighted_true_calls", "precision", "recall", "f1", "n_core_calls", "core_error_weight",
                 "core_call_weight", "n_strict_calls", "strict_error_weight", "strict_call_weight", "main_support"]
DONOR_COLUMNS = ["scenario", "method", "donor_id", "n_cells", "balanced_accuracy", "macro_f1",
                 "all_group_balanced_accuracy", "all_group_log_loss", "all_group_brier", "all_group_ece",
                 "core_coverage", "core_error_mass", "strict_core_coverage", "strict_core_error_mass",
                 "review_fraction", "parent_accuracy"]
# the columns of a prediction table that hold names (of cells, donors, conditions, classes, parent groups, methods or
# scenarios): read_predictions reads them as text
TEXT_COLUMNS = ("cell_barcode", "donor_id", "condition", "reference_label", "observed_label", "method", "scenario",
                "prediction", "screen_set", "resolution", "released_label", "parent_candidate", "mixture_source_a",
                "mixture_source_b")


# what pandas.read_csv reads as a missing value by default
MISSING_VALUES = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
                  "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]


def read_text_columns(path, text_columns, **kwargs):
    """A CSV table with its text_columns as written, so that a name such as "NA", "None", "null" or "01" is neither a
    missing value nor a number (an empty field reads as ""), and its other columns as pandas reads them by default.
    The same with pandas 2 and 3 (pandas 3 reads "NA" as missing even through a str converter). kwargs go to
    pandas.read_csv."""
    columns = list(pd.read_csv(path, nrows=0).columns)
    if kwargs.get("usecols") is not None:
        columns = [c for c in columns if c in set(kwargs["usecols"])]
    text = [c for c in columns if c in text_columns]
    return pd.read_csv(path, dtype={c: object for c in text}, keep_default_na=False,
                       na_values={c: MISSING_VALUES for c in columns if c not in text}, **kwargs)


def read_predictions(path, **kwargs):
    """A prediction table as written: its TEXT_COLUMNS as text (read_text_columns), numeric columns as pandas reads
    them. kwargs go to pandas.read_csv."""
    return read_text_columns(path, TEXT_COLUMNS, **kwargs)


def prediction_tables(frame, classes):
    """Per-class and per-donor metric tables; every class is kept, even with no calls or few cells.

    Cells without a usable label (reference label EXCLUDED) are left out, as in the library's pooled metrics: a call
    on such a cell is neither right nor wrong. A class whose cells in a donor all have zero sampling weight has no
    weight in that donor's log loss, Brier score, balanced accuracy and balanced shares (ECE, coverage, review
    fraction, parent accuracy)."""
    frame = frame[frame.reference_label.astype(str) != EXCLUDED]
    rows = []
    donor_rows = []
    for (scenario, method, donor), part in frame.groupby(
        ["scenario", "method", "donor_id"], sort=True
    ):
        w = part.sampling_weight.to_numpy(float)
        truth = part.reference_label.to_numpy(str)
        pred = part.prediction.to_numpy(str)
        p = part[[f"p_{c}" for c in classes]].to_numpy(float)
        losses = []
        briers = []
        class_rows = []
        for c in classes:
            t = truth == c
            q = pred == c
            n = int(t.sum())
            weight = float(w[t].sum())
            calls = float(w[q].sum())
            tp = float(w[t & q].sum())
            recall = tp / weight if weight else np.nan
            precision = tp / calls if calls else np.nan
            f1 = 2 * tp / (weight + calls) if weight + calls else np.nan
            core = q & part.core.to_numpy(bool)
            strict = q & part.strict_core.to_numpy(bool)
            row = dict(
                scenario=scenario,
                method=method,
                donor_id=donor,
                class_name=c,
                n_truth=n,
                weighted_truth=weight,
                weighted_calls=calls,
                weighted_true_calls=tp,
                precision=precision,
                recall=recall,
                f1=f1,
                n_core_calls=int(core.sum()),
                core_error_weight=float(w[core & ~t].sum()),
                core_call_weight=float(w[core].sum()),
                n_strict_calls=int(strict.sum()),
                strict_error_weight=float(w[strict & ~t].sum()),
                strict_call_weight=float(w[strict].sum()),
            )
            class_rows.append(row)
            rows.append(row)
            if n and weight > 0:
                idx = classes.index(c)
                local = w[t] / w[t].sum()
                losses.append(
                    float(np.sum(local * -np.log(np.maximum(p[t, idx], 1e-12))))
                )
                briers.append(
                    float(
                        np.sum(
                            local
                            * np.sum((p[t] - np.eye(len(classes))[idx]) ** 2, axis=1)
                        )
                    )
                )
        supported = [x for x in class_rows if x["n_truth"] >= 12]
        supported_donor_ba = (
            float(np.mean([x["recall"] for x in supported])) if supported else np.nan
        )
        supported_donor_f1 = (
            float(np.mean([x["f1"] for x in supported])) if supported else np.nan
        )
        balanced = np.zeros(len(part))
        for c in classes:
            t = truth == c
            if t.any() and w[t].sum() > 0:
                balanced[t] = w[t] / w[t].sum()
        if balanced.sum():
            balanced /= balanced.sum()
        confidence = p.max(1)
        correct = pred == truth
        ece = 0.0
        bins = np.minimum((confidence * 15).astype(int), 14)
        for bin_id in range(15):
            selected = bins == bin_id
            mass = balanced[selected].sum()
            if mass:
                ece += abs(
                    float(
                        np.sum(
                            balanced[selected]
                            * (correct[selected] - confidence[selected])
                        )
                    )
                )
        core = part.core.to_numpy(bool)
        strict = part.strict_core.to_numpy(bool)
        donor_rows.append(
            dict(
                scenario=scenario,
                method=method,
                donor_id=donor,
                n_cells=len(part),
                balanced_accuracy=supported_donor_ba,
                macro_f1=supported_donor_f1,
                all_group_balanced_accuracy=float(
                    np.mean([x["recall"] for x in class_rows if x["n_truth"] > 0 and x["weighted_truth"] > 0])
                ),
                all_group_log_loss=float(np.mean(losses)),
                all_group_brier=float(np.mean(briers)),
                all_group_ece=ece,
                core_coverage=float(balanced[core].sum()),
                core_error_mass=float(balanced[core & ~correct].sum()),
                strict_core_coverage=float(balanced[strict].sum()),
                strict_core_error_mass=float(balanced[strict & ~correct].sum()),
                review_fraction=float(np.sum(balanced * part.review.to_numpy(bool))),
                parent_accuracy=float(
                    np.sum(balanced * part.parent_correct.to_numpy(bool))
                ),
            )
        )
    if not rows:  # no labeled cell to score
        return pd.DataFrame(columns=CLASS_COLUMNS), pd.DataFrame(columns=DONOR_COLUMNS)
    groups = pd.DataFrame(rows)
    donors = pd.DataFrame(donor_rows)
    # main support: the donor has 12 or more true cells of the class, as do at least 3 donors over the scenario
    support = (
        groups[groups.n_truth >= 12]
        .groupby(["scenario", "method", "class_name"])
        .donor_id.nunique()
    )
    qualified = set(support[support >= 3].index)
    groups["main_support"] = [
        (r.scenario, r.method, r.class_name) in qualified and r.n_truth >= 12
        for r in groups.itertuples()
    ]
    for i, r in donors.iterrows():
        sub = groups[
            (groups.scenario == r.scenario)
            & (groups.method == r.method)
            & (groups.donor_id == r.donor_id)
            & groups.main_support
        ]
        donors.loc[i, "balanced_accuracy"] = sub.recall.mean()
        donors.loc[i, "macro_f1"] = sub.f1.mean()
    return groups, donors


def summary_tables(combined, classes):
    """Metric tables from the combined predictions."""
    mixed = combined[combined.scenario == "synthetic_doublet_50pct"]
    mixture_rows = []
    for (method, donor), part in mixed.groupby(["method", "donor_id"]):
        pairmass = []
        both = []
        for r in part.to_dict("records"):
            a, b = r["mixture_source_a"], r["mixture_source_b"]
            pairmass.append(sum(r.get("p_" + c, 0.0) for c in {a, b}))
            screen = set(r["screen_set"].split("|"))
            both.append(a in screen and b in screen)
        mixture_rows.append(
            dict(
                method=method,
                donor_id=donor,
                n_mixtures=len(part),
                pair_probability_mass=np.mean(pairmass),
                both_sources_in_screen=np.mean(both),
                core_call_rate=part.core.mean(),
                review_rate=part.review.mean(),
            )
        )

    combined = combined[combined.scenario != "synthetic_doublet_50pct"]
    groups, donors = prediction_tables(combined, classes)

    rows = []
    for (scenario, method), part in donors.groupby(["scenario", "method"]):
        sub = groups[
            (groups.scenario == scenario)
            & (groups.method == method)
            & groups.main_support
        ]
        row = dict(
            scenario=scenario,
            method=method,
            n_units=part.donor_id.nunique(),
            balanced_accuracy=part.balanced_accuracy.mean(),
            macro_f1=part.macro_f1.mean(),
            p10_recall=sub.recall.quantile(0.1),
            all_group_balanced_accuracy=part.all_group_balanced_accuracy.mean(),
            log_loss=part.all_group_log_loss.mean(),
            brier=part.all_group_brier.mean(),
            ece=part.all_group_ece.mean(),
            core_coverage=part.core_coverage.mean(),
            core_error=part.core_error_mass.sum()
            / max(part.core_coverage.sum(), 1e-12),
            strict_core_coverage=part.strict_core_coverage.mean(),
            strict_core_error=part.strict_core_error_mass.sum()
            / max(part.strict_core_coverage.sum(), 1e-12),
            parent_accuracy=part.parent_accuracy.mean(),
            review_fraction=part.review_fraction.mean(),
        )
        rows.append(row)

    unknown = []
    # unknown = a real label outside the classes (a withheld type); cells without a usable label
    # (missing, excluded or below the class-size minimum) are neither known nor unknown
    labeled = combined[combined.reference_label.astype(str) != EXCLUDED]
    for (scenario, method, donor), part in labeled.groupby(
        ["scenario", "method", "donor_id"]
    ):
        is_unknown = ~part.reference_label.isin(classes)
        if not is_unknown.any() or is_unknown.all():
            continue
        confidence = part[[f"p_{c}" for c in classes]].max(axis=1).to_numpy()
        unknown.append(
            dict(
                scenario=scenario,
                method=method,
                donor_id=donor,
                n_unknown=int(is_unknown.sum()),
                unknown_review_recall=part.loc[is_unknown, "review"].mean(),
                known_review_rate=part.loc[~is_unknown, "review"].mean(),
                unknown_review_without_marker=part.loc[
                    is_unknown, "review_without_marker"
                ].mean(),
                unknown_confident_core_rate=part.loc[is_unknown, "core"].mean(),
                unknown_strict_core_rate=part.loc[is_unknown, "strict_core"].mean(),
                confidence_auroc=roc_auc_score(is_unknown, 1 - confidence),
                confidence_average_precision=average_precision_score(
                    is_unknown, 1 - confidence
                ),
            )
        )
    return {
        "mixture_metrics": pd.DataFrame(mixture_rows),
        "class_donor_metrics": groups,
        "donor_metrics": donors,
        "method_comparison": pd.DataFrame(rows),
        "unknown_detection": pd.DataFrame(unknown),
    }


def summarize(output, classes, folds=None):
    """Combine the folds' predictions and write the summary tables.

    Reads output/fold_*/predictions.csv.gz, or only those of folds (the folds of one rarebit library call). Names are
    read as text (read_predictions)."""
    output = Path(output)
    paths = (sorted(output.glob("fold_*/predictions.csv.gz")) if folds is None
             else sorted(output / f / "predictions.csv.gz" for f in folds))
    frames = [read_predictions(p) for p in paths]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(output / "predictions.csv.gz", index=False)
    for name, table in summary_tables(combined, classes).items():
        table.to_csv(output / f"{name}.csv", index=False)
    return int((combined.scenario != "synthetic_doublet_50pct").sum()), len(frames)
