"""Label-noise estimation, noise-aware calibration and in-fold label cleaning, by confident learning.

From held-out probabilities and the observed labels (Northcutt, Jiang and Chuang 2021, JAIR 70:1373): each class's
threshold is its mean probability over the cells labeled with it; a cell's confident label is its most probable class
among those reaching their threshold; counting cells by observed and confident label gives the noise rate and the
transition matrix (how often each true type carries each observed label); a cell is flagged when its confident label
differs from its observed label.

Used for noise-aware calibration (temperature and thresholds corrected for label noise) and for fold exclusions
(flagged development cells left out of the final fits: rarebit clean, then rarebit train --fold-exclusions).
Confident learning also counts the model's own confident mistakes as noise, so the correction is used only at an
estimated noise rate of GUARD (0.05) or more, and with a weak model it still releases too much (six-type simulation:
on target at 88% to 97% accuracy, 12% to 17% true error at 79% to 84%).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rarebit.errors import InputError
from rarebit.temperature import clip_normalize

GUARD = 0.05
FLOOR = 1e-12
SCHEMA = "rarebit.noise.v1"


def _normalize(p):
    return clip_normalize(p, FLOOR)


def confident_learning(probability, observed, n_classes):
    """Confident labels, flags, and the calibrated count of cells by observed and confident label."""
    p = _normalize(probability)
    y = np.asarray(observed, int)
    k = int(n_classes)
    thresholds = np.array([p[y == j, j].mean() if (y == j).any() else 1.0 for j in range(k)])
    above = p >= thresholds[None, :] - 1e-12  # a mean of equal values can round above them
    has = above.any(1)
    confident = np.where(above, p, -1.0).argmax(1)
    confident = np.where(has, confident, y)
    joint = np.zeros((k, k))
    np.add.at(joint, (y[has], confident[has]), 1.0)
    observed_counts = np.bincount(y, minlength=k).astype(float)
    row = joint.sum(1)
    joint = joint * np.where(row > 0, observed_counts / np.maximum(row, 1.0), 0.0)[:, None]
    flags = has & (confident != y)
    return dict(thresholds=thresholds, confident=confident, flags=flags, joint=joint)


def noise_model(probability, observed, n_classes):
    """The estimated noise rate and the transition matrix (true type by observed label); unseen classes keep their
    own label."""
    cl = confident_learning(probability, observed, n_classes)
    joint = cl["joint"]
    total = joint.sum()
    k = int(n_classes)
    if total <= 0:
        return dict(rate=0.0, transition=np.eye(k), **cl)
    q = joint / total
    rate = float(1.0 - np.trace(q))
    col = q.sum(0)  # by confident (true) class
    transition = np.eye(k)
    seen = col > 0
    transition[seen] = (q[:, seen] / col[seen]).T
    return dict(rate=rate, transition=transition, **cl)


def parent_transition(transition, class_weights, parent_index, n_parents):
    """The transition matrix summed up to parent groups, each true class weighted by class_weights."""
    t = np.asarray(transition, float)
    w = np.asarray(class_weights, float)
    pi = np.asarray(parent_index, int)
    out = np.zeros((n_parents, n_parents))
    for a in range(n_parents):
        members = np.flatnonzero(pi == a)
        mass = w[members].sum()
        if mass <= 0:
            out[a, a] = 1.0
            continue
        for b in range(n_parents):
            out[a, b] = (w[members, None] * t[np.ix_(members, np.flatnonzero(pi == b))]).sum() / mass
    return out


def fit_noise_aware_temperature(probability, observed, donors, transition, *, minimum=0.25, maximum=4.0,
                                grid_size=121):
    """One temperature minimizing the donor-class-weighted forward-corrected log loss (Patrini et al. 2017)."""
    from rarebit.temperature import donor_class_weights

    p = _normalize(probability)
    y = np.asarray(observed, int)
    w = donor_class_weights(y, np.asarray(donors, str))
    logits = np.log(p)
    best = None
    rows = []
    for tau in np.exp(np.linspace(np.log(minimum), np.log(maximum), grid_size)):
        s = logits / tau
        s -= s.max(1, keepdims=True)
        q = np.exp(s)
        q /= q.sum(1, keepdims=True)
        noisy = q @ transition
        loss = float(np.sum(w * -np.log(np.clip(noisy[np.arange(len(y)), y], 1e-8, 1.0))))
        rows.append(dict(temperature=float(tau), loss=loss))
        if best is None or loss < best[1] - 1e-12:
            best = (float(tau), loss)
    return dict(temperature=best[0], loss=best[1], method="forward_corrected_log_loss", grid=rows)


def corrected_core_fit(probability, observed, donors, transition, *, target_error=0.1, minimum_calls=12,
                       minimum_donors=2, minimum_calls_per_donor=0, donor_error_aggregation="mean"):
    """empirical_core_fit with each donor's error corrected for label noise: clip((d - rho) / (1 - rho - tbar), 0, 1),
    with d the donor's disagreement with the observed labels, rho = 1 - t[c, c] and tbar the largest t[j, c] of another
    class j (conservative). Without noise this is the uncorrected error; with a weak model it is too low (module
    docstring).
    """
    from rarebit.thresholds import SCHEMA as CORE_SCHEMA, threshold_donor_counts

    p = _normalize(probability)
    y = np.asarray(observed, int)
    d = np.asarray(donors, str)
    t = np.asarray(transition, float)
    k = p.shape[1]
    pred, conf = p.argmax(1), p.max(1)
    names, codes = np.unique(d, return_inverse=True)
    wrong = (pred != y).astype(float)
    fits = []
    for c in range(k):
        rho = 1.0 - t[c, c]
        tbar = float(np.max(np.delete(t[:, c], c))) if k > 1 else 0.0
        denom = max(1.0 - rho - tbar, 1e-6)
        rows = []
        for threshold, calls, n_d, w_d in threshold_donor_counts(pred, conf, wrong, codes, len(names), c):
            have = n_d > 0
            if calls < minimum_calls or have.sum() < minimum_donors:
                continue
            if n_d[have].min() < minimum_calls_per_donor:
                continue
            raw = w_d[have] / n_d[have]  # each donor's disagreement with the observed labels
            errors = np.clip((raw - rho) / denom, 0.0, 1.0)
            error = float(np.max(errors) if donor_error_aggregation == "worst" else np.mean(errors))
            rows.append(dict(threshold=float(threshold), calls=int(calls), donor_count=int(have.sum()), error=error,
                             mean_donor_error=float(np.mean(errors)), worst_donor_error=float(np.max(errors)),
                             observed_label_error=float(np.max(raw) if donor_error_aggregation == "worst"
                                                        else np.mean(raw))))
        feasible = [r for r in rows if r["error"] <= target_error]
        fits.append(max(feasible, key=lambda r: (r["calls"], -r["error"])) if feasible else None)
    return dict(schema=CORE_SCHEMA, class_fits=fits, target_error=target_error, calibration_donors=sorted(set(d)),
                finite_sample_risk_guarantee=False,
                authority="independent_threshold_block_noise_corrected_donor_error",
                donor_error_aggregation=donor_error_aggregation, minimum_calls_per_donor=minimum_calls_per_donor,
                infeasible_policy="empty_core_for_unsupported_class")


def noise_summary(model):
    t = np.asarray(model["transition"])
    return dict(schema=SCHEMA, estimated_noise_rate=model["rate"], guard=GUARD,
                noise_aware=bool(model["rate"] >= GUARD), flagged=int(np.sum(model["flags"])),
                rows=int(len(model["flags"])), transition_diagonal=np.diag(t).round(4).tolist())


def stable_digest(values) -> str:
    return hashlib.sha256(json.dumps(sorted(map(str, values))).encode()).hexdigest()


def suspect_report(contract, predictions, *, method=None, withheld_class=None):
    """Per-cell suspect-label report from held-out predictions (rarebit suspects).

    predictions: a table with cell_barcode and p_<class> columns, one row per cell, from models that never saw its donor
    (library_predictions.csv.gz, or a run's predictions.csv.gz with method). Returns the per-cell table and a
    summary with the estimated noise rate and the transition matrix. A class the predictions were trained without
    (rarebit train --withheld-class) is left out: give it as withheld_class, or it is the one class of the contract
    with no p_<class> column. When the table predicts only some conditions' cells (a run trained with
    --test-condition), the labeled cells of those conditions are scored.
    """
    import pandas as pd

    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.evaluation import read_predictions

    # names as written: cells "0", "0001" or "NA" are names, not numbers or missing values
    p = read_predictions(predictions, low_memory=False)
    if "method" in p:
        methods = sorted(set(p.method))
        if method is None:
            raise InputError(f"The table holds several methods ({methods}); choose one with method= (--method).")
        if method not in methods:
            raise InputError(f"method (--method) {method!r} is not in {predictions}; its methods are {methods}")
        p = p[(p.method == method) & (p.get("scenario", "clean") == "clean")]
    elif method is not None:
        raise InputError(f"{predictions} has no method column, so method (--method) {method!r} does not apply")
    repeated = p.cell_barcode[p.cell_barcode.duplicated()].unique()
    if len(repeated):
        shown = ", ".join(map(repr, repeated[:5])) + (", ..." if len(repeated) > 5 else "")
        raise InputError(f"{predictions}: {len(repeated)} cell(s) have more than one row ({shown}); give one held-out "
                         "prediction per cell")
    all_classes = json.loads(Path(contract).read_text())["classes"]
    if withheld_class is None:
        absent = [c for c in all_classes if f"p_{c}" not in p.columns]
        if len(absent) > 1:
            raise InputError(f"The predictions have no probability column for {absent}; at most one class can be "
                             "withheld.")
        withheld_class = absent[0] if absent else None
    elif withheld_class not in all_classes:
        raise InputError(f"withheld class (--withheld-class) {withheld_class!r} is not a class of the dataset "
                         f"contract; its classes are {all_classes}")
    data = load_benchmark(contract, withheld_class=withheld_class)
    classes = list(data["registry"].classes)
    p = p.set_index("cell_barcode")
    labeled = data["fit_eligible"]
    # a run trained with --test-condition predicts that condition's cells only: score the labeled cells of the
    # conditions the table predicts
    conditions = sorted(set(data["condition"][pd.Index(data["cells"]).isin(p.index)]))
    left_out = sorted(set(data["condition"][labeled]) - set(conditions)) if conditions else []
    if left_out:
        labeled = labeled & np.isin(data["condition"], conditions)
    cells = data["cells"][labeled]
    missing = set(cells) - set(p.index.astype(str))
    if missing:
        raise InputError(f"{len(missing)} labeled cells have no prediction.")
    p = p.loc[cells]
    probability = p[[f"p_{c}" for c in classes]].to_numpy()
    observed = data["y"][labeled]
    model = noise_model(probability, observed, len(classes))
    pn = _normalize(probability)
    rows = np.arange(len(observed))
    names = np.asarray(classes)
    table = pd.DataFrame(dict(cell_barcode=cells, donor_id=data["donors"][labeled],
                              observed_label=names[observed], suggested_label=names[model["confident"]],
                              p_observed=pn[rows, observed].round(4),
                              p_suggested=pn[rows, model["confident"]].round(4), flagged=model["flags"]))
    summary = dict(noise_summary(model), classes=classes,
                   flagged_by_observed_label=table[table.flagged].observed_label.value_counts().to_dict(),
                   transition_true_by_observed=np.round(model["transition"], 4).tolist(),
                   method="confident_learning_held_out_predictions", predictions=str(predictions),
                   prediction_method=method, withheld_class=withheld_class,
                   **({"conditions": conditions} if left_out else {}))
    return table.sort_values(["flagged", "p_suggested"], ascending=[False, False]), summary
