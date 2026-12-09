"""Release thresholds and the hierarchical release.

Per type, the most inclusive confidence threshold whose donor error is at most the target (empirical, not a
distribution-free guarantee); each call is then released as its type, as its parent group only, or sent to review.
"""

from __future__ import annotations
import math

import numpy as np

from rarebit.temperature import normalize_probabilities


SCHEMA = "rarebit.rare_tissue_cvae.v3"


def weighted_quantile(values, weights, level):
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    if (len(v) != len(w) or not len(v) or not np.isfinite(v).all() or not np.isfinite(w).all()
            or (w < 0).any() or w.sum() <= 0):
        raise ValueError("Invalid weighted quantile.")
    order = np.argsort(v, kind='stable')
    cum = np.cumsum(w[order]) / w.sum()
    return float(v[order[min(int(np.searchsorted(cum, level, side='left')), len(v) - 1)]])


def empirical_screen_fit(probability, labels, donors, classes, *, alpha=.1):
    """Per class, a threshold on one minus the labeled class's probability (the 1 - alpha quantile), each donor
    weighted equally."""
    p = normalize_probabilities(probability)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    if p.shape != (len(y), len(classes)) or len(d) != len(y):
        raise ValueError("Unaligned screen fit.")
    scores = 1 - p[np.arange(len(y)), y]
    result = []
    conservative = []
    support = []
    for c in range(len(classes)):
        idx = np.flatnonzero(y == c)
        names = sorted(set(d[idx]))
        support.append(len(names))
        if not len(idx):
            result.append(1.)
            conservative.append(1.)
            continue
        weights = np.zeros(len(idx))
        for donor in names:
            mask = d[idx] == donor
            weights[mask] = 1 / (len(names) * mask.sum())
        result.append(weighted_quantile(scores[idx], weights, 1 - alpha))
        maxima = sorted(float(scores[idx[d[idx] == donor]].max()) for donor in names)
        rank = math.ceil((len(maxima) + 1) * (1 - alpha))
        conservative.append(maxima[rank - 1] if rank <= len(maxima) else 1.)
    return dict(schema=SCHEMA, classes=list(classes), alpha=alpha, class_thresholds=result,
                donor_block_thresholds=conservative, class_donor_support=support,
                calibration_donors=sorted(set(d)), method='donor_equal_empirical_class_screen',
                finite_sample_risk_guarantee=False,
                conservative_diagnostic_assumption='exchangeable_new_donor_blocks_with_matching_class_support')


def empirical_screen_apply(probability, fitted, *, conservative=False):
    p = normalize_probabilities(probability)
    threshold = np.asarray(fitted['donor_block_thresholds' if conservative else 'class_thresholds'])
    mask = (1 - p) <= threshold[None, :]
    # the top class is always in the set, even if no class passes
    raw_size = mask.sum(axis=1)
    mask[np.arange(len(p)), p.argmax(axis=1)] = True
    return mask, raw_size


THRESHOLD_GRID = np.linspace(.5, .995, 100)


def threshold_donor_counts(prediction, confidence, wrong, donor_codes, n_donors, c):
    """For class c, at each threshold of THRESHOLD_GRID: the threshold, the number of cells called c with at least
    that confidence, and per donor (in donor_codes order) those calls and how many of them are wrong.

    Cells called c are sorted by confidence once, so each threshold costs one count over those cells only."""
    idx = np.flatnonzero(prediction == c)
    order = np.argsort(-confidence[idx], kind="stable")
    idx = idx[order]
    ascending = confidence[idx][::-1]
    for threshold in THRESHOLD_GRID:
        calls = len(idx) - int(np.searchsorted(ascending, threshold, side="left"))
        chosen = donor_codes[idx[:calls]]
        yield (threshold, calls, np.bincount(chosen, minlength=n_donors),
               np.bincount(chosen, weights=wrong[idx[:calls]], minlength=n_donors))


def empirical_core_fit(probability, labels, donors, *, target_error=.1,
                       minimum_calls=12, minimum_donors=2,
                       minimum_calls_per_donor=0, donor_error_aggregation='mean'):
    """Per class, the most inclusive confidence threshold whose donor error (mean, or worst, over the donors with
    calls) is at most target_error, with enough calls and donors."""
    p = normalize_probabilities(probability)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    prediction = p.argmax(axis=1)
    confidence = p.max(axis=1)
    if donor_error_aggregation not in {'mean', 'worst'}:
        raise ValueError('Unknown donor error aggregation.')
    names, codes = np.unique(d, return_inverse=True)  # sorted donor names, as sorted(set(...)) gives them
    wrong = (prediction != y).astype(float)
    fits = []
    for c in range(p.shape[1]):
        rows = []
        for threshold, calls, n_d, w_d in threshold_donor_counts(prediction, confidence, wrong, codes, len(names), c):
            have = n_d > 0
            if calls < minimum_calls or have.sum() < minimum_donors:
                continue
            if n_d[have].min() < minimum_calls_per_donor:
                continue
            errors = w_d[have] / n_d[have]  # each donor's share of wrong calls, in donor-name order
            error = float(np.max(errors) if donor_error_aggregation == 'worst' else np.mean(errors))
            rows.append(dict(threshold=float(threshold), calls=int(calls),
                             donor_count=int(have.sum()), error=error, mean_donor_error=float(np.mean(errors)),
                             worst_donor_error=float(np.max(errors))))
        feasible = [r for r in rows if r['error'] <= target_error]
        fits.append(max(feasible, key=lambda r: (r['calls'], -r['error'])) if feasible else None)
    return dict(schema=SCHEMA, class_fits=fits, target_error=target_error,
                calibration_donors=sorted(set(d)), finite_sample_risk_guarantee=False,
                authority='independent_threshold_block_empirical_donor_equal_error',
                donor_error_aggregation=donor_error_aggregation, minimum_calls_per_donor=minimum_calls_per_donor,
                infeasible_policy='empty_core_for_unsupported_class')


def empirical_core_apply(probability, fitted):
    p = normalize_probabilities(probability)
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    keep = np.zeros(len(p), bool)
    for c, row in enumerate(fitted['class_fits']):
        if row is not None:
            keep |= (pred == c) & (conf >= row['threshold'])
    return keep


def parent_probabilities(probability, classes, parent_by_class):
    p = normalize_probabilities(probability)
    parents = sorted({parent_by_class[c] for c in classes})
    out = np.zeros((len(p), len(parents)), float)
    for c, name in enumerate(classes):
        out[:, parents.index(parent_by_class[name])] += p[:, c]
    return out, parents


def hierarchical_release(
    probability, classes, parent_by_class, broad_core, parent_core, novelty_flag
):
    """Release each cell as its class, as its parent only, or for review (resolution and identity)."""
    p = normalize_probabilities(probability)
    parent, parents = parent_probabilities(p, classes, parent_by_class)
    candidate = np.asarray(classes)[p.argmax(1)]
    parent_candidate = np.asarray(parents)[parent.argmax(1)]
    # at an exact tie between parent groups the top class's parent can differ from the parent candidate (the one
    # the parent threshold was checked on); such a cell is not released as its class
    parent_of_class = np.asarray([parents.index(parent_by_class[c]) for c in classes])
    same_parent = parent_of_class[p.argmax(1)] == parent.argmax(1)
    broad = (
        np.asarray(broad_core, bool)
        & np.asarray(parent_core, bool)
        & ~np.asarray(novelty_flag, bool)
        & same_parent
    )
    fallback = (
        (~broad) & np.asarray(parent_core, bool) & ~np.asarray(novelty_flag, bool)
    )
    return dict(
        identity=np.where(
            broad, candidate, np.where(fallback, parent_candidate, "Unresolved")
        ),
        resolution=np.where(
            broad,
            "broad_identity",
            np.where(fallback, "parent_only", "review_required"),
        ),
        broad_qualified=broad,
        parent_only=fallback,
        review_required=~(broad | fallback),
        broad_candidate=candidate,
        parent_candidate=parent_candidate,
        review_reason=np.where(
            novelty_flag,
            "latent_or_count_residual_atypicality",
            np.where(
                ~np.asarray(parent_core, bool),
                "parent_confidence_not_qualified",
                np.where(
                    ~np.asarray(broad_core, bool), "broad_identity_not_qualified", ""
                ),
            ),
        ),
    )
