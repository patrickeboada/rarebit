"""Atypicality diagnostics of a call: latent typicality, depth-aware cuts on distances, and the marker review (a
stronger marker program outside the trained types)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rarebit.temperature import donor_class_weights
from rarebit.thresholds import weighted_quantile


def latent_typicality_fit(z, labels, donors, *, minimum_cells=12, n_classes=None):
    """Each class's typical latent position and spread, from training cells.

    The center is the median over donors of each donor's median, using donors with at least minimum_cells cells of
    the class; when no donor has that many but the class has, the median of all its cells; otherwise the median of
    every cell. The spread is the class's own when it has at least minimum_cells cells, else that of every cell, so
    a class never pairs the global center with its own narrow spread."""
    x = np.asarray(z, float)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    global_center = np.median(x, axis=0)
    global_scale = np.maximum(np.std(x, axis=0), .1)
    centers = []
    scales = []
    for c in range(int(y.max()) + 1 if n_classes is None else n_classes):
        enough = (y == c).sum() >= minimum_cells
        profiles = [np.median(x[(y == c) & (d == dn)], axis=0) for dn in sorted(set(d[y == c]))
                    if ((y == c) & (d == dn)).sum() >= minimum_cells]
        centers.append(np.median(profiles, axis=0) if profiles else np.median(x[y == c], axis=0) if enough
                       else global_center)
        scales.append(np.maximum(np.std(x[y == c], axis=0), .1) if enough else global_scale)
    return dict(centers=np.asarray(centers).tolist(), scales=np.asarray(scales).tolist(),
                fit_donors=sorted(set(d)), authority='latent_distance_diagnostic_not_ood_probability')


def latent_typicality_apply(z, probability, fitted):
    x = np.asarray(z, float)
    pred = np.asarray(probability).argmax(axis=1)
    centers = np.asarray(fitted['centers'])
    scales = np.asarray(fitted['scales'])
    if pred.max() >= len(centers):
        raise ValueError('Typicality registry missing a class.')
    return np.mean(((x - centers[pred]) / scales[pred]) ** 2, axis=1)


def marker_program_scores(counts, genes, programs, *, minimum_detected_genes=2):
    """Per cell, the mean log-normalized expression of each marker program (0 below minimum_detected_genes)."""
    names = list(genes)
    index = {g: i for i, g in enumerate(names)}
    library = np.asarray(counts.sum(1)).ravel()
    program_names = sorted(programs)
    if not program_names:
        # no marker programs declared: no marker evidence (the review flag stays off)
        n = counts.shape[0]
        return np.zeros((n, 0)), [], np.zeros((n, 0), int), []
    scores = []
    detected = []
    availability = []
    for name in program_names:
        members = (
            programs[name].split()
            if isinstance(programs[name], str)
            else programs[name]
        )
        pos = [index[g] for g in members if g in index]
        availability.append(
            dict(
                program=name,
                available_genes=[names[i] for i in pos],
                n_requested=len(members),
            )
        )
        if not pos:
            scores.append(np.zeros(counts.shape[0]))
            detected.append(np.zeros(counts.shape[0], int))
            continue
        block = (
            counts[:, pos].toarray()
            if sparse.issparse(counts)
            else np.asarray(counts)[:, pos]
        )
        n_detected = (block > 0).sum(1)
        value = np.log1p(block / np.maximum(library[:, None], 1) * 1e4).mean(1)
        value[n_detected < minimum_detected_genes] = 0
        scores.append(value)
        detected.append(n_detected)
    return np.vstack(scores).T, program_names, np.vstack(detected).T, availability


def unrepresented_marker_score(scores, program_names, represented_classes):
    known = np.asarray([name in set(represented_classes) for name in program_names])
    if not known.any() or known.all():
        raise ValueError(
            "Both represented and unrepresented marker programs are required."
        )
    unseen = np.flatnonzero(~known)
    best = np.asarray(scores)[:, unseen].argmax(1)
    candidate = np.asarray(program_names)[unseen[best]]
    unknown_strength = np.asarray(scores)[np.arange(len(scores)), unseen[best]]
    known_strength = np.asarray(scores)[:, known].max(1)
    return unknown_strength - known_strength, candidate


def marker_review_fit(score, labels, donors, *, quantile=0.95, minimum_margin=0.25):
    w = donor_class_weights(labels, donors)
    threshold = max(float(minimum_margin), weighted_quantile(score, w, quantile))
    return dict(
        threshold=threshold,
        quantile=quantile,
        minimum_margin=minimum_margin,
        fit_donors=sorted(set(map(str, donors))),
        authority="fixed_marker_prior_empirical_review_signal",
        prior_for_unrepresented_lineage_available=True,
        novel_identity_naming=False,
        risk_guarantee=False,
    )


def depth_aware_novelty_fit(distance, library, labels, donors, *, quantile=0.95):
    """Distance thresholds per sequencing-depth tertile.

    A tertile with fewer than 30 cells or 2 donors falls back to the largest distance (at least the overall
    threshold)."""
    score = np.asarray(distance, float)
    lib = np.asarray(library, float)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    weights = donor_class_weights(y, d)
    edges = [weighted_quantile(np.log1p(lib), weights, q) for q in [1 / 3, 2 / 3]]
    bins = np.searchsorted(edges, np.log1p(lib), side="right")
    rows = []
    global_threshold = weighted_quantile(score, weights, quantile)
    for b in range(3):
        mask = bins == b
        enough = mask.sum() >= 30 and len(set(d[mask])) >= 2
        rows.append(
            dict(
                depth_bin=b,
                threshold=(
                    weighted_quantile(
                        score[mask], donor_class_weights(y[mask], d[mask]), quantile
                    )
                    if enough
                    else max(float(score.max()), global_threshold)
                ),
                n_cells=int(mask.sum()),
                donor_support=len(set(d[mask])),
                supported=enough,
            )
        )
    return dict(
        log_library_edges=edges,
        bins=rows,
        quantile=quantile,
        fit_donors=sorted(set(d)),
        authority="empirical_depth_stratified_distance_diagnostic",
        ood_probability=False,
    )


def depth_aware_novelty_apply(distance, library, fitted):
    b = np.searchsorted(
        fitted["log_library_edges"], np.log1p(np.asarray(library, float)), side="right"
    )
    thresholds = np.asarray([r["threshold"] for r in fitted["bins"]])[b]
    return np.asarray(distance) > thresholds
