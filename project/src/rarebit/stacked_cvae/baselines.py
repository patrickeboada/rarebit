"""Fit and replay donor-weighted logistic and centroid comparators."""

from __future__ import annotations
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from rarebit.provenance import stable_hash
from rarebit.temperature import donor_class_weights


def _log_normalized_counts(counts, selected):
    """Copy selected counts and apply the same CP10K/log1p map in fit and replay."""
    x = sparse.csr_matrix(counts[:, selected], dtype=np.float64, copy=True)
    library = np.asarray(x.sum(1)).ravel()
    x = x.multiply(1e4 / np.maximum(library, 1)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def replay_simple_baselines(counts, record, n_classes):
    """Apply saved coefficients and centroids without fitting or writing files."""
    from scipy.special import expit, softmax

    x = _log_normalized_counts(counts, record["gene_positions"])
    logits = x @ np.asarray(record["logistic_coef"]).T + np.asarray(
        record["logistic_intercept"]
    )
    values = (
        np.column_stack([1 - expit(logits[:, 0]), expit(logits[:, 0])])
        if logits.shape[1] == 1
        else softmax(logits, axis=1)
    )
    probability = np.full((x.shape[0], n_classes), 1e-8)
    probability[:, record["logistic_classes"]] = values
    probability /= probability.sum(1, keepdims=True)
    cos = (x @ np.asarray(record["normalized_centroids"]).T) / np.maximum(
        np.sqrt(np.asarray(x.power(2).sum(1)).ravel())[:, None], 1e-9
    )
    return {"logistic": probability, "centroid": softmax(cos * 10, axis=1)}


def simple_baselines(data, train, selected):
    """Fit on rows train; return predictions and a record for replay."""
    x = _log_normalized_counts(data["counts"], selected)
    weights = donor_class_weights(data["y"][train], data["donors"][train]) * len(train)
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit(x[train], data["y"][train], sample_weight=weights)
    probability = np.full((x.shape[0], len(data["registry"].classes)), 1e-8)
    probability[:, model.classes_] = model.predict_proba(x)
    probability /= probability.sum(1, keepdims=True)
    profiles = []
    for c in range(len(data["registry"].classes)):
        groups = []
        for donor in sorted(set(data["donors"][train])):
            rows = train[(data["y"][train] == c) & (data["donors"][train] == donor)]
            if len(rows):
                groups.append(np.asarray(x[rows].mean(0)).ravel())
        profiles.append(np.mean(groups, axis=0) if groups else np.zeros(x.shape[1]))
    profiles = np.asarray(profiles)
    norm = np.linalg.norm(profiles, axis=1)
    profiles /= np.maximum(norm[:, None], 1e-9)
    xn = np.sqrt(np.asarray(x.power(2).sum(1)).ravel())
    cos = (x @ profiles.T) / np.maximum(xn[:, None], 1e-9)
    exp = np.exp((cos - cos.max(1, keepdims=True)) * 10)
    centroid = exp / exp.sum(1, keepdims=True)
    return {"logistic": probability, "centroid": centroid}, dict(
        logistic_iterations=model.n_iter_.tolist(),
        gene_positions=selected.tolist(),
        fit_donors=sorted(set(data["donors"][train])),
        fit_cell_hash=stable_hash(data["cells"][train].tolist()),
        C=1.0,
        label_source="observed_label_only",
        logistic_coef=model.coef_.tolist(),
        logistic_intercept=model.intercept_.tolist(),
        logistic_classes=model.classes_.tolist(),
        normalized_centroids=profiles.tolist(),
    )
