"""Helpers the experiments' scorers import: label variants, a tuned logistic baseline and scoring.

Everything here sits on top of the ``nbcvae`` package and never changes it:

- ``corrupt_labels`` and ``marker_anchors`` make *variants* of a prepared dataset: the same counts with different
  training labels (``observed_label``), while scoring always uses the true labels (``reference_label``);
- ``tuned_logistic`` is a logistic-regression baseline: regularization, class weighting and scaling tuned on the
  same inner donor folds the NB-CVAE uses;
- ``score``, ``per_class_f1``, ``expected_calibration_error`` and ``coverage_curve`` score a table of calls.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

EXCLUDED = "Unassigned (excluded)"
UNASSIGNED = "unassigned"
NOISE_SEED = 11  # the seed of the benchmark's IFNB noise sets, so the corrupted labels are the same cells
FLOOR = 1e-8


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------


def lognorm(x, scale: float = 1e4):
    """log1p counts per 10,000 (CSR in, CSR out)."""
    x = sparse.csr_matrix(x, dtype=np.float64, copy=True)
    lib = np.asarray(x.sum(1)).ravel()
    x = x.multiply(scale / np.maximum(lib, 1)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def read_dataset(dataset_dir):
    """The prepared dataset (``counts.h5ad``) and its contract."""
    import anndata as ad

    d = Path(dataset_dir)
    return ad.read_h5ad(d / "counts.h5ad"), json.loads((d / "dataset_contract.json").read_text())


def write_variant(dataset_dir, out_dir, observed, *, name: str, note: dict, readout_eligible=None) -> Path:
    """Copy a prepared dataset with new training labels; return the new contract path.

    Only ``observed_label`` (and optionally ``readout_eligible``) changes. ``reference_label`` keeps the true label,
    which the harness uses for scoring only.
    """
    from nbcvae.stacked_cvae.artifacts import digest

    a, contract = read_dataset(dataset_dir)
    a.obs["observed_label"] = pd.Categorical(np.asarray(observed, dtype=str))
    if readout_eligible is not None:
        a.obs["readout_eligible"] = np.asarray(readout_eligible, bool)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out / "counts.h5ad", compression="gzip")
    contract.update(dataset=name, counts_path="counts.h5ad", counts_sha256=digest(out / "counts.h5ad"),
                    variant=note)
    path = out / "dataset_contract.json"
    path.write_text(json.dumps(contract, indent=1, default=str) + "\n")
    return path


# ---------------------------------------------------------------------------------------------------------------
# label noise
# ---------------------------------------------------------------------------------------------------------------


def neighbor_classes(counts, labels) -> dict:
    """Each class's most similar other class: cosine similarity of mean log1p CP10K profiles over all genes."""
    xn = lognorm(counts)
    labels = np.asarray(labels, str)
    classes = sorted(set(labels))
    prof = np.vstack([np.asarray(xn[labels == c].mean(0)).ravel() for c in classes])
    prof /= np.linalg.norm(prof, axis=1, keepdims=True)
    sim = prof @ prof.T
    np.fill_diagonal(sim, -np.inf)
    return {c: classes[int(np.argmax(sim[i]))] for i, c in enumerate(classes)}


def corrupt_labels(truth, kind: str, level: float, *, seed: int = NOISE_SEED, neighbor: dict | None = None):
    """Flip each label with probability ``level``.

    ``kind="uniform"``: a flipped cell gets a random other class (careless or random mislabeling).
    ``kind="neighbor"``: a flipped cell gets its class's most similar class (confusable types, the harder and more
    realistic case). Same rule and seed as the benchmark's IFNB noise sets.
    """
    truth = np.asarray(truth, str)
    classes = sorted(set(truth))
    rng = np.random.default_rng(seed)
    flip = rng.random(len(truth)) < level
    noisy = truth.copy()
    for i in np.flatnonzero(flip):
        if kind == "neighbor":
            noisy[i] = neighbor[truth[i]]
        elif kind == "uniform":
            noisy[i] = rng.choice([c for c in classes if c != truth[i]])
        else:
            raise ValueError(kind)
    return noisy


# ---------------------------------------------------------------------------------------------------------------
# marker anchors (weak supervision)
# ---------------------------------------------------------------------------------------------------------------


def _pca_neighbors(counts, k: int, n_genes: int = 2000, n_pcs: int = 50, seed: int = 20260924) -> np.ndarray:
    """k nearest neighbors of every cell in a label-free PCA of the most variable genes (self excluded)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.neighbors import NearestNeighbors

    x = lognorm(counts)
    mean = np.asarray(x.mean(0)).ravel()
    var = np.asarray(x.multiply(x).mean(0)).ravel() - mean**2
    top = np.argsort(-var)[:n_genes]
    xs = x[:, top].toarray()
    xs = np.clip((xs - xs.mean(0)) / np.maximum(xs.std(0), 1e-8), -10, 10)
    pcs = TruncatedSVD(n_components=n_pcs, random_state=seed).fit_transform(xs)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pcs)
    return nn.kneighbors(pcs, return_distance=False)[:, 1:]


def marker_scores(counts, genes, programs: dict, classes, donors=None) -> pd.DataFrame:
    """Specificity-weighted mean z-score of each class's marker genes, per cell.

    A gene shared by many classes (CD3D in all T-cell types) gets a small weight, log1p(n_classes / n_using). With
    ``donors``, genes are z-scored within each donor, which removes donor-level shifts before scoring.
    """
    genes = list(map(str, genes))
    where = {g: i for i, g in enumerate(genes)}
    prog = {c: [g for g in dict.fromkeys(programs[c]) if g in where] for c in classes}
    used = sorted({g for v in prog.values() for g in v})
    n_using = {g: sum(g in prog[c] for c in classes) for g in used}
    x = lognorm(counts)[:, [where[g] for g in used]].toarray()
    z = np.zeros_like(x)
    groups = [np.arange(len(x))] if donors is None else [np.flatnonzero(donors == d) for d in np.unique(donors)]
    for idx in groups:
        b = x[idx]
        z[idx] = (b - b.mean(0)) / np.maximum(b.std(0), 1e-8)
    z = np.clip(z, -3, 6)
    col = {g: j for j, g in enumerate(used)}
    out = {}
    for c in classes:
        w = np.array([np.log1p(len(classes) / n_using[g]) for g in prog[c]])
        out[c] = z[:, [col[g] for g in prog[c]]] @ w / w.sum()
    return pd.DataFrame(out)


def marker_anchors(counts, genes, programs: dict, classes, *, donors=None, min_score: float = 0.25,
                   margin: float = 0.25, neighbor_k: int = 15, min_anchors: int = 20):
    """Anchor labels from marker genes alone (no reference labels used).

    1. ``marker_scores`` (within-donor z-scores when ``donors`` is given); 2. average each cell's scores with its
    ``neighbor_k`` nearest neighbors in a label-free PCA (smooths dropout); 3. a cell becomes an anchor for its top
    class when the top score is >= ``min_score`` and beats the runner-up by >= ``margin``; other cells are
    ``unassigned`` (never fitted, still predicted); 4. a class with fewer than ``min_anchors`` anchors takes its
    best-scoring cells so it can be trained. The defaults are the single-round setting used on IFNB.

    Returns (anchor labels, margin of the top class over the runner-up, the smoothed score table).
    """
    s = marker_scores(counts, genes, programs, classes, donors=donors)
    if neighbor_k:
        nb = _pca_neighbors(counts, neighbor_k)
        v = s.to_numpy()
        s = pd.DataFrame((v + v[nb].sum(1)) / (neighbor_k + 1), columns=s.columns)
    v = s.to_numpy()
    order = np.argsort(-v, axis=1)
    top, second = v[np.arange(len(v)), order[:, 0]], v[np.arange(len(v)), order[:, 1]]
    gap = top - second
    cls = np.asarray(classes)[order[:, 0]]
    anchor = np.where((top >= min_score) & (gap >= margin), cls, UNASSIGNED).astype(object)
    for j, c in enumerate(classes):
        have = int((anchor == c).sum())
        if have < min_anchors:
            own = v[:, j] - np.delete(v, j, axis=1).max(1)  # how much c beats every other class
            free = np.flatnonzero(anchor == UNASSIGNED)
            take = free[np.argsort(-own[free])[: min_anchors - have]]
            anchor[take] = c
    gap_c = np.where(anchor != UNASSIGNED, gap, np.nan)
    return anchor.astype(str), gap_c, s


def readout_subset(anchor, gap) -> np.ndarray:
    """Anchors in the upper half of their class's margin: the cleaner subset used to fit temperature and thresholds."""
    keep = np.zeros(len(anchor), bool)
    for c in set(anchor) - {UNASSIGNED}:
        m = anchor == c
        keep[m] = gap[m] >= np.nanmedian(gap[m])
    return keep


# ---------------------------------------------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------------------------------------------

GRID = list(product([0.001, 0.01, 0.1, 1.0, 10.0], ["donor_class", "none"], ["none", "standard"]))


def _fit_logistic(params, X, y, d, rows, k):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from nbcvae.rare_tissue_cvae import donor_class_weights

    C, wkind, skind = params
    s = StandardScaler(with_mean=False).fit(X[rows]) if skind == "standard" else None
    tf = (lambda z: s.transform(z)) if s is not None else (lambda z: z)
    w = donor_class_weights(y[rows], d[rows]) * len(rows) if wkind == "donor_class" else np.ones(len(rows))
    m = LogisticRegression(C=C, max_iter=3000)
    m.fit(tf(X[rows]), y[rows], sample_weight=w)

    def predict(Z):
        p = np.full((Z.shape[0], k), FLOOR)
        p[:, m.classes_.astype(int)] = np.clip(m.predict_proba(tf(Z)), FLOOR, None)
        return p / p.sum(1, keepdims=True)

    return predict


def tuned_logistic(contract, run_dir, *, grid=GRID, n_jobs: int = 8, folds=None, log=print,
                   noise_aware: bool = False, fold_exclusions=None, withheld_class=None,
                   threshold_rows: bool = False, training_condition=None, test_condition=None) -> pd.DataFrame:
    """Held-out-donor logistic regression with C x class weighting x scaling tuned on the inner donor folds.

    Uses the run's own folds (``donor_roles.json``) and each fold's gene panel (``simple_baseline_fit.json``), so it
    sees exactly the cells and genes the NB-CVAE saw. The grid point with the lowest donor-and-class-weighted log loss
    over the three inner folds is refitted on the development donors, calibrated on the fold's temperature and
    threshold donors exactly as the NB-CVAE is (``fit_calibration``), and predicts the test donor.
    ``noise_aware``, ``fold_exclusions`` (a ``nbcvae clean`` file) and ``withheld_class`` work as in ``nbcvae train``;
    with a withheld class, ``run_dir`` must be the matching ``--withheld-class`` run. ``threshold_rows`` also returns
    the fold's threshold-donor cells (column ``role``: test or threshold), e.g. to set novelty cut-offs.
    """
    from joblib import Parallel, delayed

    from nbcvae.rare_tissue_cvae import donor_class_weights
    from nbcvae.stacked_cvae.calibration import calibrated_prediction_frame, fit_calibration
    from nbcvae.stacked_cvae.datasets import load_benchmark
    from nbcvae.stacked_cvae.splits import indices

    from nbcvae.library import run_conditions

    run_training, run_test = run_conditions(run_dir)
    training_condition = run_training if training_condition is None else training_condition
    test_condition = run_test if test_condition is None else test_condition
    data = load_benchmark(contract, withheld_class=withheld_class, training_condition=training_condition)
    data["noise_calibration"] = bool(noise_aware)
    exclusions = {}
    if fold_exclusions is not None:
        from nbcvae.library import load_fold_exclusions

        exclusions = load_fold_exclusions(fold_exclusions, data)
    classes = list(data["registry"].classes)
    k = len(classes)
    y, d, base_elig = data["y"], data["donors"].astype(str), data["fit_eligible"]
    run = Path(run_dir)
    roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
    if folds is not None:
        roles = [r for r in roles if r["outer"] in set(folds)]
    frames = []
    for role in roles:
        elig = base_elig & ~exclusions[role["outer"]] if role["outer"] in exclusions else base_elig
        panel = np.asarray(json.loads((run / role["outer"] / "simple_baseline_fit.json").read_text())["gene_positions"])
        X = lognorm(data["counts"][:, panel])
        dev = indices(data, role["development"])
        dev = dev[elig[dev]]
        temp = indices(data, role["temperature"])
        temp = temp[data["readout_eligible"][temp]]
        thr = indices(data, role["threshold"])
        thr = thr[data["readout_eligible"][thr]]
        test = indices(data, role["test"])
        if test_condition:
            test = test[data["condition"][test] == test_condition]
        need = np.concatenate([temp, thr, test])
        inner = []
        for inn in role["inner"]:
            fit = indices(data, inn["optimize"] + inn["checkpoint"])
            ass = indices(data, inn["assess"])
            inner.append((fit[elig[fit]], ass[elig[ass]]))

        def loss(params):
            vals = []
            for fit, ass in inner:
                p = _fit_logistic(params, X, y, d, fit, k)(X[ass])
                w = donor_class_weights(y[ass], d[ass])
                vals.append(float(np.sum(w * -np.log(np.clip(p[np.arange(len(ass)), y[ass]], FLOOR, 1))) / w.sum()))
            return float(np.mean(vals))

        losses = Parallel(n_jobs=min(n_jobs, len(grid)))(delayed(loss)(g) for g in grid)
        best = grid[int(np.argmin(losses))]
        p = np.full((len(y), k), 1.0 / k)
        p[need] = _fit_logistic(best, X, y, d, dev, k)(X[need])
        cal = fit_calibration(p, data, temp, thr, classes)
        f = calibrated_prediction_frame(data, test, "logistic_tuned", "clean", p[test], cal, classes)
        f["outer"], f["chosen"] = role["outer"], json.dumps(list(best))
        if threshold_rows:
            f["role"] = "test"
            g = calibrated_prediction_frame(data, thr, "logistic_tuned", "clean", p[thr], cal, classes)
            g["outer"], g["chosen"], g["role"] = role["outer"], json.dumps(list(best)), "threshold"
            f = pd.concat([f, g], ignore_index=True)
        frames.append(f)
        log(f"{role['outer']} test={role['test']} chosen C={best[0]} weights={best[1]} scaling={best[2]}")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------


def score(frame: pd.DataFrame, *, truth: str = "reference_label", pred: str = "prediction") -> dict:
    """Pooled macro-F1 and accuracy over all cells, and macro-F1 averaged over test donors."""
    from sklearn.metrics import f1_score

    f = frame[frame[truth] != EXCLUDED]
    labs = sorted(f[truth].astype(str).unique())
    per_donor = [f1_score(g[truth].astype(str), g[pred].astype(str), labels=sorted(g[truth].astype(str).unique()),
                          average="macro") for _, g in f.groupby("donor_id")]
    return {"cells": len(f),
            "macro_f1": f1_score(f[truth].astype(str), f[pred].astype(str), labels=labs, average="macro"),
            "accuracy": float((f[truth].astype(str) == f[pred].astype(str)).mean()),
            "donor_macro_f1": float(np.mean(per_donor))}


def per_class_f1(frame: pd.DataFrame, *, truth: str = "reference_label", pred: str = "prediction") -> pd.Series:
    from sklearn.metrics import precision_recall_fscore_support

    f = frame[frame[truth] != EXCLUDED]
    labs = sorted(f[truth].astype(str).unique())
    _, _, v, _ = precision_recall_fscore_support(f[truth].astype(str), f[pred].astype(str), labels=labs,
                                                 zero_division=0)
    return pd.Series(v, index=labs)


def expected_calibration_error(p_max, correct, bins: int = 15) -> tuple[float, pd.DataFrame]:
    """ECE and the reliability table (confidence bins: mean confidence vs accuracy)."""
    p_max, correct = np.asarray(p_max, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p_max, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = which == b
        if m.any():
            rows.append({"bin": b, "confidence": p_max[m].mean(), "accuracy": correct[m].mean(), "cells": int(m.sum())})
    t = pd.DataFrame(rows)
    ece = float(np.sum(t.cells / len(p_max) * (t.confidence - t.accuracy).abs())) if len(t) else float("nan")
    return ece, t


def coverage_curve(p_max, correct, steps: int = 101) -> pd.DataFrame:
    """Error among the cells kept as the confidence threshold rises (abstain below it)."""
    p_max, correct = np.asarray(p_max, float), np.asarray(correct, bool)
    rows = []
    for t in np.linspace(0, 1, steps):
        keep = p_max >= t
        if keep.any():
            rows.append({"threshold": t, "coverage": keep.mean(), "error": 1 - correct[keep].mean()})
    return pd.DataFrame(rows)
