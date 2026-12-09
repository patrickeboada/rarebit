#!/usr/bin/env python3
"""Comparator arms for the generalization benchmark, on the NB-CVAE run's own donor roles (as preregistered).

Arms
- logistic_tuned (logistic_tuned_ext: a lower C grid): LogisticRegression, C x weighting x scaling chosen on the
  three inner folds (weighted log loss).
- linsvm_tuned: LinearSVC, C x weighting x scaling chosen on the inner folds (macro-F1); probabilities = softmax of
  the decision function (temperature calibration follows, as for every arm).
- knn_pca: kNN on 50 PCs of the standardized panel, k chosen on the inner folds (macro-F1), distance-weighted.
- celltypist: CellTypist 1.7.1, feature selection on (not its default), check_expression off; all genes, log1p CP10K.
- scanvi_hvg2000, scanvi_cvae_genes: a fixed scANVI protocol (2 x 30 scVI, 20 scANVI epochs, 100-epoch query), CPU,
  on 2,000 HVGs or the fold's panel (the experiments ran scanvi_cvae_genes).
logistic/SVM/kNN use the fold's NB-CVAE gene panel (simple_baseline_fit.json gene_positions), log1p CP10K.
Tuned arms refit on all development donors' fit-eligible cells; CellTypist too. scANVI keeps the protocol's
reference (final_optimize donors).
Every arm: probabilities on temperature, threshold and test donors -> fit_calibration -> calibrated_prediction_frame.
Labels used for fitting and tuning are data['y'] (observed labels); truth is never read except by the frame builder.
Usage: python comparators.py --contract C --run RUN_DIR --out OUT --arms a b ... [--folds fold_00 ...]
"""
import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax

# Data loading, folds and calibration come from the nbcvae package; the arms are unchanged.
from nbcvae.stacked_cvae.datasets import load_benchmark  # noqa: E402
from nbcvae.stacked_cvae.splits import indices  # noqa: E402
from nbcvae.stacked_cvae.calibration import calibrated_prediction_frame, fit_calibration  # noqa: E402
from nbcvae.stacked_cvae_v2 import donor_class_weights  # noqa: E402

FLOOR = 1e-8
ARMS = ["logistic_tuned", "logistic_tuned_ext", "linsvm_tuned", "knn_pca", "celltypist", "scanvi_hvg2000",
        "scanvi_cvae_genes"]


def log(**kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kw}), flush=True)


def lognorm(x):
    x = sparse.csr_matrix(x, dtype=np.float64, copy=True)
    lib = np.asarray(x.sum(1)).ravel()
    x = x.multiply(1e4 / np.maximum(lib, 1)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def full_proba(model_classes, values, n, k):
    p = np.full((n, k), FLOOR)
    p[:, np.asarray(model_classes, int)] = np.clip(values, FLOOR, None)
    return p / p.sum(1, keepdims=True)


def wll(p, y, w):
    return float(np.sum(w * -np.log(np.clip(p[np.arange(len(y)), y], FLOOR, 1))) / np.sum(w))


def macro_f1(y, pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro"))


def weights(kind, y, d):
    if kind == "none":
        return np.ones(len(y))
    return donor_class_weights(y, d) * len(y)


def scaler(kind, xfit):
    from sklearn.preprocessing import StandardScaler
    if kind == "none":
        return lambda z: z
    s = StandardScaler(with_mean=False).fit(xfit)
    return lambda z: s.transform(z)


def fit_linear(arm, params, X, y, d, rows, k):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    C, wkind, skind = params
    tf = scaler(skind, X[rows])
    w = weights(wkind, y[rows], d[rows])
    if arm.startswith("logistic"):
        m = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
        m.fit(tf(X[rows]), y[rows], sample_weight=w)
        return lambda Z: full_proba(m.classes_, m.predict_proba(tf(Z)), Z.shape[0], k)
    m = LinearSVC(C=C, dual="auto", max_iter=10000)
    m.fit(tf(X[rows]), y[rows], sample_weight=w)

    def predict(Z):
        s = m.decision_function(tf(Z))
        if s.ndim == 1:
            s = np.column_stack([-s, s])
        return full_proba(m.classes_, softmax(s, axis=1), Z.shape[0], k)
    return predict


def fit_knn(params, X, y, rows, k):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    (nn,) = params
    s = StandardScaler(with_mean=False).fit(X[rows])
    svd = TruncatedSVD(n_components=min(50, X.shape[1] - 1), random_state=2718).fit(s.transform(X[rows]))
    m = KNeighborsClassifier(n_neighbors=nn, weights="distance").fit(svd.transform(s.transform(X[rows])), y[rows])
    return lambda Z: full_proba(m.classes_, m.predict_proba(svd.transform(s.transform(Z))), Z.shape[0], k)


GRIDS = {
    "logistic_tuned": list(product([0.001, 0.01, 0.1, 1.0, 10.0], ["donor_class", "none"], ["none", "standard"])),
    # post hoc: C hit the lower grid edge in 49/99 folds
    "logistic_tuned_ext": list(product([1e-5, 1e-4, 0.001, 0.01], ["donor_class", "none"], ["none", "standard"])),
    "linsvm_tuned": list(product([0.001, 0.01, 0.1, 1.0], ["donor_class", "none"], ["none", "standard"])),
    "knn_pca": [(5,), (15,), (30,)],
}


def tuned_arm(arm, data, X, role, dev, need, k):
    from joblib import Parallel, delayed
    y, d = data["y"], data["donors"].astype(str)
    elig = data["fit_eligible"]
    inner = []
    for inn in role["inner"]:
        fit = indices(data, inn["optimize"] + inn["checkpoint"])
        ass = indices(data, inn["assess"])
        inner.append((fit[elig[fit]], ass[elig[ass]]))

    def score(params):
        vals = []
        for fit, ass in inner:
            f = fit_knn(params, X, y, fit, k) if arm == "knn_pca" else fit_linear(arm, params, X, y, d, fit, k)
            p = f(X[ass])
            if arm.startswith("logistic"):
                vals.append(wll(p, y[ass], donor_class_weights(y[ass], d[ass])))
            else:
                vals.append(-macro_f1(y[ass], p.argmax(1)))
        return float(np.mean(vals))

    grid = GRIDS[arm]
    scores = Parallel(n_jobs=min(len(grid), 10), backend="loky")(delayed(score)(g) for g in grid)
    best = grid[int(np.argmin(scores))]
    f = fit_knn(best, X, y, dev, k) if arm == "knn_pca" else fit_linear(arm, best, X, y, d, dev, k)
    p = np.full((len(y), k), 1.0 / k)
    p[need] = f(X[need])
    return p, dict(chosen=list(best), grid=[list(g) for g in grid], inner_scores=scores)


def celltypist_arm(data, role, dev, need, k, classes):
    import anndata as ad
    import celltypist
    Xall = lognorm(data["counts"])
    genes = data["genes"]
    labels = np.asarray(classes)[data["y"][dev]]
    ref = ad.AnnData(X=Xall[dev].astype(np.float32), var=pd.DataFrame(index=genes))
    model = celltypist.train(ref, labels=labels, feature_selection=True, n_jobs=8, max_iter=1000, check_expression=False)
    q = ad.AnnData(X=Xall[need].astype(np.float32), var=pd.DataFrame(index=genes),
                   obs=pd.DataFrame(index=data["cells"][need]))
    res = celltypist.annotate(q, model=model, majority_voting=False)
    pm = res.probability_matrix.reindex(columns=classes).fillna(0.0).to_numpy(float) + FLOOR
    p = np.full((len(data["y"]), k), 1.0 / k)
    p[need] = pm / pm.sum(1, keepdims=True)
    return p, dict(n_features=int(len(model.features)), classes_in_model=list(map(str, model.cell_types)))


def scanvi_arm(data, role, k, classes, seed=2718, panel=None):
    """panel=None: 2,000 HVGs chosen on the reference (the protocol's hvg2000); else the fold's NB-CVAE gene panel
    (the cvae_genes variant, which the experiments ran)."""
    import anndata as ad
    import scanpy as sc
    import scvi
    import torch
    torch.set_num_threads(6)
    scvi.settings.seed = seed
    counts = data["counts"].tocsr()
    elig, readout = data["fit_eligible"], data["readout_eligible"]
    train = indices(data, role["final_optimize"])
    train = train[elig[train]]
    query = indices(data, role["temperature"] + role["threshold"] + role["test"])
    if panel is None:
        ref_all = ad.AnnData(X=counts[train].astype(np.float32),
                             obs=pd.DataFrame({"donor": data["donors"][train]}, index=data["cells"][train]),
                             var=pd.DataFrame(index=data["genes"]))
        sc.pp.normalize_total(ref_all, target_sum=1e4)
        sc.pp.log1p(ref_all)
        sc.pp.highly_variable_genes(ref_all, flavor="seurat", n_top_genes=2000, batch_key="donor")
        genes = np.flatnonzero(ref_all.var["highly_variable"].to_numpy())
        del ref_all
    else:
        genes = np.asarray(panel)

    def make(rows, labels):
        return ad.AnnData(X=sparse.csr_matrix(counts[rows][:, genes], dtype=np.float32),
                          obs=pd.DataFrame({"donor": pd.Categorical(data["donors"][rows]), "label": labels},
                                           index=data["cells"][rows]),
                          var=pd.DataFrame(index=data["genes"][genes]))

    ref = make(train, np.asarray(classes)[data["y"][train]])
    qry = make(query, np.full(len(query), "Unknown"))
    scvi.model.SCVI.setup_anndata(ref, batch_key="donor", labels_key="label")
    vae = scvi.model.SCVI(ref, n_layers=2, n_latent=30, gene_likelihood="nb", use_layer_norm="both",
                          use_batch_norm="none", encode_covariates=True, dropout_rate=0.2)
    vae.train(accelerator="cpu", enable_progress_bar=False)
    lvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown", labels_key="label")
    lvae.train(max_epochs=20, n_samples_per_label=100, accelerator="cpu", enable_progress_bar=False)
    scvi.model.SCANVI.prepare_query_anndata(qry, lvae)
    q = scvi.model.SCANVI.load_query_data(qry, lvae)
    q.train(max_epochs=100, plan_kwargs=dict(weight_decay=0.0), check_val_every_n_epoch=10, accelerator="cpu",
            enable_progress_bar=False)
    soft = q.predict(soft=True)
    pq = soft.reindex(columns=classes).fillna(0.0).to_numpy(np.float64) + FLOOR
    p = np.full((len(data["y"]), k), 1.0 / k)
    p[query] = pq / pq.sum(1, keepdims=True)
    return p, dict(n_genes=int(len(genes)), epochs_scvi=int(vae.history["elbo_train"].shape[0]),
                   scvi_version=scvi.__version__, reference="final_optimize")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="the dataset's NB-CVAE V00 run (roles and gene panels)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    ap.add_argument("--folds", nargs="*")
    args = ap.parse_args()
    data = load_benchmark(args.contract)
    classes = list(data["registry"].classes)
    k = len(classes)
    roles = json.loads((args.run / "donor_roles.json").read_text())["outer_folds"]
    if args.folds:
        roles = [r for r in roles if r["outer"] in args.folds]
    elig, readout = data["fit_eligible"], data["readout_eligible"]
    for role in roles:
        name = role["outer"]
        dev = indices(data, role["development"])
        dev = dev[elig[dev]]
        temp = indices(data, role["temperature"])
        temp = temp[readout[temp]]
        thr = indices(data, role["threshold"])
        thr = thr[readout[thr]]
        test = indices(data, role["test"])
        need = np.concatenate([temp, thr, test])
        panel = np.asarray(json.loads((args.run / name / "simple_baseline_fit.json").read_text())["gene_positions"])
        X = None
        for arm in args.arms:
            out = args.out / arm / name
            if (out / "fold_complete.json").exists():
                log(event="skip", arm=arm, fold=name)
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if arm in GRIDS:
                if X is None:
                    X = lognorm(data["counts"][:, panel])
                p, rec = tuned_arm(arm, data, X, role, dev, need, k)
            elif arm == "celltypist":
                p, rec = celltypist_arm(data, role, dev, need, k, classes)
            elif arm == "scanvi_hvg2000":
                p, rec = scanvi_arm(data, role, k, classes)
            else:
                p, rec = scanvi_arm(data, role, k, classes, panel=panel)
            cal = fit_calibration(p, data, temp, thr, classes)
            frame = calibrated_prediction_frame(data, test, arm, "clean", p[test], cal, classes)
            frame.to_csv(out / "predictions.csv.gz", index=False)
            rec.update(status="complete", arm=arm, fold=name, test_donors=role["test"], n_dev=int(len(dev)),
                       n_test=int(len(test)), seconds=round(time.time() - t0, 1))
            (out / "fold_complete.json").write_text(json.dumps(rec, indent=2, default=str))
            log(event="fold_complete", arm=arm, fold=name, seconds=rec["seconds"],
                chosen=rec.get("chosen"))
    log(event="COMPARATORS_DONE", contract=str(args.contract), arms=args.arms)


if __name__ == "__main__":
    main()
