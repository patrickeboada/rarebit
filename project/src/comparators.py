#!/usr/bin/env python3
"""The published tools on a Rarebit run's own folds, as in the CS 284A report: CellTypist and scANVI.

This is the comparator runner of the report's experiments (src/experiments/exp1/comparators.py), with
the data loading moved to this repository's package and only the arms the report used:

- celltypist: CellTypist 1.7.1 with feature selection on (not CellTypist's default), on log1p CP10K of every gene,
  fit on the labeled cells of all development donors of the fold.
- scanvi_panel (the experiments' scanvi_cvae_genes): scANVI in scvi-tools 1.3.3 on the fold's Rarebit gene panel (two
  layers, 30 latent dimensions, negative-binomial likelihood, donor as batch), pretrained without labels, then 20
  epochs with labels, fit on the labeled cells of the development donors except the checkpoint donor (the cells
  Rarebit's final members fit, after the fold's exclusions). The temperature, threshold and test donors' cells are
  then mapped as an unlabeled query (100 epochs).
- scanvi_hvg2000: the same, on 2,000 highly variable genes chosen on the reference (the weaker setting).

No arm is given marker lists or cells without a label; the scANVI query step is the only one that sees held-out
cells (without their labels). scANVI is seeded (2718); CellTypist takes no seed and was not seeded in the report's
runs (--celltypist-seed makes it repeat). Each arm's probabilities go through Rarebit's temperature and release fit
(fit_calibration, calibrated_prediction_frame), and its call is its most probable type.

Usage (needs celltypist 1.7.1 and scvi-tools 1.3.3: `pip install -e ".[compare]"` from the repository root):

    python project/src/comparators.py --contract C --run RUN --out OUT --arms celltypist scanvi_panel [--folds ...]

Writes OUT/<arm>/<fold>/predictions.csv.gz (the frame Rarebit writes for its own methods) and fold_complete.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from rarebit.stacked_cvae.calibration import calibrated_prediction_frame, fit_calibration
from rarebit.stacked_cvae.datasets import load_run_data
from rarebit.stacked_cvae.splits import indices

FLOOR = 1e-8
ARMS = ["celltypist", "scanvi_panel", "scanvi_hvg2000"]
ALIASES = {"scanvi_cvae_genes": "scanvi_panel"}  # the experiments' name for scanvi_panel


def log(**kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kw}), flush=True)


def lognorm(x):
    """Counts scaled to 10,000 per cell and log1p-transformed."""
    x = sparse.csr_matrix(x, dtype=np.float64, copy=True)
    lib = np.asarray(x.sum(1)).ravel()
    x = x.multiply(1e4 / np.maximum(lib, 1)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def celltypist_arm(data, dev, need, k, classes, seed=None):
    """CellTypist with feature selection on (not CellTypist's default) on every gene; probabilities on the rows need.
    CellTypist takes no seed; its feature selection draws from numpy's global random state, so repeated runs differ
    unless seed is given (the report's runs gave none)."""
    import anndata as ad
    import celltypist

    if seed is not None:
        np.random.seed(seed)
    Xall = lognorm(data["counts"])
    genes = data["genes"]
    labels = np.asarray(classes)[data["y"][dev]]
    ref = ad.AnnData(X=Xall[dev].astype(np.float32), var=pd.DataFrame(index=genes))
    model = celltypist.train(ref, labels=labels, feature_selection=True, n_jobs=8, max_iter=1000,
                             check_expression=False)
    q = ad.AnnData(X=Xall[need].astype(np.float32), var=pd.DataFrame(index=genes),
                   obs=pd.DataFrame(index=data["cells"][need]))
    res = celltypist.annotate(q, model=model, majority_voting=False)
    pm = res.probability_matrix.reindex(columns=classes).fillna(0.0).to_numpy(float) + FLOOR
    p = np.full((len(data["y"]), k), 1.0 / k)
    p[need] = pm / pm.sum(1, keepdims=True)
    return p, dict(n_features=int(len(model.features)), classes_in_model=list(map(str, model.cell_types)))


def scanvi_arm(data, role, k, classes, elig, seed=2718, panel=None):
    """scANVI (pretrained without labels, then trained with them) on the labeled cells of the fold's final_optimize
    donors that elig allows (the fold's fit eligibility, after its exclusions), then an unlabeled query of the
    temperature, threshold and test donors.
    panel=None: 2,000 highly variable genes chosen on the reference."""
    import anndata as ad
    import scanpy as sc
    import scvi
    import torch

    torch.set_num_threads(6)
    scvi.settings.seed = seed
    counts = data["counts"].tocsr()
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--contract", type=Path, required=True, help="the dataset_contract.json the run used")
    ap.add_argument("--run", type=Path, required=True, help="a finished `rarebit train` run (its folds and panels)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS + list(ALIASES), required=True)
    ap.add_argument("--folds", nargs="+", help="outer folds (default: all)")
    ap.add_argument("--celltypist-seed", type=int, help="seed numpy before CellTypist trains, so runs repeat (default: "
                    "none, as in the report's runs, whose CellTypist calls differ slightly from run to run)")
    args = ap.parse_args(argv)
    data = load_run_data(args.contract, args.run)  # the run's withheld class, training condition and exclusions
    classes = list(data["registry"].classes)
    k = len(classes)
    roles = json.loads((args.run / "donor_roles.json").read_text())["outer_folds"]
    if args.folds:
        roles = [r for r in roles if r["outer"] in args.folds]
    elig, readout = data["fit_eligible"], data["readout_eligible"]
    for role in roles:
        name = role["outer"]
        exclude = data.get("fold_exclude", {}).get(name)
        fold_elig = elig if exclude is None else elig & ~exclude
        dev = indices(data, role["development"])
        dev = dev[fold_elig[dev]]
        temp = indices(data, role["temperature"])
        temp = temp[readout[temp]]
        thr = indices(data, role["threshold"])
        thr = thr[readout[thr]]
        test = indices(data, role["test"])
        need = np.concatenate([temp, thr, test])
        panel = np.asarray(json.loads((args.run / name / "simple_baseline_fit.json").read_text())["gene_positions"])
        for arm in (ALIASES.get(a, a) for a in args.arms):
            out = args.out / arm / name
            if (out / "fold_complete.json").exists():
                log(event="skip", arm=arm, fold=name)
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if arm == "celltypist":
                p, rec = celltypist_arm(data, dev, need, k, classes, seed=args.celltypist_seed)
            elif arm == "scanvi_hvg2000":
                p, rec = scanvi_arm(data, role, k, classes, fold_elig)
            else:
                p, rec = scanvi_arm(data, role, k, classes, fold_elig, panel=panel)
            cal = fit_calibration(p, data, temp, thr, classes)
            frame = calibrated_prediction_frame(data, test, arm, "clean", p[test], cal, classes)
            frame.to_csv(out / "predictions.csv.gz", index=False)
            rec.update(status="complete", arm=arm, fold=name, test_donors=role["test"], n_dev=int(len(dev)),
                       n_test=int(len(test)), seconds=round(time.time() - t0, 1))
            (out / "fold_complete.json").write_text(json.dumps(rec, indent=2, default=str))
            log(event="fold_complete", arm=arm, fold=name, seconds=rec["seconds"])
    log(event="COMPARATORS_DONE", contract=str(args.contract), arms=args.arms)


if __name__ == "__main__":
    main()
