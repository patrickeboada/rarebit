#!/usr/bin/env python3
"""Experiment 3, description without a rule. Hashed before the first training run; run once,
after the scorers.

For each dataset and method (Rarebit default, Rarebit semi-supervised where run, scANVI, CellTypist):
- inclusion-weighted precision and F1 of HSPC, pDC and Plasmablast (each cell weighted by inclusion_weight from the
  base dataset, which estimates values in the uncapped data);
- recall, precision and F1 of the untitrated rare types with author labels only (cDC1, ASDC, ILC, CD4
  Proliferating, CD8 Proliferating);
- for the Rarebit arms, the released share (`resolution == broad_identity`) and the error among released cells
  (`released_label` differs from the truth).
Usage: python -I describe_exp3.py --runs RUNS --base-counts H5AD --out OUT
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

RARE = ["HSPC", "pDC", "Plasmablast"]
NATURAL = ["cDC1", "ASDC", "ILC", "CD4 Proliferating", "CD8 Proliferating"]
DATASETS = ["citeseq_cap1000"] + [f"citeseq_cap1000__rare{k}__s{s}" for s in (20261124, 20261125)
                                  for k in (10, 5, 2, 1)]


def frames(run_dir):
    out = {}
    for name, sub in [("Rarebit", "library"), ("Rarebit semi-supervised", "ss/library")]:
        p = run_dir / sub / "library_predictions.csv.gz"
        if p.exists():
            out[name] = pd.read_csv(p, usecols=["cell_barcode", "reference_label", "prediction", "resolution",
                                                "released_label"], dtype={"cell_barcode": str})
    for name, sub in [("scANVI", "comparators/scanvi_cvae_genes"), ("CellTypist", "comparators/celltypist")]:
        files = sorted((run_dir / sub).glob("fold_*/predictions.csv.gz"))
        if files:
            out[name] = pd.concat([pd.read_csv(f, usecols=["cell_barcode", "reference_label", "prediction"],
                                               dtype={"cell_barcode": str}) for f in files], ignore_index=True)
    return out


def prf(truth, pred, t, w=None):
    w = np.ones(len(truth)) if w is None else w
    tp = w[(truth == t) & (pred == t)].sum()
    nt, npred = w[truth == t].sum(), w[pred == t].sum()
    r = tp / nt if nt else np.nan
    p = tp / npred if npred else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return r, p, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--base-counts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    weight = ad.read_h5ad(a.base_counts, backed="r").obs["inclusion_weight"].astype(float)
    weight.index = weight.index.astype(str)
    rows, rel = [], []
    for ds in DATASETS:
        for method, f in frames(a.runs / ds).items():
            truth = f.reference_label.astype(str).to_numpy()
            pred = f.prediction.astype(str).to_numpy()
            w = weight.reindex(f.cell_barcode.astype(str)).to_numpy()
            for t in RARE + NATURAL:
                r, p, f1 = prf(truth, pred, t)
                row = dict(dataset=ds, method=method, type=t, kind="titrated" if t in RARE else "natural",
                           n_true=int((truth == t).sum()), recall=r, precision=p, f1=f1)
                if t in RARE:
                    _, wp, wf = prf(truth, pred, t, w)
                    row.update(weighted_precision=wp, weighted_f1=wf)
                rows.append(row)
            if "resolution" in f:
                released = f.resolution.astype(str).eq("broad_identity").to_numpy()
                err = (f.released_label.astype(str).to_numpy() != truth) & released
                rel.append(dict(dataset=ds, method=method, released_share=float(released.mean()),
                                error_among_released=float(err.sum() / max(released.sum(), 1))))
    pd.DataFrame(rows).to_csv(a.out / "describe_types.csv", index=False)
    pd.DataFrame(rel).to_csv(a.out / "describe_release.csv", index=False)
    print(pd.DataFrame(rel).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
