#!/usr/bin/env python3
"""Experiment 5, description without a rule, adapted from Experiment 3's describe_exp3.py. Hashed
before use; run once, after the scorer, by run_exp5.sh.

For the two noisy sets and Experiment 3's clean baseline (read in place), and each method (Rarebit, scANVI,
CellTypist), on the held-out cells (each method's `prediction`, before any release step):
- recall, precision and F1 of HSPC, pDC and Plasmablast, and their inclusion-weighted precision and F1 (each cell
  weighted by its `inclusion_weight`: cells in its donor-by-label group of the full 3' data over cells kept; the
  summed weight of correct calls of a type over the summed weight of all calls of it);
- macro-F1: the unweighted mean of F1 over the types in the truth;
- small-type precision: the unweighted mean of per-type precision over the 18 listed types under 3% of scored cells
  by truth (precision 0 for a type never called);
- for Rarebit, the released share (`resolution == broad_identity`) and the error among released cells
  (`released_label` differs from the truth).
Usage: python -I describe_exp5.py --out OUT
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

Y = Path("<DATA_ROOT>/rarebit_exp5_20261130")
EXP3 = Path("<DATA_ROOT>/rarebit_exp3_20261125")
RARE = ["HSPC", "pDC", "Plasmablast"]
SMALL18 = ["ASDC", "B intermediate", "CD4 CTL", "CD4 Proliferating", "CD8 Proliferating", "Doublet", "Eryth", "HSPC",
           "ILC", "NK Proliferating", "NK_CD56bright", "Plasmablast", "Platelet", "Treg", "cDC1", "cDC2", "dnT", "pDC"]
DATASETS = {
    "citeseq_cap1000 (Experiment 3, clean)": (EXP3 / "runs" / "citeseq_cap1000",
                                              EXP3 / "data" / "base" / "citeseq_cap1000" / "counts.h5ad"),
    "citeseq_cap1000_uni20": (Y / "runs" / "citeseq_cap1000_uni20",
                              Y / "data" / "noisy" / "citeseq_cap1000_uni20" / "counts.h5ad"),
    "citeseq_cap1000_uni20b": (Y / "runs" / "citeseq_cap1000_uni20b",
                               Y / "data" / "noisy" / "citeseq_cap1000_uni20b" / "counts.h5ad"),
}


def frames(run_dir):
    out = {}
    p = run_dir / "library" / "library_predictions.csv.gz"
    if p.exists():
        out["Rarebit"] = pd.read_csv(p, usecols=["cell_barcode", "reference_label", "prediction", "resolution",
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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None, help="local tests only: replaces both staging roots")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    datasets = DATASETS
    if a.root is not None:
        top = Path("<DATA_ROOT>")
        datasets = {k: (a.root / v[0].relative_to(top), a.root / v[1].relative_to(top)) for k, v in DATASETS.items()}
    rows, summary, rel = [], [], []
    for ds, (run_dir, counts) in datasets.items():
        weight = ad.read_h5ad(counts, backed="r").obs["inclusion_weight"].astype(float)
        weight.index = weight.index.astype(str)
        for method, f in frames(run_dir).items():
            truth = f.reference_label.astype(str).to_numpy()
            pred = f.prediction.astype(str).to_numpy()
            w = weight.reindex(f.cell_barcode.astype(str)).to_numpy()
            if np.isnan(w).any():
                raise ValueError(f"{ds} {method}: cells without an inclusion weight")
            for t in RARE:
                r, p, f1 = prf(truth, pred, t)
                _, wp, wf = prf(truth, pred, t, w)
                rows.append(dict(dataset=ds, method=method, type=t, n_true=int((truth == t).sum()),
                                 n_called=int((pred == t).sum()), recall=r, precision=p, f1=f1,
                                 weighted_precision=wp, weighted_f1=wf))
            present = sorted(set(truth))
            macro = float(np.mean([prf(truth, pred, t)[2] for t in present]))
            missing = sorted(set(SMALL18) - set(present))
            if missing:
                raise ValueError(f"{ds} {method}: listed small types absent from the truth: {missing}")
            small = float(np.mean([prf(truth, pred, t)[1] for t in SMALL18]))
            summary.append(dict(dataset=ds, method=method, cells=len(f), macro_f1=macro,
                                small_type_precision=small))
            if "resolution" in f:
                released = f.resolution.astype(str).eq("broad_identity").to_numpy()
                err = (f.released_label.astype(str).to_numpy() != truth) & released
                rel.append(dict(dataset=ds, method=method, released_share=float(released.mean()),
                                error_among_released=float(err.sum() / max(released.sum(), 1))))
    pd.DataFrame(rows).to_csv(a.out / "describe_types.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "describe_summary.csv", index=False)
    pd.DataFrame(rel).to_csv(a.out / "describe_release.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(pd.DataFrame(rel).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
