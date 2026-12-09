#!/usr/bin/env python3
"""Descriptive look, after the planned gates failed: CLR quantiles of the gate and lineage antibodies within the
authors' rare l2 labels, eight other l2 labels and all other cells. Description only; nothing here sets a gate.
Usage: python citeseq_marker_look.py --data DIR --out OUT
"""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

MARKERS = ["CD34", "CD123", "CD303", "CD304", "CD38-1", "CD38-2", "CD27", "CD3-1", "CD3-2", "CD19", "CD20",
           "CD14", "CD16", "CD56-1", "HLA-DR", "IgD", "CD45RA", "Rat-IgG1-1", "Rat-IgG2b"]
GROUPS = ["HSPC", "pDC", "Plasmablast", "CD4 Naive", "CD8 Naive", "B memory", "B naive", "NK", "NK_CD56bright",
          "CD14 Mono", "cDC2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = a.data
    feats = pd.read_csv(d / "GSM5008738_ADT_3P-features.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    bars = pd.read_csv(d / "GSM5008738_ADT_3P-barcodes.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    with gzip.open(d / "GSM5008738_ADT_3P-matrix.mtx.gz", "rb") as f:
        x = sparse.csr_matrix(io.mmread(f).T).toarray().astype(np.float64)
    meta = pd.read_csv(d / "GSE164378_sc.meta.data_3P.csv.gz", index_col=0).reindex(bars)
    z = np.log1p(x / np.exp(np.log1p(x).sum(1) / x.shape[1])[:, None])
    col = {m: i for i, m in enumerate(feats)}
    l2 = meta["celltype.l2"].astype(str).to_numpy()
    rows = []
    for g in GROUPS + ["all other cells"]:
        sel = (l2 == g) if g != "all other cells" else ~np.isin(l2, ["HSPC", "pDC", "Plasmablast"])
        for m in MARKERS:
            if m not in col:
                continue
            v = z[sel, col[m]]
            q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95, 0.999])
            rows.append(dict(group=g, n=int(sel.sum()), antibody=m, **{f"q{p}": round(float(t), 3) for p, t in
                                                                        zip([5, 25, 50, 75, 95, 99.9], q)}))
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "explore_marker_quantiles.csv", index=False)
    piv = out.pivot(index="antibody", columns="group", values="q50")
    print(piv[GROUPS + ["all other cells"]].round(2).to_string())


if __name__ == "__main__":
    main()
