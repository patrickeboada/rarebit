#!/usr/bin/env python3
"""Experiment 1, Part B gates.

Protein-only gates on the Hao et al. 2021 3' CITE-seq data (GSE164378): CLR per cell (Seurat, margin 2) over all
ADT antibodies; per antibody a 2-component Gaussian mixture on all cells; threshold = equal weighted density
between the two means. Types: HSPC (CD34+), pDC (CD123+ and CD303+), Plasmablast (CD38-high on both CD38
antibodies and CD27+). A type is usable if every marker is in the panel, it has >= 20 positive cells and positive
cells in >= 3 donors. Cells positive for more than one type are flagged ambiguous.
Writes OUT/gates.json, OUT/gate_cells.csv.gz (barcode, donor, l2, per-type flags) and OUT/gates_by_author_l2.csv.
Usage: python citeseq_gates.py --data DIR --out OUT
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

SEED = 20261124
GATES = {"HSPC": ["CD34"], "pDC": ["CD123", "CD303"], "Plasmablast": ["CD38-1", "CD38-2", "CD27"]}
AUTHOR_L2 = {"HSPC": "HSPC", "pDC": "pDC", "Plasmablast": "Plasmablast"}


def clr(adt):
    """Seurat CLR, margin 2 (per cell): log1p(x / exp(sum(log1p(x[x>0])) / n))."""
    x = adt.astype(np.float64)
    n = x.shape[1]
    geo = np.exp(np.log1p(x).sum(1) / n)
    return np.log1p(x / geo[:, None])


def crossing(v, name):
    g = GaussianMixture(2, n_init=5, random_state=SEED).fit(v.reshape(-1, 1))
    mu = g.means_.ravel()
    sd = np.sqrt(g.covariances_.ravel())
    w = g.weights_
    lo, hi = np.argsort(mu)
    grid = np.linspace(mu[lo], mu[hi], 10001)
    diff = w[lo] * norm.pdf(grid, mu[lo], sd[lo]) - w[hi] * norm.pdf(grid, mu[hi], sd[hi])
    sign = np.flatnonzero(np.diff(np.sign(diff)) != 0)
    thr = float(grid[sign[0] + 1]) if len(sign) else float("nan")
    return dict(antibody=name, threshold=thr, crossings_between_means=int(len(sign)),
                low=dict(mean=float(mu[lo]), sd=float(sd[lo]), weight=float(w[lo])),
                high=dict(mean=float(mu[hi]), sd=float(sd[hi]), weight=float(w[hi])),
                share_positive=float((v > thr).mean()) if np.isfinite(thr) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = args.data
    feats = pd.read_csv(d / "GSM5008738_ADT_3P-features.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    bars = pd.read_csv(d / "GSM5008738_ADT_3P-barcodes.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    with gzip.open(d / "GSM5008738_ADT_3P-matrix.mtx.gz", "rb") as f:
        m = sparse.csr_matrix(io.mmread(f).T)  # cells x antibodies
    meta = pd.read_csv(d / "GSE164378_sc.meta.data_3P.csv.gz", index_col=0)
    if not (meta.index.astype(str).to_numpy() == bars).all():
        meta = meta.reindex(bars)
    assert meta.index.notna().all() and len(meta) == m.shape[0]
    z = clr(m.toarray())
    col = {a: i for i, a in enumerate(feats)}
    thresholds, flags, usable = {}, {}, {}
    for t, markers in GATES.items():
        missing = [a for a in markers if a not in col]
        if missing:
            usable[t] = dict(used=False, reason=f"markers missing from panel: {missing}")
            continue
        pos = np.ones(len(bars), bool)
        for a in markers:
            if a not in thresholds:
                thresholds[a] = crossing(z[:, col[a]], a)
            pos &= z[:, col[a]] > thresholds[a]["threshold"]
        flags[t] = pos
    fl = pd.DataFrame(flags, index=bars)
    n_pos = fl.sum(1)
    out = pd.DataFrame(dict(donor=meta.donor.astype(str), time=meta.time, l1=meta["celltype.l1"].astype(str),
                            l2=meta["celltype.l2"].astype(str)), index=bars).join(fl)
    out["ambiguous"] = n_pos > 1
    out.index.name = "cell_barcode"
    out.to_csv(args.out / "gate_cells.csv.gz")
    by_l2 = []
    for t in flags:
        clean = out[t] & ~out.ambiguous
        per_donor = out[clean].groupby("donor").size()
        n = int(clean.sum())
        ok = n >= 20 and int((per_donor > 0).sum()) >= 3
        auth = out.l2 == AUTHOR_L2[t]
        usable[t] = dict(
            used=bool(ok), reason=None if ok else "fewer than 20 positive cells or fewer than 3 donors",
            markers=GATES[t], positive_cells=n, ambiguous_cells=int((out[t] & out.ambiguous).sum()),
            positive_by_donor={k: int(v) for k, v in per_donor.items()},
            author_label=AUTHOR_L2[t], author_cells=int(auth.sum()),
            author_cells_passing_gate=int((auth & clean).sum()),
            share_of_positives_with_author_label=float((auth & clean).sum() / max(n, 1)))
        tab = out[clean].l2.value_counts()
        for lab, c in tab.items():
            by_l2.append(dict(gated_type=t, author_l2=lab, cells=int(c), share=float(c / max(n, 1))))
    pd.DataFrame(by_l2).to_csv(args.out / "gates_by_author_l2.csv", index=False)
    res = dict(plan_sha256="4933ea110c03fa147ecd65ea17e262ade04dff3eab4f87277403a1e8d1086166",
               deviations=["D2", "D3"], n_cells=int(len(bars)), n_antibodies=int(len(feats)), seed=SEED,
               clr="Seurat CLR margin 2 over all antibodies", thresholds=thresholds, types=usable)
    (args.out / "gates.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print(pd.DataFrame(by_l2).groupby("gated_type").head(6).to_string(index=False))


if __name__ == "__main__":
    main()
