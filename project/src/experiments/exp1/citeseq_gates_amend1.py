#!/usr/bin/env python3
"""Revised protein gates, after the planned gates failed: gate counts under options A and B (option A was used).
Threshold = upper crossing (high-component posterior first > 0.5 above the low mean) of a 2-component Gaussian
mixture on all cells (same fit settings as citeseq_gates.py). Writes OUT/amendment1_gate_counts.json and
OUT/amendment1_gate_cells.csv.gz.
Usage: python citeseq_gates_amend1.py --data DIR --out OUT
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
PLANNED = {"HSPC": ["CD34"], "pDC": ["CD123", "CD303"], "Plasmablast": ["CD38-1", "CD38-2", "CD27"]}
OPTION_B = {
    "HSPC": dict(pos=["CD34"], neg=["CD3-1", "CD3-2", "CD19", "CD14"]),
    "pDC": dict(pos=["CD123", "CD303"], neg=["CD3-1", "CD3-2", "CD19", "CD14"]),
    "Plasmablast": dict(pos=["CD38-1", "CD38-2", "CD27", "CD19"], neg=["CD3-1", "CD3-2", "CD14", "CD20"]),
}


def upper_crossing(v, name):
    g = GaussianMixture(2, n_init=5, random_state=SEED).fit(v.reshape(-1, 1))
    mu, sd, w = g.means_.ravel(), np.sqrt(g.covariances_.ravel()), g.weights_
    lo, hi = np.argsort(mu)
    grid = np.linspace(mu[lo], max(v.max(), mu[hi]), 200001)
    post_hi = w[hi] * norm.pdf(grid, mu[hi], sd[hi])
    post_hi = post_hi / (post_hi + w[lo] * norm.pdf(grid, mu[lo], sd[lo]) + 1e-300)
    above = np.flatnonzero(post_hi > 0.5)
    thr = float(grid[above[0]]) if len(above) else float("nan")
    return dict(antibody=name, threshold=thr, between_means=bool(thr <= mu[hi]),
                low=dict(mean=float(mu[lo]), sd=float(sd[lo]), weight=float(w[lo])),
                high=dict(mean=float(mu[hi]), sd=float(sd[hi]), weight=float(w[hi])),
                share_positive=float((v > thr).mean()))


def summarize(flag, l2, donor, author):
    pos = flag
    auth = l2 == author
    per_donor = pd.Series(donor[pos]).value_counts().sort_index()
    comp = pd.Series(l2[pos]).value_counts()
    return dict(positive_cells=int(pos.sum()), donors_with_cells=int((per_donor > 0).sum()),
                positive_by_donor={k: int(v) for k, v in per_donor.items()},
                author_cells=int(auth.sum()), author_cells_passing=int((auth & pos).sum()),
                share_of_positives_with_author_label=float((auth & pos).sum() / max(pos.sum(), 1)),
                top_author_labels={k: int(v) for k, v in comp.head(6).items()})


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
    donor = meta.donor.astype(str).to_numpy()
    needed = sorted({m for v in PLANNED.values() for m in v} | {m for v in OPTION_B.values() for m in v["pos"] + v["neg"]})
    thr = {m: upper_crossing(z[:, col[m]], m) for m in needed}
    above = {m: z[:, col[m]] > thr[m]["threshold"] for m in needed}
    cells = pd.DataFrame(dict(donor=donor, l2=l2), index=bars)
    res = dict(amendment="AMENDMENT_1.md (proposed)", seed=SEED, thresholds=thr, option_A={}, option_B={})
    for t, ms in PLANNED.items():
        g = np.logical_and.reduce([above[m] for m in ms])
        confirmed = g & (l2 == t)
        cells[f"A_{t}"] = confirmed
        s = summarize(g, l2, donor, t)
        per_donor = pd.Series(donor[confirmed]).value_counts().sort_index()
        res["option_A"][t] = dict(truth_cells=int(confirmed.sum()), author_cells=int((l2 == t).sum()),
                                  removed_author_cells=int(((l2 == t) & ~g).sum()),
                                  donors_with_cells=int((per_donor > 0).sum()),
                                  truth_by_donor={k: int(v) for k, v in per_donor.items()},
                                  gate_over_all_cells=s,
                                  used=bool(confirmed.sum() >= 20 and (per_donor > 0).sum() >= 3))
    flagsB = {}
    for t, r in OPTION_B.items():
        g = np.logical_and.reduce([above[m] for m in r["pos"]] + [~above[m] for m in r["neg"]])
        flagsB[t] = g
    nB = np.sum(list(flagsB.values()), axis=0)
    for t, g in flagsB.items():
        clean = g & (nB == 1)
        cells[f"B_{t}"] = clean
        s = summarize(clean, l2, donor, t)
        s["ambiguous_cells"] = int((g & (nB > 1)).sum())
        s["used"] = bool(s["positive_cells"] >= 20 and s["donors_with_cells"] >= 3
                         and s["share_of_positives_with_author_label"] >= 0.5)
        res["option_B"][t] = s
    cells.index.name = "cell_barcode"
    cells.to_csv(a.out / "amendment1_gate_cells.csv.gz")
    (a.out / "amendment1_gate_counts.json").write_text(json.dumps(res, indent=1) + "\n")
    for m in needed:
        print(m, round(thr[m]["threshold"], 3), "between_means" if thr[m]["between_means"] else "upper tail",
              round(thr[m]["share_positive"], 4))
    for opt in ["option_A", "option_B"]:
        for t, s in res[opt].items():
            print(opt, t, {k: v for k, v in s.items() if k not in ("gate_over_all_cells", "positive_by_donor")})


if __name__ == "__main__":
    main()
