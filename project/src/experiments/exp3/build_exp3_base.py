#!/usr/bin/env python3
"""Experiment 3 base dataset. A copy of Experiment 1's citeseq_build_partB.py with the cap set to
1,000 cells per donor and label and only the clean dataset written.

- sampling_weight = 1; inclusion_weight (group size / kept) stored for the weighted description.
Usage: python -I build_exp3_base.py --data DIR --gates CSV --helpers DIR --out DIR
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

SEED = 20261124
RARE = ["HSPC", "pDC", "Plasmablast"]
CAP = 1000
PLAN = "aa9fc79aaa644b19b04917f60e3ddee3ab6c74824241a99151e8a77f801edf44"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--gates", type=Path, required=True)
    ap.add_argument("--helpers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.helpers))
    from prepare_stacked_cvae_cross_dataset import IFNB_PROGRAMS, collapse_symbols, emit  # noqa: E402
    d = a.data
    bars = pd.read_csv(d / "GSM5008737_RNA_3P-barcodes.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    meta = pd.read_csv(d / "GSE164378_sc.meta.data_3P.csv.gz", index_col=0).reindex(bars)
    gates = pd.read_csv(a.gates, index_col=0).reindex(bars)
    assert meta.index.notna().all() and gates.donor.notna().all()
    l2 = meta["celltype.l2"].astype(str).to_numpy()
    l1 = meta["celltype.l1"].astype(str).to_numpy()
    donor = meta.donor.astype(str).to_numpy()
    rare_ok = np.zeros(len(bars), bool)
    removed = {}
    for t in RARE:
        conf = gates[f"A_{t}"].astype(bool).to_numpy()
        removed[t] = int(((l2 == t) & ~conf).sum())
        rare_ok |= conf & (l2 == t)
    eligible = ~np.isin(l2, RARE) | rare_ok
    rng = np.random.default_rng(SEED)
    keep = np.zeros(len(bars), bool)
    keep[rare_ok] = True
    weight = np.ones(len(bars))
    frame = pd.DataFrame(dict(donor=donor, l2=l2, pos=np.arange(len(bars))))
    for (_, _), part in frame[eligible & ~np.isin(l2, RARE)].groupby(["donor", "l2"], sort=True):
        pos = part.pos.to_numpy()
        chosen = np.sort(rng.choice(pos, size=min(CAP, len(pos)), replace=False))
        keep[chosen] = True
        weight[chosen] = len(pos) / len(chosen)
    idx = np.flatnonzero(keep)
    with gzip.open(d / "GSM5008737_RNA_3P-matrix.mtx.gz", "rb") as f:
        m = io.mmread(f)
    x = sparse.csc_matrix(m)[:, idx].T.tocsr()
    del m
    feats = pd.read_csv(d / "GSM5008737_RNA_3P-features.tsv.gz", sep="\t", header=None)
    genes = feats[1 if feats.shape[1] > 1 else 0].astype(str).to_numpy()
    x, genes = collapse_symbols(x, genes)
    obs = pd.DataFrame(dict(
        donor_id=donor[idx], condition="pbmc", reference_label=l2[idx], observed_label=l2[idx],
        sampling_weight=1.0, unit_authority="author_donor", time=meta.time.to_numpy()[idx].astype(str),
        author_l1=l1[idx], inclusion_weight=weight[idx]), index=bars[idx])
    classes = sorted(obs.reference_label.unique())
    parents = {c: pd.Series(l1[l2 == c]).mode().iloc[0] for c in classes}
    sources = [d / n for n in ["GSM5008737_RNA_3P-matrix.mtx.gz", "GSM5008737_RNA_3P-barcodes.tsv.gz",
                               "GSM5008737_RNA_3P-features.tsv.gz", "GSE164378_sc.meta.data_3P.csv.gz"]]
    sources.append(a.gates)
    extra = dict(plan_sha256=PLAN, gate_option="A (Experiment 1 Amendment 1)", rare_types=RARE,
                 cap_per_donor_label=CAP, subset_seed=SEED, author_rare_cells_removed_failing_gate=removed,
                 label_noise=0.0, scoring_note="unweighted counts in the capped subset; inclusion_weight describes")
    a.out.mkdir(parents=True, exist_ok=True)
    emit(a.out, "citeseq_cap1000", x, genes, obs, parents, IFNB_PROGRAMS, sources, species="human",
         authority="author_labels_with_protein_confirmed_rare_types", extra=extra)
    support = obs.groupby(["donor_id", "reference_label"]).size().unstack(fill_value=0)
    support.to_csv(a.out / "base_support_by_donor.csv")
    summary = dict(cells=int(len(obs)), genes=int(len(genes)), classes=len(classes),
                   rare_cells={t: int((obs.reference_label == t).sum()) for t in RARE},
                   rare_share={t: float((obs.reference_label == t).mean()) for t in RARE},
                   rare_by_donor={t: support[t].to_dict() for t in RARE}, removed_failing_gate=removed)
    (a.out / "base_build_summary.json").write_text(json.dumps(summary, indent=1, default=int) + "\n")
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
