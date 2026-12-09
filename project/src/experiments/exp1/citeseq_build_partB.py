#!/usr/bin/env python3
"""Experiment 1, Part B datasets, with the revised protein gates (option A of citeseq_gates_amend1.py).

- Labels: authors' celltype.l2. HSPC, pDC and Plasmablast keep only cells confirmed by their protein markers
  (`amendment1_gate_cells.csv.gz`, columns A_<type>); author-labeled cells of those types that fail are removed.
  Every other cell keeps its author label (no relabeling by gate).
- Subset (seed 20261124): every confirmed rare-type cell; at most 300 cells per donor and l2 label otherwise.
- Models see RNA only (GSM5008737, 3'); gene symbols are the features file's second column, duplicates summed.
- Two datasets: `citeseq_clean` (observed = reference) and `citeseq_noise20` (exactly 20% of cells, chosen at
  random, get a random other type, uniform over the other classes; seed 20261124).
- sampling_weight = 1 (scores are unweighted counts in the subset); `inclusion_weight` (group size / kept) is
  stored for description only.
Usage: python citeseq_build_partB.py --data DIR --gates CSV --helpers DIR --out DIR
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
CAP = 300
PLAN = "4933ea110c03fa147ecd65ea17e262ade04dff3eab4f87277403a1e8d1086166"
AMEND = "ce54d9cc0334e40bc39d3e595c866a8150fb3f954bd462e15409a399445c510b"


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
    for (dn, lab), part in frame[eligible & ~np.isin(l2, RARE)].groupby(["donor", "l2"], sort=True):
        pos = part.pos.to_numpy()
        chosen = np.sort(rng.choice(pos, size=min(CAP, len(pos)), replace=False))
        keep[chosen] = True
        weight[chosen] = len(pos) / len(chosen)
    idx = np.flatnonzero(keep)
    with gzip.open(d / "GSM5008737_RNA_3P-matrix.mtx.gz", "rb") as f:
        m = io.mmread(f)  # genes x cells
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
    parents = {}
    for c in classes:
        parents[c] = pd.Series(l1[l2 == c]).mode().iloc[0]
    sources = [d / n for n in ["GSM5008737_RNA_3P-matrix.mtx.gz", "GSM5008737_RNA_3P-barcodes.tsv.gz",
                               "GSM5008737_RNA_3P-features.tsv.gz", "GSE164378_sc.meta.data_3P.csv.gz"]]
    sources.append(a.gates)
    extra = dict(plan_sha256=PLAN, amendment1_sha256=AMEND, gate_option="A", rare_types=RARE, cap_per_donor_label=CAP,
                 subset_seed=SEED, author_rare_cells_removed_failing_gate=removed,
                 scoring_note="unweighted counts in the capped subset; inclusion_weight is descriptive only")
    a.out.mkdir(parents=True, exist_ok=True)
    emit(a.out, "citeseq_clean", x, genes, obs, parents, IFNB_PROGRAMS, sources, species="human",
         authority="author_labels_with_protein_confirmed_rare_types", extra=dict(extra, label_noise=0.0))
    noisy = obs.copy()
    rng2 = np.random.default_rng(SEED)
    n_flip = int(round(0.2 * len(noisy)))
    flip = np.sort(rng2.choice(len(noisy), size=n_flip, replace=False))
    lab = noisy.observed_label.to_numpy().astype(object)
    for i in flip:
        others = [c for c in classes if c != lab[i]]
        lab[i] = others[rng2.integers(len(others))]
    noisy["observed_label"] = lab.astype(str)
    emit(a.out, "citeseq_noise20", x, genes, noisy, parents, IFNB_PROGRAMS, sources, species="human",
         authority="author_labels_with_protein_confirmed_rare_types",
         extra=dict(extra, label_noise=0.2, label_noise_kind="uniform_random_other_class_exact_20pct",
                    label_noise_seed=SEED))
    support = obs.groupby(["donor_id", "reference_label"]).size().unstack(fill_value=0)
    support.to_csv(a.out / "partB_support_by_donor.csv")
    summary = dict(cells=int(len(obs)), genes=int(len(genes)), classes=len(classes), parents=parents,
                   rare_cells={t: int((obs.reference_label == t).sum()) for t in RARE},
                   rare_by_donor={t: support[t].to_dict() for t in RARE},
                   removed_failing_gate=removed, flipped=int(n_flip),
                   flipped_share=float((noisy.observed_label != obs.reference_label).mean()))
    (a.out / "partB_build_summary.json").write_text(json.dumps(summary, indent=1, default=int) + "\n")
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
