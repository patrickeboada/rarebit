#!/usr/bin/env python3
"""Experiment 5 data and gate G-a. Hashed before use.

A copy of Experiment 3's build_exp3_base.py (same raw files, protein gates, cap 1,000 and subset seed 20261124) with
Experiment 1's noise block from citeseq_build_partB.py added. The noise uses its own seed per set (NOISY), so the
subset is the same for every noisy set. Writes:
  OUT/clean_check/citeseq_cap1000/      the clean rebuild, for gate G-a only (no run uses it)
  OUT/noisy/citeseq_cap1000_uni20/      noise seed 20261130
  OUT/noisy/citeseq_cap1000_uni20b/     noise seed 20261201
  OUT/gate_G-a.json                     the gate record (exit 1 when any check fails)
Gate G-a: no dataset with either noisy name exists in the Rarebit staging folders before the build; the clean rebuild
equals Experiment 3's base dataset as arrays (counts, genes, barcodes, donors, truth, observed labels, inclusion
weights, classes, parents); each noisy set has exactly 18,118 cells whose observed label differs from the truth,
equals the clean rebuild in every other column, and gives each of the 31 classes 450 to 750 wrong labels.
Usage: python -I build_exp5.py --data DIR --gates CSV --helpers DIR --exp3-base DIR --staging-root DIR --out DIR
"""
import argparse
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse

SEED = 20261124
NOISY = {"citeseq_cap1000_uni20": 20261130, "citeseq_cap1000_uni20b": 20261201}
RARE = ["HSPC", "pDC", "Plasmablast"]
CAP = 1000
PLAN = "e2a9d7b5cbc518b67cbba5a91ce8b9b8728d0b0c6f717d0b9dc0ff9691cb91d8"
N_FLIP_EXPECTED = 18118
WRONG_PER_CLASS = (450, 750)


def add_noise(obs, classes, noise_seed, share=0.2):
    """Experiment 1's noise block (citeseq_build_partB.py), with its own seed: exactly round(share * n) cells, chosen
    at random, get a random other class, uniform over the other classes."""
    noisy = obs.copy()
    rng2 = np.random.default_rng(noise_seed)
    n_flip = int(round(share * len(noisy)))
    flip = np.sort(rng2.choice(len(noisy), size=n_flip, replace=False))
    lab = noisy.observed_label.to_numpy().astype(object)
    for i in flip:
        others = [c for c in classes if c != lab[i]]
        lab[i] = others[rng2.integers(len(others))]
    noisy["observed_label"] = lab.astype(str)
    return noisy, n_flip


def existing_names(staging_root):
    """Datasets or runs with a noisy set's name in the Rarebit staging folders (gate G-a, before the build)."""
    found = []
    for name in NOISY:
        for sub in (f"data/{name}", f"data/*/{name}", f"runs/{name}", f"out/{name}"):
            found += glob.glob(str(Path(staging_root) / "rarebit_*" / sub))
    return sorted(found)


def compare(a_dir, b_dir, columns, skip=()):
    """Array comparison of two emitted datasets (counts.h5ad and dataset_contract.json)."""
    import anndata as ad
    a, b = ad.read_h5ad(Path(a_dir) / "counts.h5ad"), ad.read_h5ad(Path(b_dir) / "counts.h5ad")
    ca = json.loads((Path(a_dir) / "dataset_contract.json").read_text())
    cb = json.loads((Path(b_dir) / "dataset_contract.json").read_text())
    xa, xb = sparse.csr_matrix(a.X), sparse.csr_matrix(b.X)
    out = dict(counts=bool(xa.shape == xb.shape and (xa != xb).nnz == 0),
               genes=bool(np.array_equal(a.var_names.to_numpy(), b.var_names.to_numpy())),
               barcodes=bool(np.array_equal(a.obs_names.to_numpy(), b.obs_names.to_numpy())),
               classes=ca.get("classes") == cb.get("classes"),
               parent_by_class=ca.get("parent_by_class") == cb.get("parent_by_class"))
    for col in columns:
        if col in skip:
            continue
        va, vb = a.obs[col].to_numpy(), b.obs[col].to_numpy()
        out[col] = bool(np.array_equal(va.astype(float), vb.astype(float)) if col == "inclusion_weight"
                        else np.array_equal(va.astype(str), vb.astype(str)))
    return out, a.obs, ca


def wrong_label_checks(obs, classes):
    observed, truth = obs.observed_label.astype(str).to_numpy(), obs.reference_label.astype(str).to_numpy()
    wrong = observed != truth
    per_class = {c: int((wrong & (observed == c)).sum()) for c in classes}
    lo, hi = WRONG_PER_CLASS
    return dict(mismatches=int(wrong.sum()), mismatches_ok=int(wrong.sum()) == N_FLIP_EXPECTED,
                wrong_labels_per_class_min=min(per_class.values()), wrong_labels_per_class_max=max(per_class.values()),
                every_class_in_range=all(lo <= v <= hi for v in per_class.values()),
                classes_receiving=len([c for c, v in per_class.items() if v > 0])), per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--gates", type=Path, required=True)
    ap.add_argument("--helpers", type=Path, required=True)
    ap.add_argument("--exp3-base", type=Path, required=True)
    ap.add_argument("--staging-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gate = dict(plan_sha256=PLAN, script=Path(__file__).name)
    gate["names_found_before_build"] = existing_names(a.staging_root)
    if gate["names_found_before_build"]:
        gate["passed"] = False
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "gate_G-a.json").write_text(json.dumps(gate, indent=1) + "\n")
        print("G-a FAILED: a dataset with a noisy set's name exists:", gate["names_found_before_build"])
        sys.exit(1)
    sys.path.insert(0, str(a.helpers))
    from prepare_stacked_cvae_cross_dataset import IFNB_PROGRAMS, collapse_symbols, emit  # noqa: E402
    d = a.data
    # ---- Experiment 3's build_exp3_base.py, unchanged from here to the clean emit (except its output folder)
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
    (a.out / "clean_check").mkdir(parents=True, exist_ok=True)
    emit(a.out / "clean_check", "citeseq_cap1000", x, genes, obs, parents, IFNB_PROGRAMS, sources, species="human",
         authority="author_labels_with_protein_confirmed_rare_types", extra=extra)
    # ---- Experiment 1's noise block, with its own seed per noisy set
    (a.out / "noisy").mkdir(parents=True, exist_ok=True)
    flips = {}
    for name, noise_seed in NOISY.items():
        noisy, n_flip = add_noise(obs, classes, noise_seed)
        flips[name] = n_flip
        emit(a.out / "noisy", name, x, genes, noisy, parents, IFNB_PROGRAMS, sources, species="human",
             authority="author_labels_with_protein_confirmed_rare_types",
             extra=dict(extra, label_noise=0.2, label_noise_kind="uniform_random_other_class_exact_20pct",
                        label_noise_seed=noise_seed))
    # ---- gate G-a
    cols = ["donor_id", "reference_label", "observed_label", "inclusion_weight"]
    clean, clean_obs, clean_contract = compare(a.out / "clean_check" / "citeseq_cap1000", a.exp3_base, cols)
    gate["clean_vs_exp3_base"] = clean
    ok = all(clean.values())
    for name in NOISY:
        same, nobs, _ = compare(a.out / "noisy" / name, a.out / "clean_check" / "citeseq_cap1000", cols,
                                skip=("observed_label",))
        checks, per_class = wrong_label_checks(nobs, clean_contract["classes"])
        others = [c for c in nobs.columns if c != "observed_label" and c in clean_obs.columns]
        other_cols_equal = all(np.array_equal(nobs[c].astype(str).to_numpy(), clean_obs[c].astype(str).to_numpy())
                               for c in others)
        gate[name] = dict(noise_seed=NOISY[name], flipped=flips[name], equal_to_clean=same,
                          other_obs_columns_equal=other_cols_equal, **checks, wrong_labels_per_class=per_class)
        ok = ok and all(same.values()) and other_cols_equal and checks["mismatches_ok"] \
            and checks["every_class_in_range"] and checks["classes_receiving"] == len(clean_contract["classes"])
    gate["passed"] = bool(ok)
    (a.out / "gate_G-a.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if not isinstance(v, dict) or k == "clean_vs_exp3_base"},
                     indent=1))
    for name in NOISY:
        g = gate[name]
        print(name, {k: g[k] for k in ("flipped", "mismatches", "wrong_labels_per_class_min",
                                       "wrong_labels_per_class_max", "classes_receiving", "other_obs_columns_equal")})
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
