#!/usr/bin/env python3
"""Experiment 3 titrations.

For each seed (20261124, 20261125), one random order of each rare type's labeled cells is drawn per donor, and
levels are nested: at level k the first k cells of that order keep their label (all, if the donor has fewer). The
rest get observed_label "Unassigned (excluded)" and anchor False, as nbcvae.prepare.hide_labels does; counts and
reference_label are unchanged. Only HSPC, pDC and Plasmablast are titrated. Every dataset gets an anchor column
(True for labeled cells).
Writes OUT/<name>/{counts.h5ad,dataset_contract.json} and OUT/titration_manifest.csv with checks.
Usage: python -I titrate_exp3.py --base DIR_WITH_CONTRACT --output OUT
"""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

EXCLUDED = "Unassigned (excluded)"
RARE = ["HSPC", "pDC", "Plasmablast"]
LEVELS = [10, 5, 2, 1]
SEEDS = [20261124, 20261125]
PLAN = "aa9fc79aaa644b19b04917f60e3ddee3ab6c74824241a99151e8a77f801edf44"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    contract = json.loads((a.base / "dataset_contract.json").read_text())
    src = Path(contract["counts_path"])
    src = src if src.is_absolute() else a.base / src
    if digest(src) != contract["counts_sha256"]:
        raise ValueError("base checksum mismatch")
    base = ad.read_h5ad(src)
    obs0 = base.obs.observed_label.astype(str).to_numpy()
    ref0 = base.obs.reference_label.astype(str).to_numpy()
    don = base.obs.donor_id.astype(str).to_numpy()
    x0 = sparse.csr_matrix(base.X)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        orders = {}
        for t in RARE:
            for d in sorted(set(don)):
                idx = np.flatnonzero((don == d) & (obs0 == t))
                orders[(t, d)] = rng.permutation(idx)
        for level in LEVELS:
            observed = obs0.copy()
            anchor = np.ones(len(obs0), bool)
            for (t, d), order in orders.items():
                hide = order[level:]
                observed[hide] = EXCLUDED
                anchor[hide] = False
            name = f"citeseq_cap1000__rare{level}__s{seed}"
            out = a.output / name
            out.mkdir(parents=True, exist_ok=True)
            b = base.copy()
            b.obs["observed_label"] = pd.Categorical(observed)
            b.obs["anchor"] = anchor
            b.write_h5ad(out / "counts.h5ad", compression="gzip")
            c = dict(contract)
            c.update(dataset=name, counts_path="counts.h5ad", counts_sha256=digest(out / "counts.h5ad"),
                     excluded_label=EXCLUDED,
                     variant=dict(titrated_types=RARE, labeled_per_donor=level, seed=seed,
                                  nested_levels=LEVELS, source_counts_sha256=contract["counts_sha256"],
                                  plan_sha256=PLAN))
            (out / "dataset_contract.json").write_text(json.dumps(c, indent=1, default=str) + "\n")
            r = ad.read_h5ad(out / "counts.h5ad")
            x1 = sparse.csr_matrix(r.X)
            obs1 = r.obs.observed_label.astype(str).to_numpy()
            anc = r.obs.anchor.astype(bool).to_numpy()
            row = dict(dataset=name, seed=seed, level=level,
                       counts_identical=bool(x1.shape == x0.shape and (x1 != x0).nnz == 0),
                       reference_identical=bool((r.obs.reference_label.astype(str).to_numpy() == ref0).all()),
                       only_rare_changed=bool(set(obs0[obs1 != obs0]) <= set(RARE)),
                       anchor_matches_hidden=bool(((obs1 == EXCLUDED) & (obs0 != EXCLUDED) == ~anc).all()),
                       counts_sha256=c["counts_sha256"])
            for t in RARE:
                per = pd.Series(obs1 == t).groupby(don).sum()
                avail = pd.Series(obs0 == t).groupby(don).sum()
                row[f"{t}_labeled"] = int(per.sum())
                row[f"{t}_hidden"] = int(((obs0 == t) & (obs1 == EXCLUDED)).sum())
                row[f"{t}_per_donor_ok"] = bool((per == np.minimum(avail, level)).all())
            rows.append(row)
    m = pd.DataFrame(rows)
    m.to_csv(a.output / "titration_manifest.csv", index=False)
    print(m.to_string(index=False))
    flags = [k for k in m.columns if k.endswith("_ok") or k in ("counts_identical", "reference_identical",
                                                                 "only_rare_changed", "anchor_matches_hidden")]
    if not m[flags].all().all():
        raise AssertionError("a titration check failed")


if __name__ == "__main__":
    main()
