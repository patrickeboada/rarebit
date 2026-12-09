#!/usr/bin/env python3
"""Experiment 1, Part A titration.

For each simulated dataset, the titrated type is Common_A, or Common_B if Common_A has fewer than 100 cells in any
subject. In every subject, the type's labeled cells are cut at random (seed 20261124) to 75, 30, 15, 8 and 3 cells
(2.5%, 1%, 0.5%, 0.25% and 0.1% of the subject's 3,000 cells). The other cells of the type keep their counts and
their true `reference_label` but lose their training label (`observed_label` = "Unassigned (excluded)"), so no
method trains on them; test subjects are scored on `reference_label`, so they are untouched for scoring. This is the
mechanism of the earlier development titrations (`kitlib.write_variant`). Only `observed_label` changes.

Writes OUT/<variant>/{counts.h5ad,dataset_contract.json} and OUT/titration_manifest.csv with checks.
Usage: python titrate_partA.py --source DIR_OF_SIMULATED_DATASETS --output OUT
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
LEVELS = [("p2.5", 75), ("p1.0", 30), ("p0.5", 15), ("p0.25", 8), ("p0.1", 3)]
SEED = 20261124


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in sorted(p for p in args.source.iterdir() if (p / "dataset_contract.json").exists()):
        a = ad.read_h5ad(src / "counts.h5ad")
        contract = json.loads((src / "dataset_contract.json").read_text())
        obs0 = a.obs.observed_label.astype(str).to_numpy()
        ref0 = a.obs.reference_label.astype(str).to_numpy()
        don = a.obs.donor_id.astype(str).to_numpy()
        per_subject = pd.Series(obs0).groupby(don).value_counts().unstack(fill_value=0)
        titrated = "Common_A" if per_subject["Common_A"].min() >= 100 else "Common_B"
        x0 = sparse.csr_matrix(a.X)
        for level, keep_n in LEVELS:
            rng = np.random.default_rng(SEED)
            observed = obs0.copy()
            for d in sorted(set(don)):
                idx = np.flatnonzero((don == d) & (obs0 == titrated))
                keep = set(rng.choice(idx, size=min(keep_n, len(idx)), replace=False).tolist())
                for i in idx:
                    if i not in keep:
                        observed[i] = EXCLUDED
            name = f"{src.name}__{titrated}__{level}"
            out = args.output / name
            out.mkdir(parents=True, exist_ok=True)
            b = a.copy()
            b.obs["observed_label"] = pd.Categorical(observed)
            b.write_h5ad(out / "counts.h5ad", compression="gzip")
            c = dict(contract)
            c.update(dataset=name, counts_path="counts.h5ad", counts_sha256=digest(out / "counts.h5ad"),
                     excluded_label=EXCLUDED,
                     variant=dict(titrated_type=titrated, level=level, labeled_cells_per_subject=keep_n,
                                  seed=SEED, source=str(src), source_counts_sha256=contract["counts_sha256"],
                                  plan_sha256="4933ea110c03fa147ecd65ea17e262ade04dff3eab4f87277403a1e8d1086166"))
            (out / "dataset_contract.json").write_text(json.dumps(c, indent=1, default=str) + "\n")
            # checks on the written file
            r = ad.read_h5ad(out / "counts.h5ad")
            x1 = sparse.csr_matrix(r.X)
            obs1 = r.obs.observed_label.astype(str).to_numpy()
            labeled = pd.Series(obs1 == titrated).groupby(r.obs.donor_id.astype(str).to_numpy()).sum()
            rows.append(dict(
                variant=name, source=src.name, titrated_type=titrated, level=level, planned_per_subject=keep_n,
                min_labeled_per_subject=int(labeled.min()), max_labeled_per_subject=int(labeled.max()),
                hidden_cells=int((obs1 == EXCLUDED).sum()),
                counts_identical=bool(x1.shape == x0.shape and (x1 != x0).nnz == 0),
                reference_identical=bool((r.obs.reference_label.astype(str).to_numpy() == ref0).all()),
                only_titrated_type_changed=bool(set(obs0[obs1 != obs0]) <= {titrated}),
                counts_sha256=c["counts_sha256"]))
    m = pd.DataFrame(rows)
    m.to_csv(args.output / "titration_manifest.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
