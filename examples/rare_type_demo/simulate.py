"""Simulate the demo dataset: 8 donors, six cell types to learn and one type kept out of training.

The types are built to show what Rarebit does:

- common_1, common_2, common_3: plentiful and easy to tell apart.
- similar_a, similar_b: two subtypes that share most of their marker genes (parent group "similar"), so some
  cells can only be placed in the parent group.
- rare: 6 cells per donor by default (about 3% of the cells; set it with --rare-per-donor), with its own marker
  genes.
- unseen: a type left out of training (rarebit train --withheld-class unseen), to show the novelty score and the
  review flag on cells of a type the model never learned.

Counts are negative binomial. Each donor shifts every gene a little, and library sizes vary between cells.

Run from this folder:  python simulate.py [--rare-per-donor N] [--seed S]
(writes demo/data.h5ad, demo/markers.json and demo/parents.json)
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

N_DONORS = 8
N_GENES = 300
CELLS_PER_DONOR = {"common_1": 40, "common_2": 40, "common_3": 30, "similar_a": 40, "similar_b": 40, "rare": 6,
                   "unseen": 12}  # rare: the default of --rare-per-donor
PARENTS = {"common_1": "common_1", "common_2": "common_2", "common_3": "common_3", "similar_a": "similar",
           "similar_b": "similar", "rare": "rare", "unseen": "unseen"}
DISPERSION = 2.0


def marker_genes():
    """Marker genes of each type, as (genes, fold change) pairs. similar_a and similar_b share eight markers."""
    genes = [f"Gene{i:03d}" for i in range(N_GENES)]
    block = lambda start, n: genes[start:start + n]  # noqa: E731
    return genes, {
        "common_1": [(block(0, 8), 8.0)],
        "common_2": [(block(8, 8), 8.0)],
        "common_3": [(block(16, 8), 8.0)],
        "similar_a": [(block(24, 8), 6.0), (block(32, 3), 2.5)],
        "similar_b": [(block(24, 8), 6.0), (block(35, 3), 2.5)],
        "rare": [(block(40, 8), 6.0)],
        "unseen": [(block(48, 8), 6.0)],
    }


def simulate(seed=0, rare_per_donor=CELLS_PER_DONOR["rare"]):
    rng = np.random.default_rng(seed)
    cells_per_donor = dict(CELLS_PER_DONOR, rare=rare_per_donor)
    genes, markers = marker_genes()
    base = rng.gamma(0.6, 1.0, N_GENES) + 0.05
    profiles = {}
    for cell_type, blocks in markers.items():
        profile = base.copy()
        for block, fold in blocks:
            profile[[genes.index(g) for g in block]] *= fold
        profiles[cell_type] = profile
    donor_shift = rng.normal(0.0, 0.2, (N_DONORS, N_GENES))
    rows, labels, donors = [], [], []
    for d in range(N_DONORS):
        for cell_type, n in cells_per_donor.items():
            mean = profiles[cell_type] * np.exp(donor_shift[d])
            mean = mean / mean.sum()
            library = rng.lognormal(np.log(2000), 0.4, n)
            mu = library[:, None] * mean[None, :]
            rows.append(rng.negative_binomial(DISPERSION, DISPERSION / (DISPERSION + mu)))
            labels += [cell_type] * n
            donors += [f"donor_{d + 1}"] * n
    obs = pd.DataFrame({"cell_type": labels, "donor": donors}, index=[f"cell_{i:05d}" for i in range(len(labels))])
    adata = ad.AnnData(X=np.vstack(rows).astype(np.int32), obs=obs, var=pd.DataFrame(index=genes))
    # marker programs, one per type (the first block of each); the unseen type's program lets the marker review
    # flag mark cells that look like a type outside the training classes
    programs = {cell_type: blocks[0][0] for cell_type, blocks in markers.items()}
    return adata, programs


def main():
    parser = argparse.ArgumentParser(description="Simulate the rare-type demo dataset into demo/.")
    parser.add_argument("--rare-per-donor", type=int, default=CELLS_PER_DONOR["rare"],
                        help="cells of the rare type per donor (default %(default)s; the dataset keeps classes with at "
                             "least 20 labeled cells, so use 3 or more)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.rare_per_donor * N_DONORS < 20:
        parser.error("--rare-per-donor must be at least 3 (prepare keeps classes with 20 or more labeled cells)")
    out = Path("demo")
    out.mkdir(exist_ok=True)
    adata, programs = simulate(seed=args.seed, rare_per_donor=args.rare_per_donor)
    adata.write_h5ad(out / "data.h5ad")
    (out / "markers.json").write_text(json.dumps(programs, indent=1) + "\n")
    (out / "parents.json").write_text(json.dumps(PARENTS, indent=1) + "\n")
    counts = adata.obs["cell_type"].value_counts()
    print(f"wrote {out / 'data.h5ad'}: {adata.n_obs} cells, {adata.n_vars} genes, {N_DONORS} donors, "
          f"{args.rare_per_donor} rare cells per donor")
    print(counts.to_string())


if __name__ == "__main__":
    main()
