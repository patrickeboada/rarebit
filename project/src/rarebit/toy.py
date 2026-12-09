"""A small synthetic AnnData of negative-binomial counts for the quick-start and the tests (rarebit toy)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_toy_anndata(
    *,
    n_donors: int = 8,
    cells_per_class: int = 30,
    n_classes: int = 4,
    n_genes: int = 200,
    markers_per_class: int = 8,
    unlabeled_fraction: float = 0.05,
    dispersion: float = 2.0,
    seed: int = 0,
):
    """Return an AnnData with raw counts in X and obs['cell_type'], obs['donor'].

    Each class over-expresses its own marker genes; donors shift every gene a little, and library
    sizes vary between cells. Classes come in pairs under parent groups (uns['toy_parents']), and a
    few cells have no label (NaN) so the excluded-cell path is exercised. uns['toy_markers'] holds
    the marker genes of each class.
    """
    import anndata as ad

    rng = np.random.default_rng(seed)
    genes = [f"Gene{i:04d}" for i in range(n_genes)]
    classes = [f"Type{chr(65 + c)}" for c in range(n_classes)]
    base = rng.gamma(0.6, 1.0, n_genes) + 0.05
    markers = {c: genes[k * markers_per_class:(k + 1) * markers_per_class] for k, c in enumerate(classes)}
    profiles = np.tile(base, (n_classes, 1))
    for k in range(n_classes):
        profiles[k, k * markers_per_class:(k + 1) * markers_per_class] *= 8.0
    donor_effect = rng.normal(0.0, 0.15, (n_donors, n_genes))
    rows, labels, donors = [], [], []
    for d in range(n_donors):
        for k, c in enumerate(classes):
            mean = profiles[k] * np.exp(donor_effect[d])
            mean = mean / mean.sum()
            library = rng.lognormal(np.log(1500), 0.35, cells_per_class)
            mu = library[:, None] * mean[None, :]
            p = dispersion / (dispersion + mu)
            rows.append(rng.negative_binomial(dispersion, p))
            labels += [c] * cells_per_class
            donors += [f"donor_{d + 1:02d}"] * cells_per_class
    x = np.vstack(rows).astype(np.int32)
    label = pd.Series(labels, dtype=object)
    label[rng.random(len(label)) < unlabeled_fraction] = np.nan
    obs = pd.DataFrame({"cell_type": label.to_numpy(), "donor": donors},
                       index=[f"cell_{i:05d}" for i in range(len(labels))])
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=genes))
    adata.uns["toy_markers"] = {c: list(v) for c, v in markers.items()}
    adata.uns["toy_parents"] = {c: f"Group{k // 2 + 1}" for k, c in enumerate(classes)}
    return adata
