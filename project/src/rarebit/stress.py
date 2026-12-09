"""Count perturbations for the stress scenarios of rarebit train: depth thinning, gene dropout, ambient RNA and
doublets."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def donor_equal_profile(counts, donors):
    x = sparse.csr_matrix(counts)
    d = np.asarray(donors, str)
    profiles = []
    for name in sorted(set(d)):
        profile = np.asarray(x[d == name].sum(axis=0)).ravel().astype(float)
        profiles.append(profile / max(profile.sum(), 1))
    result = np.mean(profiles, axis=0)
    return result / max(result.sum(), 1e-12)


def perturb_counts(counts, scenario, *, seed, ambient_profile=None, labels=None):
    """Counts under a simulated stress scenario (depth thinning, gene dropout, ambient RNA or doublets).

    Returns the counts and, for doublets, each cell's partner."""
    x = sparse.csr_matrix(counts, dtype=np.float32).copy()
    rng = np.random.default_rng(seed)
    partner = None
    if scenario == "clean":
        pass
    elif scenario in {"depth_50pct", "depth_20pct"}:
        x.data = rng.binomial(
            np.rint(x.data).astype(np.int64), 0.5 if scenario == "depth_50pct" else 0.2
        ).astype(np.float32)
    elif scenario == "expression_dropout_20pct":
        x.data *= rng.binomial(1, 0.8, len(x.data))
    elif scenario == "ambient_10pct":
        if ambient_profile is None:
            raise ValueError("A training-only ambient profile is required.")
        profile = np.asarray(ambient_profile, float)
        if len(profile) != x.shape[1] or not np.isclose(profile.sum(), 1):
            raise ValueError("Invalid ambient profile.")
        # Expected contamination fraction is 10% of the resulting library.
        totals = rng.poisson(np.asarray(x.sum(axis=1)).ravel() / 9)
        rows = np.repeat(np.arange(x.shape[0]), totals)
        cols = rng.choice(x.shape[1], size=len(rows), p=profile)
        x = x + sparse.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)), shape=x.shape
        )
    elif scenario == "synthetic_doublet_50pct":
        if labels is None:
            raise ValueError(
                "Pseudo-reference labels are required for unlike-type pairs."
            )
        y = np.asarray(labels)
        partner = np.arange(len(y))
        for c in sorted(set(y)):
            candidates = np.flatnonzero(y != c)
            if not len(candidates):
                raise ValueError("A mixture needs at least two represented types.")
            rows = np.flatnonzero(y == c)
            partner[rows] = rng.choice(candidates, size=len(rows))
        other = x[partner].copy()
        x.data = rng.binomial(np.rint(x.data).astype(np.int64), 0.5).astype(np.float32)
        other.data = rng.binomial(np.rint(other.data).astype(np.int64), 0.5).astype(
            np.float32
        )
        x = x + other
    else:
        raise ValueError(f"Unknown count stress: {scenario}.")
    x.eliminate_zeros()
    x.sort_indices()
    return x, partner
