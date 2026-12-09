"""The simulated data: the benchmark's two simulators and Experiment 2A's label titration, as functions.

Eight of Appendix Table A1's ten confirmation sets, its 18 simulated development sets and Experiment 2A are simulations.
Their counts are not stored in `data/`: each set is regenerated here, cell for cell, from the seed and settings that
`data/results/benchmark/sets.csv` lists for it (Experiment 2A: seeds 41 and 42, 3,000 cells per subject). The simulated
secondary set, `g2_nb_noise00_s21_lab10` (`g2_nb_noise00_s21` with 90% of its labels hidden), also needs that hiding
step, which is not included.

    sim = g2(21, noise=0.2)                               # g2_nb_noise20_s21, a confirmation set of the benchmark
    sim = scv4(5501, "overlap_noise")                     # sim_overlap_noise_5501, another
    sim = g2(41, cells_per_subject=3000, subjects=1)      # Experiment 2A, seed 41: its first subject
    labels = titrate(sim, 30)                             # 2A: Common_A keeps its label on 30 cells per subject

The simulators' code is that of the scripts that made the sets, without the step that wrote them to disk: G2 as in
`src/experiments/exp1/sim_partA.py` (a copy of the benchmark's G2 generator) and SCV4 as in the benchmark's data
preparation. `subjects=n` gives the full set's first n subjects, cell for cell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

CLASSES = ["Common_A", "Common_B", "Common_C", "Sibling", "Rare", "UltraRare"]
PREVALENCE = np.array([.38, .26, .18, .15, .025, .005])   # each type's probability per cell
PARENTS = {c: ("Related" if c in ["Common_A", "Sibling", "Rare", "UltraRare"] else c) for c in CLASSES}
NEIGHBOR = {0: [3], 1: [2], 2: [1], 3: [0, 4], 4: [3, 5], 5: [4]}   # G2's label swaps: the nearest type(s)
N_GENES, N_SUBJECTS = 3000, 12
MARKERS = 35                                  # each type's own marker genes: type i has genes 35i to 35i + 34
EXCLUDED = "Unassigned (excluded)"            # 2A: cells whose training label is hidden
TITRATION_SEED = 20261124
LEVELS = {"2.5%": 75, "1%": 30, "0.5%": 15, "0.25%": 8, "0.1%": 3}   # 2A's levels: labels kept per subject


@dataclass
class Simulation:
    """One simulated set: raw counts (cells x genes), the genes, and per cell its subject, true type and training
    label (which differs from the true type where labels were swapped)."""
    name: str
    counts: sparse.csr_matrix
    genes: np.ndarray
    cells: pd.DataFrame


def g2(seed: int, generator: str = "nb", noise: float = 0.0, cells_per_subject: int = 600,
       subjects: int = N_SUBJECTS) -> Simulation:
    """Simulator G2: generator "nb" (gamma-Poisson counts thinned to 70%) or "lnzi" (log-normal Poisson with dropout);
    `noise`: the share of cells whose training label is swapped to a neighboring type."""
    rng = np.random.default_rng(seed)
    n_genes, cells_per_donor = N_GENES, cells_per_subject
    genes = np.array([f"Gene{i:05d}" for i in range(n_genes)])
    base = rng.normal(-2., .7, n_genes)
    means = np.tile(base, (len(CLASSES), 1))
    for i in range(len(CLASSES)):
        idx = np.arange(i * MARKERS, (i + 1) * MARKERS)
        means[i, idx] += 3.2
    means[3] = .65 * means[0] + .35 * means[3]
    means[4] = .7 * means[3] + .3 * means[4]
    counts, frames = [], []
    for d in range(subjects):
        y = rng.choice(len(CLASSES), cells_per_donor, p=PREVALENCE)
        effect = rng.normal(0, .5, n_genes)
        continuous = rng.normal(size=cells_per_donor)
        signal = means[y] + effect[None]
        signal[:, 500:550] += continuous[:, None] * .6
        signal[:, 600:650] += (np.where(y < 3, 1., -1.) * (1 if d < 8 else -1))[:, None]
        rate = np.exp(np.clip(signal, -8, 7))
        rate /= rate.sum(1, keepdims=True)
        library = rng.lognormal(np.log(1800), .6, cells_per_donor)
        mu = rate * library[:, None]
        if generator == "nb":
            x = rng.poisson(rng.gamma(4., mu / 4.))
            x = rng.binomial(x.astype(np.int64), .7)
        else:
            sigma = .9
            capture = rng.lognormal(0, .3, cells_per_donor)[:, None]
            lam = mu * capture * rng.lognormal(-sigma ** 2 / 2, sigma, mu.shape) * .7
            x = rng.poisson(lam)
            drop = 1 / (1 + np.exp(2.0 * (np.log(lam + 1e-9) + 0.5)))
            x = np.where(rng.random(x.shape) < drop, 0, x)
        observed = y.copy()
        flip = rng.random(cells_per_donor) < noise
        for i in np.flatnonzero(flip):
            observed[i] = rng.choice(NEIGHBOR[y[i]])
        index = [f"g2s{seed}_{generator}_n{int(noise * 100):02d}_d{d:02d}_c{i:04d}" for i in range(cells_per_donor)]
        frames.append(_cells(index, d, y, observed))
        counts.append(sparse.csr_matrix(x.astype(np.int32)))
    name = f"g2_{generator}_noise{int(noise * 100):02d}_s{seed}" + ("" if cells_per_subject == 600 else
                                                                     f"_c{cells_per_subject}")
    return Simulation(name, sparse.vstack(counts).tocsr(), genes, pd.concat(frames))


def scv4(seed: int, scenario: str = "clean", subjects: int = N_SUBJECTS) -> Simulation:
    """Simulator SCV4: scenario "clean" (gamma-Poisson counts, small subject effects, correct labels) or
    "overlap_noise" (Rare overlaps Sibling, larger subject effects, a nuisance that flips in subjects 9 to 12, counts
    thinned to 70%, and 8% of training labels redrawn at random)."""
    rng = np.random.default_rng(seed)
    n_genes, cells_per_donor = N_GENES, 600
    genes = np.array([f"Gene{i:05d}" for i in range(n_genes)])
    base = rng.normal(-2., .7, n_genes)
    means = np.tile(base, (len(CLASSES), 1))
    for i in range(len(CLASSES)):
        indices = np.arange(i * MARKERS, (i + 1) * MARKERS)
        means[i, indices] += 3.2
    means[3] = .65 * means[0] + .35 * means[3]
    if scenario == "overlap_noise":
        means[4] = .7 * means[3] + .3 * means[4]
    counts, frames = [], []
    for d in range(subjects):
        y = rng.choice(len(CLASSES), cells_per_donor, p=PREVALENCE)
        effect = rng.normal(0, .2 if scenario == "clean" else .5, n_genes)
        continuous = rng.normal(size=cells_per_donor)
        signal = means[y] + effect[None]
        signal[:, 500:550] += continuous[:, None] * .6
        if scenario == "overlap_noise":   # a nuisance that changes direction in later subjects, apart from the types
            signal[:, 600:650] += (np.where(y < 3, 1., -1.) * (1 if d < 8 else -1))[:, None]
        rate = np.exp(np.clip(signal, -8, 7))
        rate /= rate.sum(1, keepdims=True)
        library = rng.lognormal(np.log(3500 if scenario == "clean" else 1800), .6, cells_per_donor)
        mu = rate * library[:, None]
        latent = rng.gamma(4., mu / 4.)
        x = rng.poisson(latent).astype(np.float32)
        if scenario == "overlap_noise":
            x = rng.binomial(x.astype(np.int64), .7).astype(np.float32)
        observed = y.copy()
        if scenario == "overlap_noise":
            noisy = rng.random(cells_per_donor) < .08
            observed[noisy] = rng.integers(0, len(CLASSES), noisy.sum())
        index = [f"sim{seed}_{scenario}_d{d:02d}_c{i:04d}" for i in range(cells_per_donor)]
        frames.append(_cells(index, d, y, observed))
        counts.append(sparse.csr_matrix(x.astype(np.int32)))
    return Simulation(f"sim_{scenario}_{seed}", sparse.vstack(counts).tocsr(), genes, pd.concat(frames))


def _cells(index, subject, true, observed) -> pd.DataFrame:
    names = np.asarray(CLASSES)
    return pd.DataFrame(dict(subject=f"d{subject:02d}", true_label=names[true], training_label=names[observed]),
                        index=pd.Index(index, name="cell"))


def titrate(sim: Simulation, keep: int) -> np.ndarray:
    """Experiment 2A's training labels at one level: the titrated type (Common_A, or Common_B if Common_A has fewer
    than 100 cells in a subject) keeps its label on `keep` randomly chosen cells per subject (75, 30, 15, 8 or 3; seed
    20261124, as `src/experiments/exp1/titrate_partA.py`); its other cells keep their counts and true type but lose
    the label (EXCLUDED), so no method trains on them. Test subjects are scored on the true type."""
    labels = sim.cells.training_label.to_numpy().astype(object)
    subjects = sim.cells.subject.to_numpy()
    titrated = titrated_type(sim)
    rng = np.random.default_rng(TITRATION_SEED)
    out = labels.copy()
    for s in sorted(set(subjects)):
        idx = np.flatnonzero((subjects == s) & (labels == titrated))
        kept = set(rng.choice(idx, size=min(keep, len(idx)), replace=False).tolist())
        out[[i for i in idx if i not in kept]] = EXCLUDED
    return out


def composition(sim: Simulation) -> pd.DataFrame:
    """Per type: cells, share of all cells, its parent group, and the share of its cells whose training label is
    another type (and which)."""
    c = sim.cells
    swapped = c[c.training_label != c.true_label]
    rows = {}
    for t in CLASSES:
        n = int((c.true_label == t).sum())
        to = swapped[swapped.true_label == t].training_label.value_counts()
        rows[t] = {"cells": n, "share": n / len(c), "rare (under 3%)": n / len(c) < 0.03, "parent group": PARENTS[t],
                   "training label wrong": len(swapped[swapped.true_label == t]) / n if n else np.nan,
                   "swapped to": ", ".join(f"{k} ({v})" for k, v in to.items())}
    return pd.DataFrame(rows).T.rename_axis("type")


def marker_programs(sim: Simulation) -> pd.DataFrame:
    """Mean expression (log1p of counts per 10,000) of each type's 35 marker genes (columns) in the cells of each true
    type (rows): how far each type carries its own program and the others'."""
    x = sim.counts.astype(np.float64)
    x = sparse.diags(1e4 / np.maximum(np.asarray(x.sum(1)).ravel(), 1)) @ x
    x.data = np.log1p(x.data)
    blocks = np.column_stack([np.asarray(x[:, i * MARKERS:(i + 1) * MARKERS].mean(1)).ravel()
                              for i in range(len(CLASSES))])
    table = pd.DataFrame(blocks, columns=CLASSES).groupby(sim.cells.true_label.to_numpy()).mean()
    return table.loc[CLASSES].rename_axis(index="cells of type", columns="marker genes of")


def titrated_type(sim: Simulation) -> str:
    """2A's titrated type: Common_A, or Common_B if Common_A has fewer than 100 labeled cells in a subject."""
    labels = sim.cells.training_label
    per_subject = labels.eq("Common_A").groupby(sim.cells.subject).sum()
    return "Common_A" if per_subject.min() >= 100 else "Common_B"


def titration(sim: Simulation) -> pd.DataFrame:
    """Experiment 2A's levels on a set: per level, the titrated type's cells in each subject that keep their training
    label and those that lose it (a range when the subjects differ)."""
    subjects, titrated = sim.cells.subject.to_numpy(), titrated_type(sim)
    cells = pd.Series(sim.cells.true_label.to_numpy() == titrated).groupby(subjects).sum()
    rows = {}
    for level, keep in LEVELS.items():
        labels = pd.Series(titrate(sim, keep))
        rows[keep] = {"level": level, f"{titrated} cells": _span(cells),
                      "keep their label": _span(labels.eq(titrated).groupby(subjects).sum()),
                      "lose it": _span(labels.eq(EXCLUDED).groupby(subjects).sum())}
    return pd.DataFrame(rows).T.rename_axis("labels kept per subject")


def _span(values) -> str:
    lo, hi = int(min(values)), int(max(values))
    return f"{lo:,}" if lo == hi else f"{lo:,} to {hi:,}"
