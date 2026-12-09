#!/usr/bin/env python3
"""Experiment 1, Part A: G2 simulations with 3,000 cells per subject, seeds 41 and 42.

A copy of the benchmark's G2 simulator (`g01_simulate.py`, not included). The only changes: `cells_per_donor` is 3000
instead of 600; `main()` writes only the negative-binomial generator without label noise for seeds 41 and 42; `emit`
is imported from the lab's dataset helper (`prepare_stacked_cvae_cross_dataset.py`, not included).
Usage: python sim_partA.py --output DIR --helpers HELPER_DIR
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

CLASSES = ["Common_A", "Common_B", "Common_C", "Sibling", "Rare", "UltraRare"]
NEIGHBOUR = {0: [3], 1: [2], 2: [1], 3: [0, 4], 4: [3, 5], 5: [4]}
PREVALENCE = np.array([.38, .26, .18, .15, .025, .005])
CELLS_PER_DONOR = 3000  # the only change to the generator (was 600)


def simulate(emit, output, seed, generator, noise):
    rng = np.random.default_rng(seed)
    n_genes, n_donors, cells_per_donor = 3000, 12, CELLS_PER_DONOR
    genes = np.array([f"Gene{i:05d}" for i in range(n_genes)])
    base = rng.normal(-2., .7, n_genes)
    means = np.tile(base, (len(CLASSES), 1))
    programs = {}
    for i, c in enumerate(CLASSES):
        idx = np.arange(i * 35, (i + 1) * 35)
        means[i, idx] += 3.2
        programs[c] = " ".join(genes[idx[:12]])
    means[3] = .65 * means[0] + .35 * means[3]
    means[4] = .7 * means[3] + .3 * means[4]
    counts, frames = [], []
    for d in range(n_donors):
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
            observed[i] = rng.choice(NEIGHBOUR[y[i]])
        index = [f"g2s{seed}_{generator}_n{int(noise * 100):02d}_d{d:02d}_c{i:04d}" for i in range(cells_per_donor)]
        frames.append(pd.DataFrame(dict(
            donor_id=f"d{d:02d}", condition="synthetic", reference_label=np.asarray(CLASSES)[y],
            observed_label=np.asarray(CLASSES)[observed], sampling_weight=1., unit_authority="synthetic_donor",
            continuous_state=continuous), index=index))
        counts.append(sparse.csr_matrix(x.astype(np.float32)))
    name = f"g2_{generator}_noise{int(noise * 100):02d}_s{seed}_c{cells_per_donor}"
    return emit(output, name, sparse.vstack(counts), genes, pd.concat(frames),
                {c: ("Related" if c in ["Common_A", "Sibling", "Rare", "UltraRare"] else c) for c in CLASSES},
                programs, [Path(__file__)], species="synthetic",
                authority="known_latent_truth_simulation_not_biological_validation",
                extra=dict(simulation_seed=seed, generator=generator, label_noise=noise,
                           label_noise_kind="neighbour_swap", label_noise_training_truth_is_not_used=True,
                           true_class_prevalence=dict(zip(CLASSES, PREVALENCE.tolist())),
                           cells_per_donor=cells_per_donor, experiment="rarebit_exp1_partA_plan_4933ea11"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--helpers", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.helpers))
    from prepare_stacked_cvae_cross_dataset import emit  # noqa: E402
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in [41, 42]:
        simulate(emit, args.output, seed, "nb", 0.0)


if __name__ == "__main__":
    main()
