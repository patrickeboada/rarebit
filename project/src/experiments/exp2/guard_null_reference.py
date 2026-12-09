#!/usr/bin/env python3
"""No-data reference for the macro-F1 guards of Experiment 2's keep rule.

Question: how often would a variant no different from the default (B0) fail at least one macro-F1 guard by seed
variation alone? No prediction file is read. B0's SD across seed sets (five member seeds each) comes from earlier
development runs' stored scores; sets without three stored seed sets get an assumed SD (below).

Model: B0 and the variant each draw three root values from N(mu, sd^2), independently (independence is the
conservative case: shared seeds would make differences smaller). A guard fails when
mean(variant) - mean(B0) < -max(floor, K * range(B0's three values)), K = 1. The table also gives the
share of draws in which a variant that is truly lower by twice the floor fails the guard (its power), and the
same two rates for K = 1.5, a looser alternative that was considered and not chosen.

Usage: python guard_null_reference.py <stage2 scores.csv>
"""
import sys

import numpy as np
import pandas as pd

DRAWS, SEED, K, K_ALT = 200_000, 20261124, 1.0, 1.5
DEV_REAL_CLEAN = ["ifnb_clean", "lake_epi_devA", "lake_epi_devB"]
DEV_REAL_NOISY = ["ifnb_uni20", "ifnb_nbr20"]
SIM_CLEAN = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
SIM_NOISY = [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
# Assumptions for sets with no stored B0 at three roots (stated in advance):
ASSUMED = {"citeseq_clean": 0.0027, "citeseq_noise20": 0.0050, "titration_mean_of_8": 0.0030}


def main(path):
    d = pd.read_csv(path)
    d = d[d.arm == "B0"]
    sd = {s: float(d[d.set == s].macro_f1.std(ddof=1)) for s in DEV_REAL_CLEAN + DEV_REAL_NOISY}
    for name, sets in (("sims_clean_mean_of_4", SIM_CLEAN), ("sims_noisy_mean_of_4", SIM_NOISY)):
        sd[name] = float(d[d.set.isin(sets)].groupby("root").macro_f1.mean().std(ddof=1))
    sd.update(ASSUMED)
    floor = {s: 0.003 for s in DEV_REAL_CLEAN + ["citeseq_clean", "sims_clean_mean_of_4", "titration_mean_of_8"]}
    floor.update({s: 0.005 for s in DEV_REAL_NOISY + ["citeseq_noise20", "sims_noisy_mean_of_4"]})
    rng = np.random.default_rng(SEED)
    fails = {K: {}, K_ALT: {}}
    power = {K: {}, K_ALT: {}}
    for s, v in sd.items():
        b = rng.normal(0, v, (DRAWS, 3))
        a = rng.normal(0, v, (DRAWS, 3))
        diff, rng_b = a.mean(1) - b.mean(1), b.max(1) - b.min(1)
        for k in (K, K_ALT):
            tol = np.maximum(floor[s], k * rng_b)
            fails[k][s] = diff < -tol
            power[k][s] = float(np.mean(diff - 2 * floor[s] < -tol))
    print(f"{'guard':24s} {'sd per root':>11s} {'floor':>6s} {'null fail K=1':>13s} {'power K=1':>9s} "
          f"{'null fail K=1.5':>15s} {'power K=1.5':>11s}")
    for s in sd:
        print(f"{s:24s} {sd[s]:11.4f} {floor[s]:6.3f} {fails[K][s].mean():13.4f} {power[K][s]:9.2f} "
              f"{fails[K_ALT][s].mean():15.4f} {power[K_ALT][s]:11.2f}")
    for k in (K, K_ALT):
        any_fail = np.any(np.column_stack(list(fails[k].values())), axis=1)
        print(f"K = {k}: at least one of {len(sd)} guards fails for a variant equal to B0: {any_fail.mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
