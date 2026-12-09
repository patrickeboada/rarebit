#!/usr/bin/env python3
"""No-new-data reference for the P3 rule (Experiment 2's keep rule, reused unchanged).

Reads Experiment 2's scored table (B0 rows only: the default at seed roots A, B, C on its 25 sets) and asks, by
simulation: (1) how often would an arm with no real effect fail at least one macro-F1 guard (H1 to H3), and (2) how
often would it pass K1 (Delta at least +0.020) together with K2 (Delta above 0 at each root) by seed variation alone.
Model: the arm's and B0's three root values are independent draws with B0's per-root standard deviation per set
(independence overstates the noise for P3, whose arms share B0's trained bodies, so both rates are upper bounds).

usage: rule_reference_p3.py data/results/exp3/3A_scores.csv
"""
import sys

import numpy as np
import pandas as pd

DRAWS, SEED = 100_000, 20261125
G2_CLEAN = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
G2_NOISY = [f"g2_{g}_noise20_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
TITR = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
GROUPS = {"T": TITR, "P": ["citeseq_clean", "citeseq_noise20"],
          "N": ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"] + G2_CLEAN + G2_NOISY}
H1 = ["ifnb_clean", "lake_epi_devA", "lake_epi_devB", "citeseq_clean"]
H2 = ["ifnb_uni20", "ifnb_nbr20", "citeseq_noise20"]
H3 = {"sims_clean": (G2_CLEAN, 0.003), "sims_noisy": (G2_NOISY, 0.005), "titration": (TITR, 0.003)}


def main(path):
    d = pd.read_csv(path)
    d = d[d.arm == "B0"]
    sd = {c: d.groupby("set")[c].std(ddof=1) for c in ("macro_f1", "rare_recall")}
    rng = np.random.default_rng(SEED)

    def draws(s, col):
        return rng.normal(0, sd[col][s], (DRAWS, 3)), rng.normal(0, sd[col][s], (DRAWS, 3))

    fails = {}
    for sets_, floor in ((H1, 0.003), (H2, 0.005)):
        for s in sets_:
            a, b = draws(s, "macro_f1")
            fails[s] = (a.mean(1) - b.mean(1)) < -np.maximum(floor, b.max(1) - b.min(1))
    for name, (sets_, floor) in H3.items():
        a = np.mean([draws(s, "macro_f1")[0] for s in sets_], axis=0)
        b = np.mean([draws(s, "macro_f1")[1] for s in sets_], axis=0)
        fails[name] = (a.mean(1) - b.mean(1)) < -np.maximum(floor, b.max(1) - b.min(1))
    any_fail = np.any(np.column_stack(list(fails.values())), axis=1)
    print("per-root SD of B0 macro-F1 (median over sets):", round(float(sd["macro_f1"].median()), 4))
    print(f"{'guard':22s} {'null fail':>9s}")
    for k, v in fails.items():
        print(f"{k:22s} {v.mean():9.4f}")
    print(f"at least one macro-F1 guard fails for an arm with no effect: {any_fail.mean():.4f}")
    groups_by_root = []
    for g, sets_ in GROUPS.items():
        diffs = []
        for s in sets_:
            a, b = draws(s, "rare_recall")
            diffs.append(a - b)
        groups_by_root.append(np.mean(diffs, axis=0))  # (DRAWS, 3) per-root group gain
    delta_by_root = np.mean(groups_by_root, axis=0)
    delta = delta_by_root.mean(1)
    print("per-root SD of B0 rare-type recall (median over rule sets):",
          round(float(sd["rare_recall"][sum(GROUPS.values(), [])].median()), 4))
    print("SD of Delta for an arm with no effect:", round(float(delta.std()), 4))
    print("chance that K1 (Delta >= +0.020) holds:", f"{(delta >= 0.020).mean():.5f}")
    print("chance that K1 and K2 both hold:", f"{((delta >= 0.020) & (delta_by_root > 0).all(1)).mean():.5f}")


if __name__ == "__main__":
    main(sys.argv[1])
