#!/usr/bin/env python3
"""No-new-data reference for the P3b development rule (Stage 1), written before the plan was fixed.

Reads Experiment 2's scored table, B0 rows only (the default at seed roots A, B and C on its 25 sets), and asks by
simulation how often an arm with no real effect would:
  (1) meet D1 (titration group gain T at least +0.020) and D2 (T above 0 at each root);
  (2) fail D3 (P or N group gain below -0.010);
  (3) fail at least one macro-F1 guard H1 to H3 (Experiment 2's guards, unchanged; P3 measured 4.1%).
Model: as in rule_reference_p3.py. P3b's arms share B0's trained networks, so the rates below are upper bounds.

usage: rule_reference_p3b.py data/results/exp3/3A_scores.csv
"""
import sys

import numpy as np
import pandas as pd

DRAWS, SEED = 100_000, 20261130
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

    def gain_by_root(sets_, col):
        """(DRAWS, 3): per-root group gain of an arm with no effect (mean over the group's sets)."""
        return np.mean([rng.normal(0, sd[col][s], (DRAWS, 3)) - rng.normal(0, sd[col][s], (DRAWS, 3))
                        for s in sets_], axis=0)

    g = {k: gain_by_root(v, "rare_recall") for k, v in GROUPS.items()}
    t = g["T"].mean(1)
    print("per-root SD of B0 rare-type recall, titration sets:",
          ", ".join(f"{s.split('__')[0][-12:]} p{s.split('__p')[1]} {sd['rare_recall'][s]:.4f}" for s in TITR))
    print("SD of the T gain (three-root mean) for an arm with no effect:", round(float(t.std()), 4))
    print("chance that D1 (T >= +0.020) holds:", f"{(t >= 0.020).mean():.5f}")
    print("chance that D1 and D2 (T > 0 at each root) both hold:",
          f"{((t >= 0.020) & (g['T'] > 0).all(1)).mean():.5f}")
    for k in ("P", "N"):
        x = g[k].mean(1)
        print(f"SD of the {k} gain for an arm with no effect: {x.std():.4f}; chance it is below -0.010: "
              f"{(x < -0.010).mean():.5f}")
    d3 = (g["P"].mean(1) < -0.010) | (g["N"].mean(1) < -0.010)
    print("chance that D3 fails for an arm with no effect:", f"{d3.mean():.5f}")

    fails = []
    for sets_, floor in ((H1, 0.003), (H2, 0.005)):
        for s in sets_:
            a, b = rng.normal(0, sd["macro_f1"][s], (DRAWS, 3)), rng.normal(0, sd["macro_f1"][s], (DRAWS, 3))
            fails.append((a.mean(1) - b.mean(1)) < -np.maximum(floor, b.max(1) - b.min(1)))
    for sets_, floor in H3.values():
        a = np.mean([rng.normal(0, sd["macro_f1"][s], (DRAWS, 3)) for s in sets_], axis=0)
        b = np.mean([rng.normal(0, sd["macro_f1"][s], (DRAWS, 3)) for s in sets_], axis=0)
        fails.append((a.mean(1) - b.mean(1)) < -np.maximum(floor, b.max(1) - b.min(1)))
    print("chance that at least one macro-F1 guard (H1 to H3) fails for an arm with no effect:",
          f"{np.any(np.column_stack(fails), axis=1).mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
