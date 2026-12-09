#!/usr/bin/env python3
"""P3: recomputes the keep rule from RESULTS_DIR/scores.csv with code written after scoring, not the scorer's, and
compares it with RESULTS_DIR/rules.json. A check of the write-up, not a score.

usage: check_rules_p3.py RESULTS_DIR   (prints every compared value; exit 0 when all decisions agree)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

res = Path(sys.argv[1])
sc, r = pd.read_csv(res / "scores.csv"), json.loads((res / "rules.json").read_text())
roots = ["A", "B", "C"]
T = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25")]
P = ["citeseq_clean", "citeseq_noise20"]
G2c = [f"g2_{g}_noise00_s{s}" for g in ("nb", "lnzi") for s in ("11", "12")]
G2n = [x.replace("noise00", "noise20") for x in G2c]
N = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20"] + G2c + G2n
piv = sc.pivot_table(index=["set", "root"], columns="arm", values=["rare_recall", "rare_precision", "macro_f1"])


def gain(col, arm, sets, root=None):
    rs = roots if root is None else [root]
    return np.mean([np.mean([piv.loc[(s, x), (col, arm)] - piv.loc[(s, x), (col, "B0s")] for x in rs]) for s in sets])


def b0_range(col, sets):
    vals = [np.mean([piv.loc[(s, x), (col, "B0s")] for s in sets]) for x in roots]
    return max(vals) - min(vals)


worst, n, agree = 0.0, 0, True
for arm in ("R1", "R2"):
    R = r["variants"][arm]
    g = {k: gain("rare_recall", arm, v) for k, v in (("T", T), ("P", P), ("N", N))}
    delta = float(np.mean(list(g.values())))
    droot = {x: float(np.mean([gain("rare_recall", arm, v, x) for v in (T, P, N)])) for x in roots}
    met = dict(K1=delta >= 0.020, K2=all(d > 0 for d in droot.values()), K3=all(x >= -0.010 for x in g.values()))
    pairs = [("Delta", delta, R["delta"])] + [(f"group {k}", g[k], R["groups"][k]) for k in g] + \
            [(f"Delta at {x}", droot[x], R["parts"]["K2"]["value"][x]) for x in roots]
    for part, sets, floor in (("H1", ["ifnb_clean", "lake_epi_devA", "lake_epi_devB", "citeseq_clean"], 0.003),
                              ("H2", ["ifnb_uni20", "ifnb_nbr20", "citeseq_noise20"], 0.005)):
        ok = True
        for s, it in zip(sets, R["parts"][part]["items"]):
            assert it["key"] == s
            gg, tol = gain("macro_f1", arm, [s]), max(floor, b0_range("macro_f1", [s]))
            pairs += [(f"{part} {s} gain", gg, it["gain"]), (f"{part} {s} tolerance", tol, it["tolerance"])]
            ok &= gg >= -tol
        met[part] = ok
    ok = True
    for (name, sets, floor), it in zip((("sims_clean", G2c, 0.003), ("sims_noisy", G2n, 0.005), ("titration", T, 0.003)),
                                       R["parts"]["H3"]["items"]):
        assert it["key"] == name
        m_arm = [np.mean([piv.loc[(s, x), ("macro_f1", arm)] for s in sets]) for x in roots]
        m_b0 = [np.mean([piv.loc[(s, x), ("macro_f1", "B0s")] for s in sets]) for x in roots]
        gg, tol = float(np.mean(np.array(m_arm) - np.array(m_b0))), max(floor, max(m_b0) - min(m_b0))
        pairs += [(f"H3 {name} gain", gg, it["gain"]), (f"H3 {name} tolerance", tol, it["tolerance"])]
        ok &= gg >= -tol
    met["H3"] = ok
    ok = True
    for (k, sets), it in zip((("T", T), ("P", P), ("N", N)), R["parts"]["H4"]["items"]):
        gg = gain("rare_precision", arm, sets)
        pairs.append((f"H4 {k} gain", gg, it["gain"]))
        ok &= gg >= -0.020
    met["H4"] = ok
    kept = all(met.values())
    same = all(met[p] == R["parts"][p]["met"] for p in met) and kept == R["kept"]
    agree &= same
    print(f"{arm}: decisions {'agree' if same else 'DIFFER'}: " + ", ".join(f"{p} {'met' if v else 'not met'}"
                                                                         for p, v in met.items()) + f"; kept {kept}")
    for name, mine, theirs in pairs:
        worst, n = max(worst, abs(mine - theirs)), n + 1
        print(f"  {name}: recomputed {mine:+.6f}, rules.json {theirs:+.6f}")
print(f"values compared {n}, largest difference {worst:.1e}; all decisions agree: {agree}")
sys.exit(0 if agree else 1)
