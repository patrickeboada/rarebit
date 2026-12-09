#!/usr/bin/env python3
"""Experiment 5 checks added after the scores were read. Read-only on <LAB_SERVER>; prints only.
Hashed before use; its output is saved as results/post_hoc_checks.txt.

1. The 6 rule checks, recomputed from the raw prediction files with this code, not score_exp1.py's.
2. Rarebit's release outcome (`resolution`) for every cell: Experiment 5's two noisy runs, Experiment 1's clean and
   20%-wrong CITE-seq runs, and Experiment 3's clean run.
3. On the noisy sets, Rarebit's calls against the training label (`observed_label`) and against the truth
   (`reference_label`).
4. Training labels of the three rare types in each noisy set.
Usage (on <LAB_SERVER>): python -I - < post_hoc_checks_exp5.py
"""
import glob

import anndata as ad
import numpy as np
import pandas as pd

P = "<DATA_ROOT>"
Y = f"{P}/rarebit_exp5_20261130"
SETS = ["citeseq_cap1000_uni20", "citeseq_cap1000_uni20b"]
RARE = ["HSPC", "pDC", "Plasmablast"]


def predictions(run, arm):
    files = sorted(glob.glob(f"{run}/comparators/{arm}/fold_*/predictions.csv.gz"))
    if len(files) != 8:
        raise ValueError(f"{run} {arm}: {len(files)} folds")
    return pd.concat([pd.read_csv(f, usecols=["cell_barcode", "reference_label", "prediction"], dtype=str)
                      for f in files], ignore_index=True)


print("1. Rule checks recomputed (recall and F1 of Rarebit against the higher of scANVI's and CellTypist's; "
      "pass if each is at least that minus 0.02)")
passes = []
for s in SETS:
    run = f"{Y}/runs/{s}"
    m = {"Rarebit": pd.read_csv(f"{run}/library/library_predictions.csv.gz",
                                usecols=["cell_barcode", "reference_label", "prediction"], dtype=str),
         "scANVI": predictions(run, "scanvi_cvae_genes"), "CellTypist": predictions(run, "celltypist")}
    same = all(set(v.cell_barcode) == set(m["Rarebit"].cell_barcode) and v.cell_barcode.is_unique for v in m.values())
    res = {}
    for k, v in m.items():
        truth, pred = v.reference_label.to_numpy(), v.prediction.to_numpy()
        for t in RARE:
            tp = int(((truth == t) & (pred == t)).sum())
            r, p = tp / int((truth == t).sum()), (tp / int((pred == t).sum()) if (pred == t).any() else 0.0)
            res[k, t] = (r, 2 * r * p / (r + p) if r + p else 0.0)
    for t in RARE:
        br = max(res["scANVI", t][0], res["CellTypist", t][0])
        bf = max(res["scANVI", t][1], res["CellTypist", t][1])
        rr, rf = res["Rarebit", t]
        ok = rr >= br - 0.02 and rf >= bf - 0.02
        passes.append(ok)
        print(f"  {s:24s} {t:12s} recall {rr:.4f} vs {br:.4f} ({rr - br:+.4f})  F1 {rf:.4f} vs {bf:.4f} "
              f"({rf - bf:+.4f})  pass {ok}")
    print(f"  {s}: cells per method {[len(v) for v in m.values()]}; same cells, each once: {same}")
print(f"  all 6 pass: {all(passes)}")

print("\n2. Rarebit's release outcome per cell (count, share)")
runs = [f"{Y}/runs/{s}" for s in SETS] + [f"{P}/rarebit_exp1_20261124/runs/citeseq_clean",
                                          f"{P}/rarebit_exp1_20261124/runs/citeseq_noise20",
                                          f"{P}/rarebit_exp3_20261125/runs/citeseq_cap1000"]
for run in runs:
    f = pd.read_csv(f"{run}/library/library_predictions.csv.gz", usecols=["resolution"], dtype=str)
    vc = f.resolution.value_counts()
    print(f"  {run.replace(P + '/', '')}: {len(f)} cells; "
          + "; ".join(f"{k} {v} ({v / len(f):.4%})" for k, v in vc.items()))

print("\n3. Rarebit's calls on the noisy sets against the training label and the truth (held-out cells)")
for s in SETS:
    obs = ad.read_h5ad(f"{Y}/data/noisy/{s}/counts.h5ad", backed="r").obs
    obs.index = obs.index.astype(str)
    lib = pd.read_csv(f"{Y}/runs/{s}/library/library_predictions.csv.gz", usecols=["cell_barcode", "prediction"],
                      dtype=str).set_index("cell_barcode")
    o = obs.loc[lib.index]
    pred = lib.prediction.to_numpy()
    lab, tru = o.observed_label.astype(str).to_numpy(), o.reference_label.astype(str).to_numpy()
    right = pred == tru
    print(f"  {s}: {len(lib)} cells; call differs from training label {np.mean(pred != lab):.4f}; from truth "
          f"{np.mean(~right):.4f}; training label differs from truth {np.mean(lab != tru):.4f}; among correct "
          f"calls, training label differs {np.mean(lab[right] != tru[right]):.4f}")

print("\n4. Training labels of the three rare types")
for s in SETS:
    o = ad.read_h5ad(f"{Y}/data/noisy/{s}/counts.h5ad", backed="r").obs
    lab, tru = o.observed_label.astype(str).to_numpy(), o.reference_label.astype(str).to_numpy()
    for t in RARE:
        labeled = lab == t
        print(f"  {s} {t}: true {int((tru == t).sum())}; true keeping the label {int(((tru == t) & labeled).sum())}; "
              f"labeled {int(labeled.sum())}; labeled but another type {int((labeled & (tru != t)).sum())} "
              f"({np.mean(tru[labeled] != t):.3f})")
