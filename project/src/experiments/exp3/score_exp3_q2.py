#!/usr/bin/env python3
"""Experiment 3, Q2 scorer. Hashed before the first training run; run once.

For each titrated dataset it compares Rarebit default (RUNS/<ds>/library) with Rarebit semi-supervised
(RUNS/<ds>/ss/library) on the same cells. The call is `prediction`, the truth `reference_label`. Measures: recall of
HSPC, pDC and Plasmablast, and macro-F1 over all true types.
Rule:
- S1: the mean recall gain over levels 10, 5 and 2 (2 seeds x 3 types = 18 values) is at least +0.020.
- S2: the mean gain at each of levels 10, 5 and 2 is above 0.
- S3: the macro-F1 difference is at least -0.005 on average over those 6 datasets, and at least -0.010 on each.
Level 1 is reported only.
Usage: python -I score_exp3_q2.py --runs RUNS_DIR --out OUT_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RARE = ["HSPC", "pDC", "Plasmablast"]
LEVELS = [10, 5, 2, 1]
RULE_LEVELS = [10, 5, 2]
SEEDS = [20261124, 20261125]


def load(path):
    f = pd.read_csv(path, usecols=["cell_barcode", "reference_label", "prediction"], dtype={"cell_barcode": str})
    if not f.cell_barcode.is_unique:
        raise AssertionError(f"{path}: duplicated cells")
    return f.set_index("cell_barcode").sort_index()


def recall(truth, pred, t):
    m = truth == t
    return float((pred[m] == t).mean()) if m.any() else float("nan")


def macro_f1(truth, pred):
    vals = []
    for t in sorted(set(truth)):
        tp = ((truth == t) & (pred == t)).sum()
        n_true, n_pred = (truth == t).sum(), (pred == t).sum()
        r = tp / n_true if n_true else 0.0
        p = tp / n_pred if n_pred else 0.0
        vals.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows, mrows = [], []
    for seed in SEEDS:
        for level in LEVELS:
            ds = f"citeseq_cap1000__rare{level}__s{seed}"
            d = load(a.runs / ds / "library" / "library_predictions.csv.gz")
            s = load(a.runs / ds / "ss" / "library" / "library_predictions.csv.gz")
            if not d.index.equals(s.index) or not (d.reference_label == s.reference_label).all():
                raise AssertionError(f"{ds}: default and semi-supervised frames differ in cells or truth")
            truth = d.reference_label.astype(str).to_numpy()
            pd_, ps_ = d.prediction.astype(str).to_numpy(), s.prediction.astype(str).to_numpy()
            for t in RARE:
                rd, rs = recall(truth, pd_, t), recall(truth, ps_, t)
                rows.append(dict(dataset=ds, seed=seed, level=level, type=t, n_true=int((truth == t).sum()),
                                 recall_default=rd, recall_semi=rs, gain=rs - rd))
            md, ms = macro_f1(truth, pd_), macro_f1(truth, ps_)
            mrows.append(dict(dataset=ds, seed=seed, level=level, macro_f1_default=md, macro_f1_semi=ms,
                              difference=ms - md))
    g = pd.DataFrame(rows)
    m = pd.DataFrame(mrows)
    g.to_csv(a.out / "q2_recall.csv", index=False)
    m.to_csv(a.out / "q2_macro_f1.csv", index=False)
    rg = g[g.level.isin(RULE_LEVELS)]
    rm = m[m.level.isin(RULE_LEVELS)]
    s1 = float(rg.gain.mean())
    s2 = {int(k): float(v) for k, v in rg.groupby("level").gain.mean().items()}
    s3_mean, s3_min = float(rm.difference.mean()), float(rm.difference.min())
    parts = dict(S1=dict(value=s1, needed=0.020, met=bool(s1 >= 0.020)),
                 S2=dict(values=s2, needed="each > 0", met=bool(all(v > 0 for v in s2.values()))),
                 S3=dict(mean=s3_mean, minimum=s3_min, needed="mean >= -0.005 and each >= -0.010",
                         met=bool(s3_mean >= -0.005 and s3_min >= -0.010)))
    ok = all(p["met"] for p in parts.values())
    summary = dict(rule_levels=RULE_LEVELS, parts=parts,
                   wording="semi-supervised training raised rare-type recall" if ok
                   else "semi-supervised training did not raise rare-type recall enough",
                   failing=[k for k, p in parts.items() if not p["met"]],
                   level1_mean_gain=float(g[g.level == 1].gain.mean()))
    (a.out / "q2_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(g.groupby(["level", "type"])[["recall_default", "recall_semi", "gain"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
