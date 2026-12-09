#!/usr/bin/env python3
"""Scorer of 2A, 1A, 2B and 1B (one config each). Hashed before the first training run.

Each setting is a finished dataset folder with:
  library/library_predictions.csv.gz                      (Rarebit: nbcvae 1.1.0 library, column `prediction`)
  comparators/celltypist/fold_*/predictions.csv.gz        (CellTypist 1.7.1)
  comparators/scanvi_cvae_genes/fold_*/predictions.csv.gz (scANVI 1.3.3 on the Rarebit gene panel)
`prediction` is the most probable type of each held-out cell (temperature scaling does not change it); no release
step is used. Truth is `reference_label`. Measures, for each rare type, pooled over all held-out cells of the
setting: recall, precision, F1; macro-F1 over all true types as context.

Rule: in each setting with in_rule true and each listed type, Rarebit passes if its recall >= max(scANVI,
CellTypist) - 0.02 and its F1 >= max(scANVI, CellTypist) - 0.02. Overall wording "at least as good as both
published tools" only if every in-rule (setting, type) passes; otherwise "not in every setting".

Checks (a failed check marks the setting invalid, and it is reported, not scored):
  - every method's frames hold the same cells, each exactly once;
  - if `source_counts` is given: the true count of each listed type per subject equals the source dataset's
    (hidden-label cells are scored on their truth).
Config: JSON list of {"setting", "part", "dir", "types": [...], "in_rule": bool, "source_counts": path or null}.
Usage: python score_exp1.py --config CONFIG.json --out OUT_DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 0.02
METHODS = {"Rarebit": "library", "scANVI": "comparators/scanvi_cvae_genes", "CellTypist": "comparators/celltypist"}


def load(dirpath, method):
    sub = Path(dirpath) / METHODS[method]
    if method == "Rarebit":
        files = [sub / "library_predictions.csv.gz"]
    else:
        files = sorted(sub.glob("fold_*/predictions.csv.gz"))
    files = [f for f in files if f.exists()]
    if not files:
        return None
    f = pd.concat([pd.read_csv(p, usecols=["cell_barcode", "reference_label", "prediction"],
                               dtype={"cell_barcode": str}) for p in files], ignore_index=True)
    return f


def type_scores(truth, pred, t):
    tp = int(((truth == t) & (pred == t)).sum())
    n_true = int((truth == t).sum())
    n_pred = int((pred == t).sum())
    rec = tp / n_true if n_true else float("nan")
    prec = tp / n_pred if n_pred else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(n_true=n_true, n_pred=n_pred, tp=tp, recall=rec, precision=prec, f1=f1)


def macro_f1(truth, pred):
    vals = [type_scores(truth, pred, t)["f1"] for t in sorted(set(truth))]
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    rows, checks = [], []
    for s in cfg:
        frames = {m: load(s["dir"], m) for m in METHODS}
        ok, notes = True, []
        missing = [m for m, f in frames.items() if f is None]
        if missing:
            ok = False
            notes.append(f"missing predictions: {missing}")
        else:
            sets = {m: f.cell_barcode for m, f in frames.items()}
            base = set(sets["Rarebit"])
            for m, cb in sets.items():
                if cb.duplicated().any():
                    ok = False
                    notes.append(f"{m}: duplicated cells")
                if set(cb) != base:
                    ok = False
                    notes.append(f"{m}: cell set differs from Rarebit's")
            if s.get("source_counts"):
                import anndata as ad
                src = ad.read_h5ad(s["source_counts"], backed="r").obs
                ref = frames["Rarebit"].set_index("cell_barcode").reference_label
                for t in s["types"]:
                    want = src.reference_label.astype(str).eq(t).groupby(src.donor_id.astype(str)).sum()
                    got = ref[ref.eq(t)].index.map(src.donor_id.astype(str).to_dict()).value_counts()
                    got = got.reindex(want.index, fill_value=0)
                    if not (want.to_numpy() == got.to_numpy()).all():
                        ok = False
                        notes.append(f"{t}: true count per subject differs from the source")
        checks.append(dict(setting=s["setting"], valid=ok, notes="; ".join(notes)))
        if not ok:
            continue
        for m, f in frames.items():
            truth = f.reference_label.astype(str).to_numpy()
            pred = f.prediction.astype(str).to_numpy()
            mf1 = macro_f1(truth, pred)
            for t in s["types"]:
                rows.append(dict(setting=s["setting"], part=s["part"], in_rule=bool(s["in_rule"]), type=t,
                                 method=m, macro_f1=mf1, **type_scores(truth, pred, t)))
    scores = pd.DataFrame(rows)
    pd.DataFrame(checks).to_csv(a.out / "checks.csv", index=False)
    scores.to_csv(a.out / "scores.csv", index=False)
    rule = []
    if len(scores):
        for (st, t), g in scores.groupby(["setting", "type"], sort=False):
            g = g.set_index("method")
            best_rec = max(g.loc["scANVI", "recall"], g.loc["CellTypist", "recall"])
            best_f1 = max(g.loc["scANVI", "f1"], g.loc["CellTypist", "f1"])
            rr, rf = g.loc["Rarebit", "recall"], g.loc["Rarebit", "f1"]
            rule.append(dict(setting=st, type=t, in_rule=bool(g.in_rule.iloc[0]),
                             rarebit_recall=rr, best_published_recall=best_rec, recall_margin=rr - best_rec,
                             rarebit_f1=rf, best_published_f1=best_f1, f1_margin=rf - best_f1,
                             passes=bool(rr >= best_rec - TOL and rf >= best_f1 - TOL)))
    rule = pd.DataFrame(rule)
    rule.to_csv(a.out / "rule.csv", index=False)
    invalid = [c["setting"] for c in checks if not c["valid"]]
    inr = rule[rule.in_rule] if len(rule) else rule
    in_rule_settings = {s["setting"] for s in cfg if s["in_rule"]}
    invalid_in_rule = [st for st in invalid if st in in_rule_settings]
    every = bool(len(inr) and inr.passes.all() and not invalid_in_rule)
    failing = inr[~inr.passes][["setting", "type"]].values.tolist() if len(inr) else []
    summary = dict(tolerance=TOL, settings=len(cfg), invalid_settings=invalid,
                   wording="at least as good as both published tools" if every else "not in every setting",
                   failing_in_rule=failing)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if len(rule):
        print(rule.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
