#!/usr/bin/env python3
"""Experiment 4, gate Q-a GPU part, on the package's toy dataset (no real data, no score):
- arm B0 equals the package members, file for file, on the GPU;
- D6 and H6 have the same files and rows as B0, finite probabilities that sum to 1, and differ from B0; H6's records
  carry the parents of the contract's class registry; every fold of D6 and H6 has its completion marker;
- `nbcvae library` (every_donor_bound) reads the views of B0, D6 and H6 and writes readable predictions.

usage: gpu_smoke_exp4.py WORKDIR [DEVICE]   (PYTHONPATH = the staged package's src; writes WORKDIR/gpu_smoke.json;
DEVICE cuda:0 by default, cpu for the local test)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbcvae import harness
from nbcvae.library import select_library
from nbcvae.member_variants import train_variant
from nbcvae.mlp_members import train_members
from nbcvae.prepare import prepare_dataset
from nbcvae.stacked_cvae.datasets import load_benchmark
from nbcvae.toy import make_toy_anndata

MLP = ["e7", "e8", "gate", "e8gate"]
ARMS = ("D6", "H6")
work = Path(sys.argv[1])
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
adata = make_toy_anndata(n_donors=8, cells_per_class=20, n_classes=4, n_genes=150, seed=1)
contract = prepare_dataset(adata, work / "toy", label_key="cell_type", donor_key="donor",
                           parent_by_class=adata.uns["toy_parents"], marker_programs=adata.uns["toy_markers"])
run = work / "run"
harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--device", device, "--epochs", "2",
              "--gene-budget", "100", "--batch-size", "128", "--no-stress", "--reduced-comparators", "--smoke"])
quiet = dict(device=device, seeds=(1, 2, 3, 4, 5), log=lambda *a: None)
train_members(contract, run, work / "default", **quiet)
report, checks = {"device": device}, {}
for arm in ("B0",) + ARMS:
    t0 = time.time()
    train_variant(contract, run, work / arm, arm, **quiet)
    report[f"{arm} seconds"] = round(time.time() - t0, 1)


def files(d):
    return sorted(p.relative_to(d) for p in d.rglob("predictions.npz"))


ref = files(work / "default")
eq = [np.array_equal(np.load(work / "default" / f)["probability"], np.load(work / "B0" / f)["probability"])
      and np.array_equal(np.load(work / "default" / f)["rows"], np.load(work / "B0" / f)["rows"])
      for f in ref] if files(work / "B0") == ref else []
report["B0 equals the package members"] = f"{sum(eq)} of {len(ref)} files"
checks["B0 equals the package members"] = len(eq) == len(ref) == 80 and all(eq)
reg = load_benchmark(contract)["registry"]
for tag in ARMS:
    fs = files(work / tag)
    probs = [np.load(work / tag / f) for f in fs]
    recs = [json.loads(p.read_text()) for p in (work / tag).glob("*/*/complete/*.json")]
    report[tag] = dict(
        files=len(fs), finite=bool(all(np.isfinite(z["probability"]).all() for z in probs)),
        sums_to_one=bool(all(np.allclose(z["probability"].sum(1), 1, atol=1e-5) for z in probs)),
        same_rows_as_b0=bool(fs == ref and all(np.array_equal(z["rows"], np.load(work / "B0" / f)["rows"])
                                               for z, f in zip(probs, fs))),
        differs_from_b0=int(sum(not np.array_equal(z["probability"], np.load(work / "B0" / f)["probability"])
                                for z, f in zip(probs, fs))) if fs == ref else 0,
        markers=sorted({json.loads(p.read_text()).get("arm", "") for p in (work / tag).glob("*/mlp_members_complete.json")}),
        records=len(recs))
    ok = (fs == ref and len(fs) == 80 and report[tag]["finite"] and report[tag]["sums_to_one"]
          and report[tag]["same_rows_as_b0"] and report[tag]["differs_from_b0"] == 80 and report[tag]["markers"] == [tag]
          and len(recs) == 16)
    if tag == "H6":
        ok = ok and all(r["parents"] == sorted(set(reg.parent_by_class))
                        and [r["parents"][i] for i in r["class_parents"]] == list(reg.parent_by_class) for r in recs)
    checks[tag] = bool(ok)


def view(arm):
    """The run with its MLP families replaced by the arm's (as pipeline_exp4.py's view)."""
    dst = work / "view" / arm
    dst.mkdir(parents=True)
    for entry in run.iterdir():
        if not entry.name.startswith("fold_"):
            (dst / entry.name).symlink_to(entry.resolve())
    for fold in sorted(p for p in run.glob("fold_*") if p.is_dir()):
        (dst / fold.name).mkdir()
        for entry in fold.iterdir():
            if entry.name not in MLP + ["gtx"]:
                (dst / fold.name / entry.name).symlink_to(entry.resolve())
        for fam in MLP:
            (dst / fold.name / fam).symlink_to((work / arm / fold.name / fam).resolve())
    return dst


libs = {}
for arm in ("B0",) + ARMS:
    out = work / "lib" / arm
    select_library(contract, {"V00": str(view(arm))}, out, families=["former", "raw"] + MLP,
                   calibration="every_donor_bound")
    t = pd.read_csv(out / "library_predictions.csv.gz", dtype=str, keep_default_na=False)
    libs[arm] = t
    report[f"library {arm}"] = dict(cells=len(t), called=int((t.prediction != "").sum()))
checks["libraries readable"] = all(len(t) > 0 and (t.prediction != "").all() for t in libs.values())
report["checks"] = checks
report["passed"] = bool(all(checks.values()))
(work / "gpu_smoke.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
sys.exit(0 if report["passed"] else 1)
