#!/usr/bin/env python3
"""P3, gate P-a GPU part, on the package's toy dataset (no real data, no score):
- arm B0 with rebalance_dirs (B0*) equals plain B0 and the package members, file for file, on the GPU;
- R1 and R2 have the same files as B0*, with the same rows, finite probabilities that sum to 1, and differ from B0*;
- R1's records carry REBALANCE_EPOCHS finite losses per seed, R2's per-class head weight norms, and every
  fold of R1 and R2 has its completion marker with its arm;
- `nbcvae library` (every_donor_bound) reads the views of B0, B0*, R1 and R2 and writes readable predictions; the
  B0* library equals the B0 library.

usage: gpu_smoke_p3.py WORKDIR [DEVICE]   (PYTHONPATH = the staged package's src; writes WORKDIR/gpu_smoke.json;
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
from nbcvae.member_variants import REBALANCE_EPOCHS, train_variant
from nbcvae.mlp_members import train_members
from nbcvae.prepare import prepare_dataset
from nbcvae.toy import make_toy_anndata

MLP = ["e7", "e8", "gate", "e8gate"]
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
t0 = time.time()
train_variant(contract, run, work / "B0", "B0", **quiet)
report = {"device": device, "B0 seconds": round(time.time() - t0, 1)}
t0 = time.time()
train_variant(contract, run, work / "B0s", "B0", rebalance_dirs={"R1": work / "R1", "R2": work / "R2"}, **quiet)
report["B0* with R1 and R2 seconds"] = round(time.time() - t0, 1)


def files(d):
    return sorted(p.relative_to(d) for p in d.rglob("predictions.npz"))


def same(a, b):
    za, zb = np.load(a), np.load(b)
    return np.array_equal(za["rows"], zb["rows"]) and np.array_equal(za["probability"], zb["probability"])


ref = files(work / "default")
checks = {}
for name in ("B0", "B0s"):
    eq = [same(work / "default" / f, work / name / f) for f in ref] if files(work / name) == ref else []
    report[f"{name} equals the package members"] = f"{sum(eq)} of {len(ref)} files"
    checks[f"{name} equals the package members"] = len(eq) == len(ref) == 80 and all(eq)
for tag in ("R1", "R2"):
    fs = files(work / tag)
    probs = [np.load(work / tag / f) for f in fs]
    report[tag] = dict(
        files=len(fs), finite=bool(all(np.isfinite(z["probability"]).all() for z in probs)),
        sums_to_one=bool(all(np.allclose(z["probability"].sum(1), 1, atol=1e-5) for z in probs)),
        same_rows_as_b0s=bool(fs == ref and all(np.array_equal(z["rows"], np.load(work / "B0s" / f)["rows"])
                                                for z, f in zip(probs, fs))),
        differs_from_b0s=int(sum(not np.array_equal(z["probability"], np.load(work / "B0s" / f)["probability"])
                                 for z, f in zip(probs, fs))) if fs == ref else 0,
        markers=sorted({json.loads(p.read_text()).get("arm", "") for p in (work / tag).glob("*/mlp_members_complete.json")}),
        records=len(list((work / tag).glob("*/*/complete/*.json"))))
    checks[tag] = (fs == ref and len(fs) == 80 and report[tag]["finite"] and report[tag]["sums_to_one"]
                   and report[tag]["same_rows_as_b0s"] and report[tag]["differs_from_b0s"] == 80
                   and report[tag]["markers"] == [tag]
                   and report[tag]["records"] == len(list((work / "B0s").glob("*/*/complete/*.json"))) > 0)
r1 = [json.loads(p.read_text()) for p in (work / "R1").glob("*/*/complete/*.json")]
r2 = [json.loads(p.read_text()) for p in (work / "R2").glob("*/*/complete/*.json")]
checks["R1 losses"] = all(len(r["epoch_losses"]) == 5 and all(len(x) == REBALANCE_EPOCHS and np.isfinite(x).all()
                                                               for x in r["epoch_losses"]) for r in r1)
checks["R2 head norms"] = all(len(r["b0_head_norms"]) == 5 and all(len(x) == len(r["class_train_counts"])
                                                                   and min(x) > 0 for x in r["b0_head_norms"])
                              for r in r2)


def view(arm):
    """The run with its MLP families replaced by the arm's (as pipeline_p3.py's view)."""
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
for arm in ("B0", "B0s", "R1", "R2"):
    out = work / "lib" / arm
    select_library(contract, {"V00": str(view(arm))}, out, families=["former", "raw"] + MLP,
                   calibration="every_donor_bound")
    t = pd.read_csv(out / "library_predictions.csv.gz", dtype=str, keep_default_na=False)
    libs[arm] = t
    report[f"library {arm}"] = dict(cells=len(t), called=int((t.prediction != "").sum()))
checks["libraries readable"] = all(len(t) > 0 and (t.prediction != "").all() for t in libs.values())
checks["B0* library equals the B0 library"] = bool(libs["B0s"].equals(libs["B0"]))
report["checks"] = checks
report["passed"] = bool(all(checks.values()))
(work / "gpu_smoke.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
sys.exit(0 if report["passed"] else 1)
