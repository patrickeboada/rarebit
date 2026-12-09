#!/usr/bin/env python3
"""P3b, gate Q-a GPU part, on the package's toy dataset (no real data, no score):
- arm B0 with rebalance_dirs R3 and R4 (B0*) equals plain B0 and the package members, file for file, on the GPU;
- R3 and R4 have the same files as B0*, with the same rows, finite probabilities that sum to 1, and differ from B0*;
- their records carry REBALANCE_EPOCHS finite losses per seed; R4's records name its fallback classes; every fit has
  a trust file (training rows, trust in [0, 1], R4's kept cells, the arm's draw weights, finite and non-negative);
  every fold of R3 and R4 has its completion marker with its arm;
- `nbcvae library` (every_donor_bound) reads the views of B0, B0*, R3 and R4 and writes readable predictions; the B0*
  library equals the B0 library.

usage: gpu_smoke_p3b.py WORKDIR [DEVICE]   (PYTHONPATH = the staged package's src; writes WORKDIR/gpu_smoke.json;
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
ARMS = ("R3", "R4")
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
train_variant(contract, run, work / "B0s", "B0", rebalance_dirs={"R3": work / "R3", "R4": work / "R4"}, **quiet)
report["B0* with R3 and R4 seconds"] = round(time.time() - t0, 1)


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
n_records = len(list((work / "B0s").glob("*/*/complete/*.json")))
for tag in ARMS:
    fs = files(work / tag)
    probs = [np.load(work / tag / f) for f in fs]
    trust = sorted((work / tag).glob("*/*/trust/*.npz"))
    tz = [np.load(t) for t in trust]
    report[tag] = dict(
        files=len(fs), finite=bool(all(np.isfinite(z["probability"]).all() for z in probs)),
        sums_to_one=bool(all(np.allclose(z["probability"].sum(1), 1, atol=1e-5) for z in probs)),
        same_rows_as_b0s=bool(fs == ref and all(np.array_equal(z["rows"], np.load(work / "B0s" / f)["rows"])
                                                for z, f in zip(probs, fs))),
        differs_from_b0s=int(sum(not np.array_equal(z["probability"], np.load(work / "B0s" / f)["probability"])
                                 for z, f in zip(probs, fs))) if fs == ref else 0,
        markers=sorted({json.loads(p.read_text()).get("arm", "") for p in (work / tag).glob("*/mlp_members_complete.json")}),
        records=len(list((work / tag).glob("*/*/complete/*.json"))), trust_files=len(trust),
        trust_ok=bool(trust and all(np.isfinite(z["trust"]).all() and z["trust"].min() >= 0 and z["trust"].max() <= 1
                                    and len(z["train"]) == len(z["trust"]) == len(z["kept"]) == len(z["weight"])
                                    and np.isfinite(z["weight"]).all() and z["weight"].min() >= 0
                                    and z["weight"].sum() > 0 for z in tz)))
    checks[tag] = (fs == ref and len(fs) == 80 and report[tag]["finite"] and report[tag]["sums_to_one"]
                   and report[tag]["same_rows_as_b0s"] and report[tag]["differs_from_b0s"] == 80
                   and report[tag]["markers"] == [tag] and report[tag]["records"] == n_records > 0
                   and report[tag]["trust_files"] == n_records and report[tag]["trust_ok"])
recs = {tag: [json.loads(p.read_text()) for p in (work / tag).glob("*/*/complete/*.json")] for tag in ARMS}
checks["R3 and R4 losses"] = all(len(r["epoch_losses"]) == 5 and all(len(x) == REBALANCE_EPOCHS and np.isfinite(x).all()
                                                                     for x in r["epoch_losses"])
                                 for tag in ARMS for r in recs[tag])
checks["R4 fallback recorded"] = all("fallback_classes" in r for r in recs["R4"])
same_trust = [np.array_equal(np.load(a)["trust"], np.load(work / "R4" / a.relative_to(work / "R3"))["trust"])
              for a in sorted((work / "R3").glob("*/*/trust/*.npz"))]
checks["R3 and R4 share the trust scores"] = bool(same_trust) and all(same_trust)


def view(arm):
    """The run with its MLP families replaced by the arm's (as pipeline_p3b.py's view)."""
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
for arm in ("B0", "B0s") + ARMS:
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
