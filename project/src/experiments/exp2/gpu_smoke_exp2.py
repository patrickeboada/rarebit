#!/usr/bin/env python3
"""Experiment 2, gate E-a GPU part: B0, A2 and G1 on the package's toy dataset on one GPU
(no real data, no score). B0 must equal the package members file for file on the GPU; every arm's probabilities must
be finite and sum to 1; G1's records must carry 50 generative features.

usage: gpu_smoke_exp2.py WORKDIR   (PYTHONPATH = the staged package's src; writes WORKDIR/gpu_smoke.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from nbcvae import harness
from nbcvae.member_variants import train_variant
from nbcvae.mlp_members import train_members
from nbcvae.prepare import prepare_dataset
from nbcvae.toy import make_toy_anndata

work = Path(sys.argv[1])
adata = make_toy_anndata(n_donors=8, cells_per_class=20, n_classes=4, n_genes=150, seed=1)
contract = prepare_dataset(adata, work / "toy", label_key="cell_type", donor_key="donor",
                           parent_by_class=adata.uns["toy_parents"], marker_programs=adata.uns["toy_markers"])
run = work / "run"
harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--device", "cuda:0", "--epochs", "2",
              "--gene-budget", "100", "--batch-size", "128", "--no-stress", "--reduced-comparators", "--smoke"])
quiet = dict(device="cuda:0", seeds=(1, 2, 3, 4, 5), log=lambda *a: None)
train_members(contract, run, work / "default", **quiet)
report = {}
for arm in ("B0", "A2", "G1"):
    t0 = time.time()
    train_variant(contract, run, work / arm, arm, **quiet)
    files = sorted((work / arm).rglob("predictions.npz"))
    probs = [np.load(f)["probability"] for f in files]
    report[arm] = dict(files=len(files), finite=bool(all(np.isfinite(p).all() for p in probs)),
                       sums_to_one=bool(all(np.allclose(p.sum(1), 1, atol=1e-5) for p in probs)),
                       seconds=round(time.time() - t0, 1))
rec = json.loads((work / "G1" / "fold_00" / "e7" / "complete" / "final.json").read_text())
report["G1 n_generative"] = rec["n_generative"]
same = [np.array_equal(np.load(f)["probability"], np.load(work / "B0" / f.relative_to(work / "default"))["probability"])
        for f in sorted((work / "default").rglob("predictions.npz"))]
report["B0 equals the package members on the GPU"] = f"{sum(same)} of {len(same)} files"
report["passed"] = bool(all(same) and len(same) == 80 and rec["n_generative"] == 50
                        and all(report[a]["finite"] and report[a]["sums_to_one"] and report[a]["files"] == 80
                                for a in ("B0", "A2", "G1")))
(work / "gpu_smoke.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
sys.exit(0 if report["passed"] else 1)
