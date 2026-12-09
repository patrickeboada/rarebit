#!/usr/bin/env python3
"""Experiment 2, gate E-g.

1. Preflight (CPU): for every set (13 development runs, 12 Experiment 1 runs), every outer fold in its
   donor_roles.json, every fit (inner fits and final) and both CVAE families G1 reads (`former` and `raw`, seed 2718):
   complete.json and checkpoint.pt exist, the fit record's optimization and checkpoint donors equal the role's, and the
   checkpoint's SHA-256 equals the one its record holds.
2. On `ifnb_clean`, outer fold `fold_00`, every inner fit and the final fit, both families: the latent that G1's
   feature code (`nbcvae.member_variants.cvae_outputs`) computes on cuda:0 for the fit's stored rows equals the
   `latent` stored in that fit's predictions.npz (largest absolute difference at most 1e-4); G1's features for each
   fit (`generative_features`) have 50 columns and are finite.

usage: featcheck_exp2.py CODE_MANIFEST_SHA256   (writes results/gate_E-g.json; exit 1 if the gate fails)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
AD = Path("<LAB_STAGING>/20261115_nbcvae_algo_dev")
sys.path.insert(0, str(EXP2 / "code" / "nbcvae" / "src"))
sys.path.insert(0, str(AD / "scripts"))
import sets as devsets  # noqa: E402
from nbcvae.member_variants import cvae_outputs, generative_features  # noqa: E402
from nbcvae.stacked_cvae.datasets import load_benchmark  # noqa: E402
from nbcvae.stacked_cvae.splits import indices  # noqa: E402

TOL = 1e-4
G2_DEV = [f"g2_{g}_noise{n}_s{s}" for n in ("00", "20") for g in ("nb", "lnzi") for s in ("11", "12")]
DEV = ["ifnb_clean", "ifnb_uni20", "ifnb_nbr20", "lake_epi_devA", "lake_epi_devB"] + G2_DEV
EXP1 = [f"g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42) for p in ("2.5", "1.0", "0.5", "0.25", "0.1")] \
    + ["citeseq_clean", "citeseq_noise20"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def run_of(s):
    return EXP2 / "runs" / s if s in EXP1 else Path(devsets.spec(s)["run"])


def preflight():
    checked, problems = 0, []
    for s in DEV + EXP1:
        run = run_of(s)
        for role in json.loads((run / "donor_roles.json").read_text())["outer_folds"]:
            fits = [(i["fold"], i["optimize"], i["checkpoint"]) for i in role["inner"]]
            fits.append(("final", role["final_optimize"], role["final_checkpoint"]))
            for name, opt, ckp in fits:
                for family in ("former", "raw"):
                    folder = run / role["outer"] / family / "seed_2718" / name
                    checked += 1
                    if not ((folder / "complete.json").exists() and (folder / "checkpoint.pt").exists()):
                        problems.append(dict(fit=str(folder), problem="missing complete.json or checkpoint.pt"))
                        continue
                    receipt = json.loads((folder / "complete.json").read_text())
                    rec = receipt["fit_record"]
                    if (sorted(rec["optimization_donors"]) != sorted(map(str, opt))
                            or sorted(rec["checkpoint_donors"]) != sorted(map(str, ckp))):
                        problems.append(dict(fit=str(folder), problem="donors differ from donor_roles.json"))
                    if sha256(folder / "checkpoint.pt") != receipt.get("checkpoint_sha256"):
                        problems.append(dict(fit=str(folder), problem="checkpoint SHA-256 differs from its record"))
    return checked, problems


def latent_check():
    sp = devsets.spec("ifnb_clean")
    run = Path(sp["run"])
    data = load_benchmark(sp["contract"])
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    elig = data["fit_eligible"]
    fits = [(i["fold"], i["optimize"], i["checkpoint"], i["assess"]) for i in role["inner"]]
    fits.append(("final", role["final_optimize"], role["final_checkpoint"], None))
    rows_out = []
    for name, opt, ckp, assess in fits:
        for family in ("former", "raw"):
            folder = run / role["outer"] / family / "seed_2718" / name
            stored = np.load(folder / "predictions.npz")
            lat, res = cvae_outputs(folder, data, stored["rows"], "cuda:0")
            rows_out.append(dict(fit=name, family=family, cells=int(len(stored["rows"])),
                                 max_abs_difference=float(np.abs(lat - stored["latent"]).max()),
                                 latent_size=int(lat.shape[1]), residual_finite=bool(np.isfinite(res).all())))
        train = indices(data, opt)
        train = train[elig[train]]
        ckpt = indices(data, ckp)
        ckpt = ckpt[elig[ckpt]]
        rows = np.arange(len(data["y"])) if assess is None else indices(data, assess)
        gen, used = generative_features(run, role["outer"], name, data, opt, ckp,
                                        np.union1d(np.union1d(train, ckpt), rows), train, "cuda:0")
        rows_out.append(dict(fit=name, family="features", n_features=int(gen.shape[1]),
                             finite=bool(np.isfinite(gen.cpu().numpy()).all()), used=used))
    return role["outer"], rows_out


def main():
    checked, problems = preflight()
    outer, rows_out = latent_check()
    lat_rows = [r for r in rows_out if r["family"] != "features"]
    feat_rows = [r for r in rows_out if r["family"] == "features"]
    gate = dict(featcheck_sha256=sha256(__file__), code_manifest_sha256=sys.argv[1] if len(sys.argv) > 1 else None,
                preflight_fits_checked=checked, preflight_problems=problems[:50], n_preflight_problems=len(problems),
                set="ifnb_clean", outer=outer, tolerance=TOL, rows=rows_out,
                max_abs_difference=max(r["max_abs_difference"] for r in lat_rows),
                passed=not problems and all(r["max_abs_difference"] <= TOL and r["residual_finite"] for r in lat_rows)
                and all(r["finite"] and r["n_features"] == 50 for r in feat_rows))
    (EXP2 / "results" / "gate_E-g.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if k != "rows"}))
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
