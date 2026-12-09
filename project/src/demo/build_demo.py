"""Build the demo files in project/data and project/models from Experiment 1A (CITE-seq blood cells; Part B of the
scripts' exp1), one held-out donor, two runs: clean training labels and 20% wrong training labels.

Run on <LAB_SERVER> with nbcvae v1.1.0 (Rarebit's earlier name), which made the runs:

    PYTHONPATH=<exp1>/code/v110/nbcvae/src python build_demo.py OUT_DIR

Reads the stored runs and writes only under OUT_DIR. For each run:

1. Recompute the Rarebit library step for the chosen fold exactly as v1.1.0 `nbcvae library` does (`fold_library`,
   blend, `fit_calibration`, `calibrated_prediction_frame`) and check it against the stored
   `library_predictions.csv.gz` for that donor.
2. Refit the members the library chose for that fold (their final fits, five seeds) with the package's own
   `mlp_members.fit`, the same seeds, cells and genes; check the refit probabilities against the stored
   `predictions.npz` of the run, and save the weights (nbcvae 1.1.0 stored predictions, not weights).
3. Write the held-out donor's counts on the members' gene panels, labels, the release calibration, the stored
   Rarebit, scANVI and CellTypist calls and the novelty score, for `project.ipynb`.

Nothing here is a new result: step 2 recovers weights of fits whose outputs were already scored, and the check says
whether the recovered weights reproduce them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from nbcvae.library import CALIBRATIONS, DEFAULT_POOL, METHOD, fold_library, norm
from nbcvae.mlp_members import RECIPES, SEEDS, fit, predict
from nbcvae.stacked_cvae.calibration import calibrated_prediction_frame, fit_calibration
from nbcvae.stacked_cvae.datasets import load_benchmark
from nbcvae.stacked_cvae.splits import indices

EXP1 = Path("<DATA_ROOT>/rarebit_exp1_20261124")
SETS = {"clean": "citeseq_clean", "noisy": "citeseq_noise20"}
FOLD = "fold_05"  # held-out donor P1: the most HSPC (222), pDC 57, plasmablast 50


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return {"__ndarray__": x.tolist(), "dtype": str(x.dtype), "shape": list(x.shape)}
    if isinstance(x, np.generic):
        return x.item()
    return x


def one_set(tag, name, out, report):
    run = EXP1 / "runs" / name / "rarebit"
    data = load_benchmark(EXP1 / "data" / "partB" / name / "dataset_contract.json", training_condition=None)
    classes = list(data["registry"].classes)
    n = len(data["y"])
    role = next(r for r in json.loads((run / "donor_roles.json").read_text())["outer_folds"] if r["outer"] == FOLD)
    rep = dict(set=name, fold=FOLD, test_donors=role["test"])

    # 1. library step, as v1.1.0 nbcvae.library.select_library does it for one fold (every_donor_bound)
    temp = indices(data, role["temperature"]); temp = temp[data["readout_eligible"][temp]]
    thr = indices(data, role["threshold"]); thr = thr[data["readout_eligible"][thr]]
    test = indices(data, role["test"])
    need = np.concatenate([temp, thr, test])
    dev, counts, oof, fin = fold_library(data, {"V00": run}, role, former_runs=["V00"], families=list(DEFAULT_POOL),
                                         max_steps=20, need=need)
    stored_sel = pd.read_csv(EXP1 / "runs" / name / "library" / "selected_members_per_fold.csv").set_index("outer")
    rep["selected_members"] = counts
    assert counts == json.loads(stored_sel.loc[FOLD, "members"]), "member selection differs from the stored run"
    p = np.full((n, len(classes)), 1.0 / len(classes))
    p[need] = norm(sum(fin[k][need] * c for k, c in counts.items()) / sum(counts.values()))
    pc = p.copy()
    pc[dev] = norm(sum(oof[k] * c for k, c in counts.items()) / sum(counts.values()))
    extra = dev[data["readout_eligible"][dev]]
    cal_temp, cal_thr = np.concatenate([temp, extra]), np.concatenate([thr, extra])
    cal = fit_calibration(pc, data, cal_temp, cal_thr, classes, release_rule=CALIBRATIONS["every_donor_bound"])
    frame = calibrated_prediction_frame(data, test, METHOD, "clean", p[test], cal, classes)
    stored = pd.read_csv(EXP1 / "runs" / name / "library" / "library_predictions.csv.gz", dtype={"cell_barcode": str})
    stored = stored[stored.cell_barcode.isin(frame.cell_barcode.astype(str))].set_index("cell_barcode")
    f = frame.set_index(frame.cell_barcode.astype(str))
    stored = stored.loc[f.index]
    pcols = [f"p_{c}" for c in classes]
    rep["library_check"] = dict(
        cells=int(len(f)),
        temperature=float(cal["temperature"]["temperature"]),
        temperature_stored=float(stored_sel.loc[FOLD, "temperature"]),
        same_prediction=int((f.prediction.astype(str) == stored.prediction.astype(str)).sum()),
        same_released_label=int((f.released_label.astype(str) == stored.released_label.astype(str)).sum()),
        same_resolution=int((f.resolution.astype(str) == stored.resolution.astype(str)).sum()),
        max_abs_probability_difference=float(np.abs(f[pcols].to_numpy() - stored[pcols].to_numpy()).max()),
    )
    print(tag, json.dumps(rep["library_check"]), flush=True)

    # 2. refit the chosen members' final fits and save their weights
    k = len(classes)
    donors = data["donors"].astype(str)
    codes = pd.Categorical(donors).codes.astype(np.int64)
    elig = data["fit_eligible"]
    ck = torch.load(run / FOLD / "encoder" / "seed_2718" / "final" / "checkpoint.pt", map_location="cpu",
                    weights_only=False)
    panel = np.asarray(ck["gene_positions"])
    train = indices(data, role["final_optimize"]); train = train[elig[train]]
    ckpt = indices(data, role["final_checkpoint"]); ckpt = ckpt[elig[ckpt]]
    rows = np.arange(n)
    gpu = torch.device("cuda:0")
    X = torch.as_tensor(data["counts"][:, panel].toarray(), device=gpu, dtype=torch.float32)
    Xt = torch.as_tensor(data["counts"][test][:, panel].toarray(), dtype=torch.float32)
    rep["refit"] = []
    for key in counts:
        fam = key.split(":", 1)[1]
        if fam not in RECIPES:
            raise SystemExit(f"{fam}: not an MLP family; this demo handles MLP members only")
        for seed in SEEDS:
            t0 = time.time()
            model, epoch = fit(RECIPES[fam], X, data["y"], codes, donors, train, ckpt, k, seed)
            prob = predict(model, X, rows).astype(np.float32)
            z = np.load(run / FOLD / fam / f"seed_{seed}" / "final" / "predictions.npz")
            sp = np.full((n, k), np.nan, np.float32)
            sp[z["rows"]] = z["probability"]
            state = {nm: v.detach().cpu().clone() for nm, v in model.state_dict().items()}
            torch.save(dict(state_dict=state, run=tag, family=fam, seed=seed, best_epoch=int(epoch),
                            recipe=RECIPES[fam], n_genes=int(len(panel)), classes=classes),
                       out / "models" / f"rarebit_{tag}_{fam}_seed{seed}.pt")
            pcpu = predict(model.cpu(), Xt, np.arange(len(test))).astype(np.float32)
            rec = dict(family=fam, seed=seed, best_epoch=int(epoch), seconds=round(time.time() - t0, 1),
                       bit_identical_all_cells=bool(np.array_equal(prob, sp)),
                       max_abs_difference_all_cells=float(np.nanmax(np.abs(prob - sp))),
                       max_abs_difference_cpu_vs_stored_test=float(np.abs(pcpu - sp[test]).max()),
                       same_top_class_cpu_vs_stored_test=int((pcpu.argmax(1) == sp[test].argmax(1)).sum()))
            rep["refit"].append(rec)
            print(tag, json.dumps(rec), flush=True)
            del model
    del X
    torch.cuda.empty_cache()

    # 3. this run's part of the demo data
    cols = {}
    for col in ("prediction", "released_label", "resolution", "novelty_score", "novelty_flag_5pct"):
        cols[f"{tag}_rarebit_{col}"] = stored[col].reindex(data["cells"][test].astype(str)).to_numpy()
    for arm, short in (("celltypist", "celltypist"), ("scanvi_cvae_genes", "scanvi")):
        cp = pd.read_csv(EXP1 / "runs" / name / "comparators" / arm / FOLD / "predictions.csv.gz",
                         dtype={"cell_barcode": str}).drop_duplicates("cell_barcode").set_index("cell_barcode")
        cols[f"{tag}_{short}_prediction"] = cp["prediction"].reindex(data["cells"][test].astype(str)).to_numpy()
    calib = dict(run=tag, set=name, fold=FOLD, test_donors=role["test"], selected_members=counts,
                 temperature=float(cal["temperature"]["temperature"]), classes=classes,
                 genes=[str(g) for g in np.asarray(data["genes"])[panel]],
                 parent_by_class=data["contract"]["parent_by_class"], calibration=to_jsonable(cal))
    (out / "data" / f"release_{tag}.json").write_text(json.dumps(calib, indent=0))
    return data, test, cols, rep


def main(out):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)
    report = dict(started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), runs={})
    cols, base = {}, None
    for tag, name in SETS.items():
        data, test, c, rep = one_set(tag, name, out, report)
        report["runs"][tag] = rep
        cols.update(c)
        key = (tuple(data["cells"][test]), tuple(data["truth"][test]))
        if base is None:
            base = (data, test, key)
        elif key != base[2]:
            raise SystemExit("the two runs' held-out cells or truth differ")
    data, test, _ = base
    genes = sorted(set().union(*[json.loads((out / "data" / f"release_{t}.json").read_text())["genes"] for t in SETS]))
    where = {g: i for i, g in enumerate(np.asarray(data["genes"]).astype(str))}
    C = sparse.csr_matrix(data["counts"][test][:, [where[g] for g in genes]])
    assert np.allclose(C.data, np.round(C.data)), "counts are not integers"
    sparse.save_npz(out / "data" / "p1_counts.npz", C.astype(np.int32), compressed=True)
    pd.Series(genes, name="gene").to_csv(out / "data" / "genes.csv", index=False)
    cells = pd.DataFrame(dict(cell_barcode=data["cells"][test].astype(str), donor_id=data["donors"][test].astype(str),
                              condition=data["condition"][test].astype(str),
                              sampling_weight=data["sampling_weight"][test], true_label=data["truth"][test].astype(str),
                              **cols))
    cells.to_csv(out / "data" / "p1_cells.csv.gz", index=False)
    report.update(cells=int(len(cells)), genes_union=len(genes), counts_max=int(C.max()),
                  true_label_counts=cells.true_label.value_counts().to_dict(),
                  finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
