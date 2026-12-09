"""Checks C0 to C6 of the saved models and `nbcvae predict`, run on <LAB_SERVER> with the new code.

Written and hashed before any run on the Experiment 1 runs. Stages (each writes JSON under OUT/results):

  c0        toy data, CPU: members with weights on vs off; library outputs of the base code vs the new code
  view      a staging view of each Experiment 1 run (symlinks; real folders only where weights will be written)
  recover   C1, GPU: `nbcvae members --recover-weights` on the view (one run per call)
  export    C2, CPU: `nbcvae export` of the stored library from the view (one run per call)
  c2b       CPU: predict's own blend and frame on the stored member probabilities, every fold
  inputs    the test cells of every fold, from the contract, as .h5ad
  c3        C3 + C6, GPU: predict from counts on every fold; members, frame and novelty against the stored files
  c4        C4, CPU: the same as c3 on CPU (novelty reported without a rule)
  c5        C5, GPU: input variants and errors on one fold of each run, plus the CLI on that fold
  guard     no file under the Experiment 1 runs or libraries is newer than the stamp written before the first stage
  summary   pass or fail per check, with the wording fixed in advance

Usage: python check_predict.py STAGE [--set NAME] --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP1 = Path("<DATA_ROOT>/rarebit_exp1_20261124")
SETS = {
    "citeseq_clean": dict(contract=EXP1 / "data/partB/citeseq_clean/dataset_contract.json",
                          run=EXP1 / "runs/citeseq_clean/rarebit", library=EXP1 / "runs/citeseq_clean/library"),
    "citeseq_noise20": dict(contract=EXP1 / "data/partB/citeseq_noise20/dataset_contract.json",
                            run=EXP1 / "runs/citeseq_noise20/rarebit", library=EXP1 / "runs/citeseq_noise20/library"),
    "partC_jasmine": dict(contract=EXP1 / "data/partC/partC_atlas_v7_stroma_plus_jasmine/dataset_contract.json",
                          run=EXP1 / "runs/partC_jasmine/rarebit", library=EXP1 / "runs/partC_jasmine/library"),
}
MLP = ("e7", "e8", "gate", "e8gate")
PY = sys.executable
TOL_MEMBER, TOL_FRAME, MARGIN, TIE_CAP = 2e-5, 5e-5, 1e-4, 0.001
TOL_PMAX, TOL_REL, NOV_SHARE = 1e-5, 1e-4, 0.999


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def quiet(*a, **k):
    pass


# ------------------------------------------------------------------------------------------------------------ c0
def stage_c0(out, base_src, new_src):
    """Toy run (CPU): members with weights on vs off, then library with the base code and with the new code."""
    work = out / "c0"
    work.mkdir(parents=True, exist_ok=True)
    from nbcvae import harness
    from nbcvae.mlp_members import WEIGHTS_META, train_members
    from nbcvae.prepare import prepare_dataset
    from nbcvae.toy import make_toy_anndata

    a = make_toy_anndata(n_donors=8, cells_per_class=30, n_classes=4, n_genes=150, seed=3)
    contract = prepare_dataset(a, work / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = work / "run"
    if not (run / "execution_manifest.json").exists():
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--device", "cpu", "--epochs",
                      "2", "--gene-budget", "100", "--batch-size", "128", "--no-stress", "--reduced-comparators",
                      "--smoke"])
    res = {}
    for mode in ("none", "final"):
        train_members(contract, run, work / f"members_{mode}", device="cpu", weights=mode, log=quiet)
    same, n = True, 0
    for p in sorted((work / "members_none").rglob("predictions.npz")):
        q = work / "members_final" / p.relative_to(work / "members_none")
        za, zb = np.load(p), np.load(q)
        same &= bool(np.array_equal(za["probability"], zb["probability"]) and np.array_equal(za["rows"], zb["rows"]))
        n += 1
    metas = [json.loads(m.read_text()) for m in (work / "members_final").rglob(WEIGHTS_META)]
    res["members_predictions_equal"] = dict(files=n, equal=same)
    res["reload_checks"] = dict(networks=len(metas), equal=sum(m["reload_check"]["equal"] for m in metas))
    # library: base code vs new code, same run and members, in subprocesses
    libs = {}
    for tag, src in (("base", base_src), ("new", new_src)):
        libs[tag] = work / f"library_{tag}"
        code = ("from nbcvae.library import select_library;"
                f"select_library({str(contract)!r}, {{'a': {str(run)!r}}}, {str(libs[tag])!r}, "
                f"members={{'a': {str(work / 'members_final')!r}}})")
        env = dict(os.environ, PYTHONPATH=str(src), CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"library {tag} failed:\n{r.stderr[-3000:]}")
    files = sorted(p.relative_to(libs["base"]) for p in libs["base"].rglob("*") if p.is_file())
    new_files = sorted(p.relative_to(libs["new"]) for p in libs["new"].rglob("*") if p.is_file())
    extra = [str(f) for f in new_files if f not in files]
    diffs = []
    for f in files:
        a_, b_ = libs["base"] / f, libs["new"] / f
        if not b_.exists():
            diffs.append(f"{f}: missing in new")
        elif f.suffix in (".csv", ".gz"):
            try:
                ta = pd.read_csv(a_, dtype=str, keep_default_na=False)
                tb = pd.read_csv(b_, dtype=str, keep_default_na=False)
                if not ta.equals(tb):
                    diffs.append(str(f))
            except pd.errors.EmptyDataError:  # a table with no columns (e.g. combined/mixture_metrics.csv)
                import gzip

                def content(p):
                    return gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()

                if content(a_) != content(b_):
                    diffs.append(str(f))
        elif f.suffix == ".json":
            if json.loads(a_.read_text()) != json.loads(b_.read_text()):
                diffs.append(str(f))
        elif a_.read_bytes() != b_.read_bytes():
            diffs.append(str(f))
    res["library_outputs"] = dict(files=len(files), differing=diffs, only_in_new=extra)
    res["pass"] = bool(same and res["reload_checks"]["networks"] > 0
                       and res["reload_checks"]["equal"] == res["reload_checks"]["networks"]
                       and not diffs and extra == ["library_settings.json"])
    dump(out / "results" / "c0.json", res)
    print(json.dumps(res))


# ---------------------------------------------------------------------------------------------------------- view
def stage_view(out, name):
    """A view of the run: symlinks everywhere except MLP families' final folders (real, predictions linked)."""
    src = SETS[name]["run"]
    dst = out / "views" / name
    if dst.exists():
        print(f"{dst} exists")
        return
    dst.mkdir(parents=True)
    roles = json.loads((src / "donor_roles.json").read_text())["outer_folds"]
    folds = {r["outer"] for r in roles}
    for entry in sorted(src.iterdir()):
        if entry.name not in folds:
            (dst / entry.name).symlink_to(entry)
            continue
        fd = dst / entry.name
        fd.mkdir()
        for sub in sorted(entry.iterdir()):
            if sub.name not in MLP:
                (fd / sub.name).symlink_to(sub)
                continue
            famd = fd / sub.name
            famd.mkdir()
            for s in sorted(sub.iterdir()):
                if not s.name.startswith("seed_"):
                    (famd / s.name).symlink_to(s)
                    continue
                sd = famd / s.name
                sd.mkdir()
                for fit in sorted(s.iterdir()):
                    if fit.name != "final":
                        (sd / fit.name).symlink_to(fit)
                        continue
                    (sd / "final").mkdir()
                    for f in sorted(fit.iterdir()):
                        (sd / "final" / f.name).symlink_to(f)
    print(f"view {dst}")


# ------------------------------------------------------------------------------------------------------- recover
def stage_recover(out, name, device):
    from nbcvae.mlp_members import recover_weights

    t0 = time.time()
    view = out / "views" / name
    rep = recover_weights(SETS[name]["contract"], view, None, device=device, log=print)
    fits = rep["fits"]
    res = dict(set=name, refits=len(fits), equal=sum(f["equal"] for f in fits),
               differing=[f for f in fits if not f["equal"]], seconds=round(time.time() - t0, 1))
    dump(out / "results" / f"c1_{name}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "differing"}))


# -------------------------------------------------------------------------------------------------------- export
def stage_export(out, name):
    from nbcvae.bundle import export_bundle

    s = SETS[name]
    c1 = json.loads((out / "results" / f"c1_{name}.json").read_text())
    left_out = sorted({f["outer"] for f in c1["differing"]})  # C1: a fold with a differing refit is left out
    roles = [r["outer"] for r in json.loads((s["run"] / "donor_roles.json").read_text())["outer_folds"]]
    rep = export_bundle(s["contract"], {"V00": out / "views" / name}, s["library"], out / "bundles" / name,
                        families=["former", "raw", "e7", "e8", "gate", "e8gate"],
                        folds=[o for o in roles if o not in left_out], log=print)
    folds = rep["folds"]
    res = dict(set=name, folds=len(folds), left_out_by_c1=left_out, exported=rep["exported"], refused=rep["refused"],
               per_fold={o: dict(same_selection=r["same_selection"], temperature_difference=r["temperature_difference"],
                                 cells=r["library"]["cells"], cells_differing=r["library"]["cells_differing"],
                                 max_abs_probability_difference=r["library"]["max_abs_probability_difference"],
                                 calibration_round_trip_exact=r["calibration_round_trip_exact"],
                                 bundle_frame_equal=r["bundle_frame_equal"], selection=r["selection"])
                         for o, r in folds.items()})
    dump(out / "results" / f"c2_{name}.json", res)
    print(json.dumps(dict(set=name, exported=len(rep["exported"]), refused=rep["refused"])))


# ----------------------------------------------------------------------------------------------------------- c2b
def _fold_data(name):
    from nbcvae.stacked_cvae.datasets import load_benchmark

    s = SETS[name]
    rc = json.loads((s["run"] / "run_contract.json").read_text())
    return load_benchmark(s["contract"], training_condition=rc.get("training_condition"))


def _test_rows(data, role):
    from nbcvae.stacked_cvae.splits import indices

    return indices(data, role["test"])  # Experiment 1 runs have no test condition


def stage_c2b(out, name):
    from nbcvae.bundle import Bundle, as_written, compare_frames, frame_from_members

    s = SETS[name]
    bundle = Bundle(out / "bundles" / name)
    data = _fold_data(name)
    stored = pd.read_csv(s["library"] / "library_predictions.csv.gz", dtype=str, keep_default_na=False)
    roles = {r["outer"]: r for r in json.loads((s["run"] / "donor_roles.json").read_text())["outer_folds"]}
    res = dict(set=name, folds={})
    for outer in bundle.folds:
        fold = bundle.fold(outer)
        test = _test_rows(data, roles[outer])
        per_seed = {}
        for m in fold["members"]:
            per_seed[m["key"]] = []
            for sd in m["seeds"]:
                z = np.load(s["run"] / outer / m["family"] / sd / "final" / "predictions.npz")
                p = np.full((len(data["y"]), z["probability"].shape[1]), np.nan, dtype=np.float32)
                p[z["rows"]] = z["probability"]
                per_seed[m["key"]].append(p[test])
        frame = frame_from_members(bundle, fold, per_seed, data["cells"][test], data["donors"][test])
        cmp = compare_frames(as_written(frame), stored, bundle.classes)
        cmp.pop("differing_cells")
        res["folds"][outer] = cmp
    res["pass"] = all(f["cells_differing"] == 0 and f["max_abs_probability_difference"] <= 1e-12
                      for f in res["folds"].values())
    dump(out / "results" / f"c2b_{name}.json", res)
    print(json.dumps(dict(set=name, passed=res["pass"])))


# -------------------------------------------------------------------------------------------------------- inputs
def stage_inputs(out, name):
    import anndata as ad
    from scipy import sparse

    s = SETS[name]
    data = _fold_data(name)
    for role in json.loads((s["run"] / "donor_roles.json").read_text())["outer_folds"]:
        path = out / "inputs" / name / f"{role['outer']}.h5ad"
        if path.exists():
            continue
        test = _test_rows(data, role)
        a = ad.AnnData(X=sparse.csr_matrix(data["counts"][test], dtype=np.float32),
                       obs=pd.DataFrame(dict(donor=data["donors"][test].astype(str)),
                                        index=data["cells"][test].astype(str)),
                       var=pd.DataFrame(index=np.asarray(data["genes"]).astype(str)))
        path.parent.mkdir(parents=True, exist_ok=True)
        a.write_h5ad(path)
    print(f"inputs {name}")


# ------------------------------------------------------------------------------------------------------- c3 / c4
def _stored_member_mean(run, outer, member, test, n):
    from nbcvae.library import seed_mean

    ps = []
    for sd in member["seeds"]:
        z = np.load(run / outer / member["family"] / sd / "final" / "predictions.npz")
        p = np.full((n, z["probability"].shape[1]), np.nan, dtype=np.float32)
        p[z["rows"]] = z["probability"]
        ps.append(p[test])
    return seed_mean(ps)


def _novelty_check(frame, run, outer, ref_file):
    """C6 for one fold: components, score and flag against the stored novelty.csv.gz test rows."""
    stored = pd.read_csv(run / outer / "novelty.csv.gz", dtype={"cell_barcode": str}, float_precision="round_trip")
    stored = stored[stored.role == "test"].set_index("cell_barcode").loc[frame.cell_barcode.astype(str)]
    ref = np.load(ref_file)
    res, close = {}, {}
    for k in ("pmax_stack", "latent", "residual"):
        new = frame[k].to_numpy(np.float64)
        old = stored[k].to_numpy(np.float64)
        if k == "residual":
            old = old.astype(np.float32).astype(np.float64)
        tol = TOL_PMAX if k == "pmax_stack" else TOL_REL * np.maximum(1.0, np.abs(old))
        d = np.abs(new - old)
        res[f"{k}_max_abs_difference"] = float(d.max())
        res[f"{k}_max_relative_difference"] = float((d / np.maximum(1.0, np.abs(old))).max())
        res[f"{k}_within_tolerance"] = bool((d <= tol).all())
        r = np.sort(ref[k].astype(np.float64))
        pos = np.clip(np.searchsorted(r, new), 1, len(r) - 1)
        nearest = np.minimum(np.abs(new - r[pos - 1]), np.abs(new - r[pos]))
        close[k] = nearest <= tol
    score_same = frame["novelty_score"].to_numpy(np.float64) == stored["novelty_score"].to_numpy(np.float64)
    flag_same = frame["novelty_flag_5pct"].astype(bool).to_numpy() == stored["novelty_flag_5pct"].astype(bool).to_numpy()
    identical = score_same & flag_same
    tie = close["pmax_stack"] | close["latent"] | close["residual"] | (frame["stack_top_two_gap"].to_numpy() < MARGIN)
    res.update(cells=int(len(frame)), identical=int(identical.sum()), share_identical=float(identical.mean()),
               different_not_explained=int((~identical & ~tie).sum()), flags_differing=int((~flag_same).sum()))
    res["pass"] = bool(all(res[f"{k}_within_tolerance"] for k in ("pmax_stack", "latent", "residual"))
                       and res["share_identical"] >= NOV_SHARE and res["different_not_explained"] == 0)
    return res


def stage_predict(out, name, device, tag):
    from nbcvae.bundle import Bundle, check_against_stored, predict_cells, read_input

    s = SETS[name]
    bundle = Bundle(out / "bundles" / name)
    data = _fold_data(name)
    n = len(data["y"])
    stored = pd.read_csv(s["library"] / "library_predictions.csv.gz", dtype=str, keep_default_na=False)
    roles = {r["outer"]: r for r in json.loads((s["run"] / "donor_roles.json").read_text())["outer_folds"]}
    res = dict(set=name, device=device, folds={})
    t0 = time.time()
    for outer in bundle.folds:
        counts, genes, cells, obs = read_input(out / "inputs" / name / f"{outer}.h5ad")
        members = {}
        long, info = predict_cells(bundle, counts, genes, cells, obs["donor"].to_numpy(), folds=outer, device=device,
                                   keep_components=True, members_out=members, log=quiet)
        fold = bundle.fold(outer)
        test = _test_rows(data, roles[outer])
        assert list(map(str, data["cells"][test])) == list(cells)
        rec = dict(members={})
        from nbcvae.library import seed_mean
        for m in fold["members"]:
            new = seed_mean(members[outer][m["key"]])
            old = _stored_member_mean(s["run"], outer, m, test, n)
            rec["members"][m["key"]] = float(np.abs(new - old).max())
        rec["frame"] = check_against_stored(long.drop(columns="fold"), stored, bundle.classes, bundle.parent_by_class,
                                            fold["cal"], probability_tolerance=TOL_FRAME, margin=MARGIN)
        if fold.get("novelty") and info["novelty"] == "computed":
            rec["novelty"] = _novelty_check(long, s["run"], outer, fold["dir"] / fold["novelty"]["reference"])
        res["folds"][outer] = rec
        print(json.dumps(dict(set=name, fold=outer, device=device, members=rec["members"],
                              frame={k: v for k, v in rec["frame"].items() if k != "differing_cells"},
                              novelty_pass=rec.get("novelty", {}).get("pass"))), flush=True)
    folds = res["folds"].values()
    cells = sum(f["frame"]["cells"] for f in folds)
    tie_diff = sum(f["frame"]["differing_near_tie"] for f in folds)
    res["totals"] = dict(
        cells=cells, max_member_difference=max(max(f["members"].values()) for f in folds),
        max_frame_probability_difference=max(f["frame"]["max_abs_probability_difference"] for f in folds),
        differing_not_near_tie=sum(f["frame"]["differing_not_near_tie"] for f in folds),
        differing_near_tie=tie_diff, near_tie_share=tie_diff / cells, seconds=round(time.time() - t0, 1))
    t = res["totals"]
    res["pass"] = bool(t["max_member_difference"] <= TOL_MEMBER and t["max_frame_probability_difference"] <= TOL_FRAME
                       and t["differing_not_near_tie"] == 0 and t["near_tie_share"] <= TIE_CAP)
    nov = [f["novelty"] for f in folds if "novelty" in f]
    if nov:
        res["novelty_pass"] = bool(all(x["pass"] for x in nov)) if tag == "c3" else None
        res["novelty_totals"] = dict(folds=len(nov), cells=sum(x["cells"] for x in nov),
                                     identical=sum(x["identical"] for x in nov),
                                     different_not_explained=sum(x["different_not_explained"] for x in nov),
                                     flags_differing=sum(x["flags_differing"] for x in nov))
    dump(out / "results" / f"{tag}_{name}.json", res)
    print(json.dumps(dict(set=name, tag=tag, passed=res["pass"], totals=res["totals"],
                          novelty_pass=res.get("novelty_pass"))))


# ------------------------------------------------------------------------------------------------------------ c5
def stage_c5(out, name, device):
    import anndata as ad
    from scipy import sparse

    from nbcvae.bundle import Bundle, as_written, predict_cells, read_input

    bundle = Bundle(out / "bundles" / name)
    outer = bundle.folds[0]
    fold = bundle.fold(outer)
    path = out / "inputs" / name / f"{outer}.h5ad"
    counts, genes, cells, obs = read_input(path)
    donors = obs["donor"].to_numpy()

    def run(c, g, cl=cells, **kw):
        return predict_cells(bundle, c, g, cl, donors, folds=outer, device=device, log=quiet, **kw)

    base, info = run(counts, genes)
    import torch

    def genes_of(d):
        if d.name == "weights.json":
            return set(json.loads(d.read_text())["genes"])
        return set(torch.load(d, map_location="cpu", weights_only=False)["genes"])

    panel = set()  # every panel in the fold folder, novelty checkpoints included
    for d in (fold["dir"] / "members").rglob("*"):
        if d.name in ("weights.json", "checkpoint.pt"):
            panel |= genes_of(d)
    m0 = fold["members"][0]  # a gene of the first selected member's panel, for the missing-gene error
    d0 = fold["dir"] / "members" / m0["run"] / m0["family"] / m0["seeds"][0]
    selected_panel = genes_of(d0 / ("weights.json" if m0["kind"] == "mlp" else "checkpoint.pt"))
    rng = np.random.default_rng(20261129)
    res = dict(set=name, fold=outer, device=device, cells=int(len(cells)), novelty=info["novelty"], variants={},
               errors={})
    x = sparse.csr_matrix(counts, dtype=np.float32)
    order = rng.permutation(len(genes))
    extra = sparse.csr_matrix(rng.poisson(1.0, size=(len(cells), 500)).astype(np.float32))
    names = list(genes[order]) + [f"NOT_A_GENE_{i:03d}" for i in range(500)]
    wide = sparse.hstack([x[:, order], extra]).tocsr()
    got, _ = run(wide, names)
    res["variants"]["shuffled_plus_500_genes"] = bool(got.equals(base))
    work = out / "c5" / name
    work.mkdir(parents=True, exist_ok=True)
    a = ad.AnnData(X=wide.copy(), obs=obs.copy(), var=pd.DataFrame(index=names))
    a.layers["counts"] = wide.copy()
    a.raw = a.copy()
    a.write_h5ad(work / "wide.h5ad")
    noisy = a.copy()
    noisy.X = noisy.X.copy()
    noisy.X.data = noisy.X.data + 1e-6
    noisy.write_h5ad(work / "noisy.h5ad")
    for label, p_, kw in (("layer", "wide.h5ad", dict(layer="counts")), ("raw", "wide.h5ad", dict(use_raw=True)),
                          ("plus_1e-6", "noisy.h5ad", {})):
        c, g, cl, _ = read_input(work / p_, **kw)
        got, _ = run(c, g, cl)
        res["variants"][label] = bool(got.equals(base))
    # errors
    gi = pd.Index(genes)
    one_panel = sorted(selected_panel & set(gi))[0]
    keep = np.flatnonzero(gi != one_panel)
    try:
        run(x[:, keep], gi[keep])
        res["errors"]["missing_panel_gene"] = "no error"
    except ValueError as e:
        res["errors"]["missing_panel_gene"] = "names the gene" if one_panel in str(e) else f"other error: {e}"
    dup = a.copy()
    dup.var_names = names[:-1] + [names[0]]
    dup.write_h5ad(work / "dup.h5ad")
    try:
        read_input(work / "dup.h5ad")
        res["errors"]["duplicate_gene"] = "no error"
    except ValueError as e:
        res["errors"]["duplicate_gene"] = "names the gene" if str(names[0]) in str(e) else f"other error: {e}"
    half = a.copy()
    half.X = half.X.copy()
    half.X.data[0] = 0.5
    half.write_h5ad(work / "half.h5ad")
    try:
        read_input(work / "half.h5ad")
        res["errors"]["count_0.5"] = "no error"
    except ValueError as e:
        res["errors"]["count_0.5"] = "stops" if "integer counts" in str(e) else f"other error: {e}"
    # novelty: one contract gene outside every panel removed
    outside = sorted(set(bundle.genes) - panel)
    if outside:
        drop = np.flatnonzero(gi != outside[0])
        got, ginfo = run(x[:, drop], gi[drop])
        calls = [c for c in base.columns if not c.startswith("novelty")]
        res["variants"]["contract_gene_removed_calls_equal"] = bool(got[calls].equals(base[calls]))
        res["variants"]["contract_gene_removed_novelty_empty"] = bool(got["novelty_score"].isna().all()
                                                                       and ginfo["novelty"].startswith("not computed"))
    # the CLI on this fold, against the API
    cli_out = work / "cli.csv.gz"
    env = dict(os.environ)
    r = subprocess.run([PY, "-m", "nbcvae", "predict", "--model", str(out / "bundles" / name), "--input", str(path),
                        "--donor-key", "donor", "--fold", outer, "--device", device, "--output", str(cli_out)],
                       env=env, capture_output=True, text=True)
    if r.returncode:
        res["cli"] = f"failed: {r.stderr[-2000:]}"
    else:
        cli = pd.read_csv(cli_out, dtype=str, keep_default_na=False)
        res["cli"] = "equal to the API" if cli.equals(as_written(base)) else "differs from the API"
    res["pass"] = bool(all(res["variants"].values()) and res["cli"] == "equal to the API"
                       and res["errors"] == {"missing_panel_gene": "names the gene", "duplicate_gene": "names the gene",
                                             "count_0.5": "stops"})
    dump(out / "results" / f"c5_{name}.json", res)
    print(json.dumps(res))


# --------------------------------------------------------------------------------------------------------- guard
def stage_guard(out):
    stamp = out / "results" / "STAMP"
    roots = [s[k] for s in SETS.values() for k in ("run", "library")]
    found = []
    for root in roots:
        r = subprocess.run(["find", str(root), "-newer", str(stamp), "-print", "-quit"], capture_output=True,
                           text=True)
        if r.stdout.strip():
            found.append(r.stdout.strip())
    res = dict(stamp=stamp.read_text().strip(), roots=[str(r) for r in roots], newer=found, **{"pass": not found})
    dump(out / "results" / "guard.json", res)
    print(json.dumps(res))


# ------------------------------------------------------------------------------------------------------- summary
def stage_summary(out):
    R = out / "results"

    def get(f):
        return json.loads((R / f).read_text()) if (R / f).exists() else None

    names = list(SETS)
    c1 = [get(f"c1_{n}.json") for n in names]
    c2 = [get(f"c2_{n}.json") for n in names]
    s = {}
    s["C0"] = get("c0.json")["pass"] if get("c0.json") else None
    if all(c1):
        total = sum(x["refits"] for x in c1)
        s["C1"] = dict(refits=total, equal=sum(x["equal"] for x in c1), expected=580,
                       **{"pass": total == 580 and sum(x["equal"] for x in c1) == 580})
    if all(c2):
        ok = all(not x["refused"] and all(f["same_selection"] and f["temperature_difference"] <= 1e-12
                                          and f["cells_differing"] == 0
                                          and f["max_abs_probability_difference"] <= 1e-12
                                          and f["calibration_round_trip_exact"] and f["bundle_frame_equal"]
                                          for f in x["per_fold"].values()) for x in c2)
        s["C2"] = dict(folds=sum(x["folds"] for x in c2), exported=sum(len(x["exported"]) for x in c2),
                       **{"pass": ok})
    for tag in ("c2b", "c3", "c4", "c5"):
        got = [get(f"{tag}_{n}.json") for n in names]
        if all(got):
            s[tag.upper()] = {n: g["pass"] for n, g in zip(names, got)} | {"pass": all(g["pass"] for g in got)}
    c3 = [get(f"c3_{n}.json") for n in names]
    if all(c3):
        s["C6"] = {n: g.get("novelty_pass") for n, g in zip(names, c3)}
        s["C6"]["pass"] = all(v for v in s["C6"].values())
    g = get("guard.json")
    s["guard"] = None if g is None else g["pass"]
    needed = ["C0", "C1", "C2", "C2B", "C3", "C4", "C5", "C6"]
    done = all(k in s and s[k] is not None for k in needed)
    passed = done and all((s[k] if isinstance(s[k], bool) else s[k]["pass"]) for k in needed)
    if passed:
        c3cells = sum(x["totals"]["cells"] for x in c3)
        c3tie = sum(x["totals"]["differing_near_tie"] for x in c3)
        s["wording"] = (f"predict reproduces the stored Rarebit outputs on {c3cells} cells, with {c3tie} near-tie "
                        f"cells differing on GPU (listed)")
    else:
        s["wording"] = "does not yet reproduce them" + ("" if done else " (checks incomplete)")
    dump(R / "summary.json", s)
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base-src", type=Path)
    ap.add_argument("--new-src", type=Path)
    a = ap.parse_args()
    if a.stage == "c0":
        stage_c0(a.out, a.base_src, a.new_src)
    elif a.stage == "view":
        stage_view(a.out, a.set)
    elif a.stage == "recover":
        stage_recover(a.out, a.set, a.device)
    elif a.stage == "export":
        stage_export(a.out, a.set)
    elif a.stage == "c2b":
        stage_c2b(a.out, a.set)
    elif a.stage == "inputs":
        stage_inputs(a.out, a.set)
    elif a.stage in ("c3", "c4"):
        stage_predict(a.out, a.set, a.device, a.stage)
    elif a.stage == "c5":
        stage_c5(a.out, a.set, a.device)
    elif a.stage == "guard":
        stage_guard(a.out)
    elif a.stage == "summary":
        stage_summary(a.out)
    else:
        raise SystemExit(f"unknown stage {a.stage}")


if __name__ == "__main__":
    main()
