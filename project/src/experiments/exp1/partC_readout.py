#!/usr/bin/env python3
"""Experiment 1, Part C readout. Descriptive only; there is no rule.

--stage markers
  Reads only the prepared dataset (atlas cells) and the run's gene panels; no prediction is read. Writes
  OUT/partC_markers.json:
  - the size of the union of all gene panels used by any member in any fit of any fold
    (RUN/feature_cache/*/panel.npz);
  - per state, the off-panel markers: (a) its naming genes that are off-panel, and (b) the 10 off-panel genes with
    the largest atlas detection-rate difference (cells labeled the state vs cells labeled the other states), among
    genes detected in at least 10% of the state's atlas cells, ties broken by gene name.

--stage readout
  Reads LIBRARY/library_predictions.csv.gz with explicit columns (the package's score tables are never read).
  For the Jasmine cells and, as a reference, the atlas's own held-out class-labeled cells, writes:
  - per called state (`prediction`): cells and share, novelty-flag rate (`novelty_flag_5pct`) and released share
    (`resolution == broad_identity`), plus the overall rates;
  - per off-panel marker: detection rate (at least 1 count) in cells called the state vs cells called any other
    state, and a per-state summary (mean difference, markers higher in called cells);
  - Jasmine call counts by original library and by outer fold (assigned donor).
Usage: python -I partC_readout.py --stage markers|readout --contract C --run RUN --library LIB --out OUT
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

NAMING = {"FAP (Pi16+)": ["Pi16"], "MSC (Tnfaip6+)": ["Tnfaip6"], "Rxfp1+": ["Rxfp1"],
          "Hhip+ Bmp5+": ["Hhip", "Bmp5"], "Fibroblast, Lsamp+": ["Lsamp"]}
TOP = 10
MIN_DETECTION = 0.10
COLUMNS = ["cell_barcode", "donor_id", "reference_label", "prediction", "resolution", "novelty_score",
           "novelty_flag_5pct"]


def load(contract):
    c = json.loads(Path(contract).read_text())
    p = Path(c["counts_path"])
    p = p if p.is_absolute() else Path(contract).parent / p
    a = ad.read_h5ad(p)
    a.obs.index = a.obs.index.astype(str)
    return c, a


def detection(x, rows):
    if len(rows) == 0:
        return np.full(x.shape[1], np.nan)
    return np.asarray((x[rows] > 0).sum(0)).ravel() / len(rows)


def markers_stage(a_args):
    c, a = load(a_args.contract)
    classes = list(c["classes"])
    genes = np.asarray(a.var_names, str)
    pos = {g: i for i, g in enumerate(genes)}
    panels = sorted(Path(a_args.run).glob("feature_cache/*/panel.npz"))
    if not panels:
        raise FileNotFoundError("no panel.npz in the run's feature_cache")
    union = set()
    for f in panels:
        union |= {int(i) for i in np.load(f, allow_pickle=False)["selected"]}
    if max(union) >= len(genes):
        raise ValueError("panel position outside the gene axis")
    baseline = set()
    for f in sorted(Path(a_args.run).glob("fold_*/simple_baseline_fit.json")):
        baseline |= {int(i) for i in json.loads(f.read_text())["gene_positions"]}
    programs = c.get("marker_programs", {})
    program_genes = {g for v in programs.values() for g in (v.split() if isinstance(v, str) else v)}
    x = sparse.csr_matrix(a.X)
    obs = a.obs
    lab = obs["reference_label"].astype(str).to_numpy()
    atlas = (obs["condition"].astype(str).to_numpy() == "atlas") & np.isin(lab, classes)
    off = np.array([i not in union for i in range(len(genes))])
    out = dict(stage="markers", classes=classes, n_genes=int(len(genes)), n_panels=len(panels),
               panel_union_size=len(union), baseline_panels_inside_union=bool(baseline <= union),
               marker_program_genes=len(program_genes),
               marker_program_genes_in_union=int(sum(1 for g in program_genes if g in pos and pos[g] in union)),
               top=TOP, min_detection=MIN_DETECTION, atlas_class_cells=int(atlas.sum()), states={})
    for s in classes:
        rin = detection(x, np.flatnonzero(atlas & (lab == s)))
        rout = detection(x, np.flatnonzero(atlas & (lab != s)))
        diff = rin - rout
        cand = np.flatnonzero(off & (rin >= MIN_DETECTION))
        chosen = sorted(cand, key=lambda i: (-diff[i], genes[i]))[:TOP]
        naming = NAMING.get(s, [])
        out["states"][s] = dict(
            atlas_cells=int((atlas & (lab == s)).sum()),
            naming_off_panel=[g for g in naming if g in pos and pos[g] not in union],
            naming_on_panel=[g for g in naming if g in pos and pos[g] in union],
            naming_missing=[g for g in naming if g not in pos],
            atlas_derived=[dict(gene=str(genes[i]), atlas_rate_state=round(float(rin[i]), 4),
                                atlas_rate_other=round(float(rout[i]), 4), atlas_difference=round(float(diff[i]), 4))
                           for i in chosen])
    Path(a_args.out).mkdir(parents=True, exist_ok=False)
    (Path(a_args.out) / "partC_markers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def readout_stage(a_args):
    c, a = load(a_args.contract)
    classes = list(c["classes"])
    out = Path(a_args.out)
    mk = json.loads((out / "partC_markers.json").read_text())
    genes = np.asarray(a.var_names, str)
    pos = {g: i for i, g in enumerate(genes)}
    x = sparse.csc_matrix(a.X)
    obs = a.obs
    lib = pd.read_csv(Path(a_args.library) / "library_predictions.csv.gz", usecols=lambda k: k in COLUMNS,
                      dtype={"cell_barcode": str})
    if not lib.cell_barcode.is_unique:
        raise AssertionError("a cell is predicted more than once")
    lib = lib.set_index("cell_barcode")
    cond = obs["condition"].astype(str)
    lab = obs["reference_label"].astype(str)
    groups = {"jasmine": obs.index[cond.eq("jasmine").to_numpy()],
              "atlas_heldout_reference": obs.index[(cond.eq("atlas") & lab.isin(classes)).to_numpy()]}
    checks = {f"{g}_cells": int(len(ids)) for g, ids in groups.items()}
    checks.update({f"{g}_predicted": int(lib.index.isin(ids).sum()) for g, ids in groups.items()})
    checks["library_rows"] = int(len(lib))
    checks["novelty_columns"] = [k for k in ["novelty_score", "novelty_flag_5pct"] if k in lib.columns]
    for g in groups:
        if checks[f"{g}_predicted"] != checks[f"{g}_cells"]:
            raise AssertionError(f"{g}: not every cell is predicted once")
    state_rows, marker_rows, overall = [], [], {}
    for g, ids in groups.items():
        f = lib.loc[ids]
        call = f["prediction"].astype(str).to_numpy()
        flag = f["novelty_flag_5pct"].astype(bool).to_numpy() if "novelty_flag_5pct" in f else None
        rel = f["resolution"].astype(str).eq("broad_identity").to_numpy() if "resolution" in f else None
        rows = obs.index.get_indexer(ids)
        overall[g] = dict(cells=int(len(ids)),
                          novelty_flag_rate=None if flag is None else float(flag.mean()),
                          released_share=None if rel is None else float(rel.mean()))
        for s in classes:
            m = call == s
            state_rows.append(dict(group=g, state=s, cells=int(m.sum()), share=float(m.mean()),
                                   novelty_flag_rate=float(flag[m].mean()) if flag is not None and m.any() else None,
                                   released_share=float(rel[m].mean()) if rel is not None and m.any() else None))
            info = mk["states"][s]
            todo = [(n, "naming") for n in info["naming_off_panel"]] + [(d["gene"], "atlas_derived")
                                                                        for d in info["atlas_derived"]]
            for gene, kind in todo:
                det = np.asarray(x[rows, pos[gene]].todense()).ravel() > 0
                marker_rows.append(dict(group=g, state=s, gene=gene, kind=kind, cells_called=int(m.sum()),
                                        rate_called=float(det[m].mean()) if m.any() else None,
                                        rate_other=float(det[~m].mean()) if (~m).any() else None))
    states = pd.DataFrame(state_rows)
    markers = pd.DataFrame(marker_rows)
    for k in ["rate_called", "rate_other"]:
        markers[k] = pd.to_numeric(markers[k], errors="coerce")
    markers["difference"] = markers.rate_called - markers.rate_other
    summary = (markers.groupby(["group", "state"], sort=False)
               .agg(markers=("gene", "size"), mean_difference=("difference", "mean"),
                    markers_higher_in_called=("difference", lambda v: int((v > 0).sum())))
               .reset_index())
    jas = lib.loc[groups["jasmine"]]
    by_library = pd.crosstab(obs.loc[groups["jasmine"], "jasmine_library"].astype(str).to_numpy(),
                             jas["prediction"].astype(str).to_numpy())
    by_fold = pd.crosstab(jas["donor_id"].astype(str).to_numpy(), jas["prediction"].astype(str).to_numpy())
    states.to_csv(out / "partC_states.csv", index=False)
    markers.to_csv(out / "partC_marker_detection.csv", index=False)
    summary.to_csv(out / "partC_marker_summary.csv", index=False)
    by_library.to_csv(out / "partC_jasmine_calls_by_library.csv")
    by_fold.to_csv(out / "partC_jasmine_calls_by_fold.csv")
    (out / "partC_summary.json").write_text(json.dumps(dict(checks=checks, overall=overall), indent=1) + "\n")
    print(json.dumps(dict(checks=checks, overall=overall), indent=1))
    print(states.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["markers", "readout"], required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    markers_stage(a) if a.stage == "markers" else readout_stage(a)


if __name__ == "__main__":
    main()
