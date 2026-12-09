#!/usr/bin/env python3
"""Experiment 1, Part C readout, general version. Descriptive only; there is no rule.

Same stages, measures and marker rule as partC_readout.py (used for Jasmine), for the --query-condition cells. Also
writes query call counts by each --by column and by outer fold and, with --within COL, the marker comparison inside
each level of COL (states with at least 20 cells called and 20 called otherwise).
Usage: python -I partC_readout_v2.py --stage markers|readout --contract C --run RUN --library LIB --out OUT
       --query-condition COND [--by COL ...] [--within COL]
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
MIN_CELLS = 20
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


def markers_stage(o):
    c, a = load(o.contract)
    classes = list(c["classes"])
    genes = np.asarray(a.var_names, str)
    pos = {g: i for i, g in enumerate(genes)}
    panels = sorted(Path(o.run).glob("feature_cache/*/panel.npz"))
    if not panels:
        raise FileNotFoundError("no panel.npz in the run's feature_cache")
    union = set()
    for f in panels:
        union |= {int(i) for i in np.load(f, allow_pickle=False)["selected"]}
    if max(union) >= len(genes):
        raise ValueError("panel position outside the gene axis")
    baseline = set()
    for f in sorted(Path(o.run).glob("fold_*/simple_baseline_fit.json")):
        baseline |= {int(i) for i in json.loads(f.read_text())["gene_positions"]}
    programs = c.get("marker_programs", {})
    program_genes = {g for v in programs.values() for g in (v.split() if isinstance(v, str) else v)}
    x = sparse.csr_matrix(a.X)
    lab = a.obs["reference_label"].astype(str).to_numpy()
    atlas = (a.obs["condition"].astype(str).to_numpy() == "atlas") & np.isin(lab, classes)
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
    Path(o.out).mkdir(parents=True, exist_ok=False)
    (Path(o.out) / "partC_markers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def marker_compare(x, rows, call, s, info, pos):
    m = call == s
    out = []
    for gene, kind in [(n, "naming") for n in info["naming_off_panel"]] + [(d["gene"], "atlas_derived")
                                                                          for d in info["atlas_derived"]]:
        det = np.asarray(x[rows, pos[gene]].todense()).ravel() > 0
        out.append(dict(state=s, gene=gene, kind=kind, cells_called=int(m.sum()),
                        rate_called=float(det[m].mean()) if m.any() else np.nan,
                        rate_other=float(det[~m].mean()) if (~m).any() else np.nan))
    return out


def readout_stage(o):
    c, a = load(o.contract)
    classes = list(c["classes"])
    out = Path(o.out)
    mk = json.loads((out / "partC_markers.json").read_text())
    pos = {g: i for i, g in enumerate(np.asarray(a.var_names, str))}
    x = sparse.csc_matrix(a.X)
    obs = a.obs
    lib = pd.read_csv(Path(o.library) / "library_predictions.csv.gz", usecols=lambda k: k in COLUMNS,
                      dtype={"cell_barcode": str})
    if not lib.cell_barcode.is_unique:
        raise AssertionError("a cell is predicted more than once")
    lib = lib.set_index("cell_barcode")
    cond = obs["condition"].astype(str)
    lab = obs["reference_label"].astype(str)
    groups = {o.query_condition: obs.index[cond.eq(o.query_condition).to_numpy()],
              "atlas_heldout_reference": obs.index[(cond.eq("atlas") & lab.isin(classes)).to_numpy()]}
    checks = {f"{g}_cells": int(len(ids)) for g, ids in groups.items()}
    checks.update({f"{g}_predicted": int(lib.index.isin(ids).sum()) for g, ids in groups.items()})
    checks["library_rows"] = int(len(lib))
    for g in groups:
        if checks[f"{g}_predicted"] != checks[f"{g}_cells"] or checks[f"{g}_cells"] == 0:
            raise AssertionError(f"{g}: not every cell is predicted once")
    state_rows, marker_rows, overall = [], [], {}
    for g, ids in groups.items():
        f = lib.loc[ids]
        call = f["prediction"].astype(str).to_numpy()
        flag = f["novelty_flag_5pct"].astype(bool).to_numpy()
        rel = f["resolution"].astype(str).eq("broad_identity").to_numpy()
        rows = obs.index.get_indexer(ids)
        overall[g] = dict(cells=int(len(ids)), novelty_flag_rate=float(flag.mean()), released_share=float(rel.mean()))
        for s in classes:
            m = call == s
            state_rows.append(dict(group=g, state=s, cells=int(m.sum()), share=float(m.mean()),
                                   novelty_flag_rate=float(flag[m].mean()) if m.any() else np.nan,
                                   released_share=float(rel[m].mean()) if m.any() else np.nan))
            marker_rows += [dict(group=g, **r) for r in marker_compare(x, rows, call, s, mk["states"][s], pos)]
    markers = pd.DataFrame(marker_rows)
    markers["difference"] = markers.rate_called - markers.rate_other
    summary = (markers.groupby(["group", "state"], sort=False)
               .agg(markers=("gene", "size"), mean_difference=("difference", "mean"),
                    markers_higher_in_called=("difference", lambda v: int((v > 0).sum())))
               .reset_index())
    q = groups[o.query_condition]
    qcall = lib.loc[q, "prediction"].astype(str).to_numpy()
    for col in list(o.by) + ["donor_id"]:
        key = lib.loc[q, "donor_id"].astype(str).to_numpy() if col == "donor_id" else obs.loc[q, col].astype(str).to_numpy()
        pd.crosstab(key, qcall).to_csv(out / f"partC_query_calls_by_{col}.csv")
    within_rows = []
    if o.within:
        level = obs.loc[q, o.within].astype(str).to_numpy()
        rows_all = obs.index.get_indexer(q)
        for lv in sorted(set(level)):
            sel = level == lv
            call_lv, rows_lv = qcall[sel], rows_all[sel]
            for s in classes:
                n_in, n_out = int((call_lv == s).sum()), int((call_lv != s).sum())
                if n_in >= MIN_CELLS and n_out >= MIN_CELLS:
                    d = pd.DataFrame(marker_compare(x, rows_lv, call_lv, s, mk["states"][s], pos))
                    diff = d.rate_called - d.rate_other
                    within_rows.append(dict(level=lv, cells=int(sel.sum()), state=s, called=n_in, summarized=True,
                                            mean_difference=float(diff.mean()),
                                            markers_higher_in_called=int((diff > 0).sum())))
                else:
                    within_rows.append(dict(level=lv, cells=int(sel.sum()), state=s, called=n_in, summarized=False,
                                            mean_difference=np.nan, markers_higher_in_called=np.nan))
        pd.DataFrame(within_rows).to_csv(out / f"partC_within_{o.within}.csv", index=False)
    states = pd.DataFrame(state_rows)
    states.to_csv(out / "partC_states.csv", index=False)
    markers.to_csv(out / "partC_marker_detection.csv", index=False)
    summary.to_csv(out / "partC_marker_summary.csv", index=False)
    (out / "partC_summary.json").write_text(json.dumps(dict(query_condition=o.query_condition, checks=checks,
                                                            overall=overall), indent=1) + "\n")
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
    ap.add_argument("--query-condition", required=True)
    ap.add_argument("--by", nargs="*", default=[])
    ap.add_argument("--within")
    o = ap.parse_args()
    markers_stage(o) if o.stage == "markers" else readout_stage(o)


if __name__ == "__main__":
    main()
