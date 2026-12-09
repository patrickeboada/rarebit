#!/usr/bin/env python3
"""Experiment 1, Part C within-library check, added post hoc. Descriptive only; there is no rule.

Uses the existing Part C outputs: the prepared counts, library_predictions.csv.gz read with explicit columns, and the
off-panel markers fixed in partC_markers.json. Within each Jasmine library group (stromal prep, whole urethra, and
each of those four libraries alone; the epithelial prep is counted only), and for each state, it compares the
detection rate (at least 1 count) of the state's off-panel markers in the group's cells called the state against the
group's cells called any other state. A state is summarized only where at least MIN_CELLS cells were called it and at
least MIN_CELLS were called something else. Also writes the median total counts and genes detected per cell, by
Jasmine library and for the atlas held-out reference.
Usage: python -I partC_within_library.py --contract C --library LIB --markers MARKERS_JSON --out OUT
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

MIN_CELLS = 20
GROUPS = {"stromal prep (URSt_1+URSt_2)": ["URSt_1", "URSt_2"], "whole urethra (UR_1+UR_2)": ["UR_1", "UR_2"],
          "URSt_1": ["URSt_1"], "URSt_2": ["URSt_2"], "UR_1": ["UR_1"], "UR_2": ["UR_2"],
          "epithelial prep (UREpi_1+UREpi_2)": ["UREpi_1", "UREpi_2"]}
COUNT_ONLY = {"epithelial prep (UREpi_1+UREpi_2)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--markers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    c = json.loads(a.contract.read_text())
    p = Path(c["counts_path"])
    p = p if p.is_absolute() else a.contract.parent / p
    d = ad.read_h5ad(p)
    d.obs.index = d.obs.index.astype(str)
    classes = list(c["classes"])
    mk = json.loads(a.markers.read_text())
    genes = np.asarray(d.var_names, str)
    pos = {g: i for i, g in enumerate(genes)}
    x = sparse.csr_matrix(d.X)
    obs = d.obs
    lib = pd.read_csv(a.library / "library_predictions.csv.gz", usecols=["cell_barcode", "prediction"],
                      dtype={"cell_barcode": str}).set_index("cell_barcode")
    jas = obs.index[obs["condition"].astype(str).eq("jasmine").to_numpy()]
    jlib = obs.loc[jas, "jasmine_library"].astype(str)
    call = lib.loc[jas, "prediction"].astype(str)
    state_rows, marker_rows = [], []
    for gname, libs in GROUPS.items():
        ids = jas[jlib.isin(libs).to_numpy()]
        cg = call.loc[ids].to_numpy()
        rows = obs.index.get_indexer(ids)
        for s in classes:
            m = cg == s
            n_in, n_out = int(m.sum()), int((~m).sum())
            ok = gname not in COUNT_ONLY and n_in >= MIN_CELLS and n_out >= MIN_CELLS
            diffs = []
            if ok:
                info = mk["states"][s]
                for gene in info["naming_off_panel"] + [e["gene"] for e in info["atlas_derived"]]:
                    det = np.asarray(x[rows][:, pos[gene]].todense()).ravel() > 0
                    rc, ro = float(det[m].mean()), float(det[~m].mean())
                    diffs.append(rc - ro)
                    marker_rows.append(dict(group=gname, state=s, gene=gene, rate_called=rc, rate_other=ro,
                                            difference=rc - ro))
            state_rows.append(dict(group=gname, cells=int(len(ids)), state=s, called=n_in, other=n_out,
                                   summarized=ok, mean_difference=float(np.mean(diffs)) if diffs else None,
                                   markers_higher_in_called=int(sum(v > 0 for v in diffs)) if diffs else None))
    tot = np.asarray(x.sum(1)).ravel()
    ngenes = np.diff(x.indptr)
    depth = []
    for lname in sorted(jlib.unique()):
        r = obs.index.get_indexer(jas[jlib.eq(lname).to_numpy()])
        depth.append(dict(group=f"Jasmine {lname}", cells=int(len(r)), median_counts=float(np.median(tot[r])),
                          median_genes=float(np.median(ngenes[r]))))
    ref = (obs["condition"].astype(str).eq("atlas") & obs["reference_label"].astype(str).isin(classes)).to_numpy()
    r = np.flatnonzero(ref)
    depth.append(dict(group="atlas held-out reference", cells=int(len(r)), median_counts=float(np.median(tot[r])),
                      median_genes=float(np.median(ngenes[r]))))
    states = pd.DataFrame(state_rows)
    states.to_csv(a.out / "within_library_states.csv", index=False)
    pd.DataFrame(marker_rows).to_csv(a.out / "within_library_markers.csv", index=False)
    pd.DataFrame(depth).to_csv(a.out / "depth.csv", index=False)
    print(states.round(3).to_string(index=False))
    print(pd.DataFrame(depth).to_string(index=False))


if __name__ == "__main__":
    main()
