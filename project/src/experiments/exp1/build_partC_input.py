#!/usr/bin/env python3
"""Experiment 1, Part C input. One AnnData for `nbcvae prepare`:

- the stroma cells of the lab's urethra atlas (compartment == "stroma"), in the atlas's own order: counts from layer
  "counts", their own training label and library, condition "atlas";
- then the Jasmine et al. 2025 cells whose label rebuilt by build_reference.py (ref_l2) is "Fibroblast":
  - counts from their "counts" layer (else X), genes matched to the atlas genes by Ensembl ID (else by symbol)
    in atlas order;
  - training label "Unassigned (excluded)", compartment "stroma", condition "jasmine";
  - barcode prefixed "jasmine|", original library kept in jasmine_library;
  - library = one of the atlas libraries (shuffled with seed 20261124, dealt round-robin over the sorted
    libraries), which only decides which outer fold's model predicts the cell.
X holds the counts (float32, CSR). Writes OUT and OUT with suffix _manifest.json.
Usage: python -I build_partC_input.py --atlas H5AD --jasmine H5AD --out H5AD
"""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

SEED = 20261124
EXCLUDED = "Unassigned (excluded)"
ID_COLUMNS = ["gene_ids", "gene_id", "ensembl_id", "gene_ids-0"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def id_column(var):
    for c in ID_COLUMNS:
        if c in var.columns:
            return c
    return None


def check_counts(name, m):
    d = m.data
    if not (np.isfinite(d).all() and (d >= 0).all() and np.allclose(d, np.rint(d), atol=1e-5)):
        raise ValueError(f"{name}: counts are not non-negative integers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--jasmine", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    atlas = ad.read_h5ad(a.atlas)
    keep = atlas.obs["compartment"].astype(str).to_numpy() == "stroma"
    A = atlas[keep]
    ac = sparse.csr_matrix(A.layers["counts"]).astype(np.float32)
    check_counts("atlas", ac)
    agenes = np.asarray(A.var_names, str)
    jas = ad.read_h5ad(a.jasmine)
    fib = jas.obs["ref_l2"].astype(str).to_numpy() == "Fibroblast"
    J = jas[fib]
    jc = sparse.csr_matrix(J.layers["counts"] if "counts" in J.layers else J.X).astype(np.float32)
    check_counts("jasmine", jc)
    acol, jcol = id_column(A.var), id_column(J.var)
    if acol and jcol:
        key_a = A.var[acol].astype(str).to_numpy()
        key_j = J.var[jcol].astype(str).to_numpy()
        matched_by = "ensembl_id"
    else:
        key_a, key_j, matched_by = agenes, np.asarray(J.var_names, str), "symbol"
    if pd.Index(key_j).duplicated().any() or pd.Index(key_a).duplicated().any():
        raise ValueError(f"duplicate {matched_by} keys")
    pos = pd.Series(np.arange(len(key_j)), index=key_j).reindex(key_a)
    if pos.isna().any():
        raise ValueError(f"{int(pos.isna().sum())} atlas genes have no Jasmine match")
    pos = pos.to_numpy().astype(int)
    symbol_mismatch = int((np.asarray(J.var_names, str)[pos] != agenes).sum())
    jc = jc[:, pos]
    libs = sorted(A.obs["library"].astype(str).unique())
    rng = np.random.default_rng(SEED)
    order = rng.permutation(J.n_obs)
    assigned = np.empty(J.n_obs, dtype=object)
    for k, i in enumerate(order):
        assigned[i] = libs[k % len(libs)]
    obs_a = pd.DataFrame(dict(
        v7_fine_training_label=A.obs["v7_fine_training_label"].astype(str).to_numpy(),
        library=A.obs["library"].astype(str).to_numpy(), compartment="stroma", condition="atlas",
        source="atlas_v7", jasmine_library="none"), index=np.asarray(A.obs_names, str))
    obs_j = pd.DataFrame(dict(
        v7_fine_training_label=EXCLUDED, library=assigned.astype(str), compartment="stroma", condition="jasmine",
        source="jasmine2025", jasmine_library=J.obs["library"].astype(str).to_numpy()),
        index=["jasmine|" + b for b in np.asarray(J.obs_names, str)])
    obs = pd.concat([obs_a, obs_j])
    if not obs.index.is_unique:
        raise ValueError("duplicate cell identifiers")
    x = sparse.vstack([ac, jc]).tocsr()
    var = pd.DataFrame(index=pd.Index(agenes))
    if acol:
        var["gene_ids"] = A.var[acol].astype(str).to_numpy()
    out = ad.AnnData(X=x, obs=obs, var=var)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(a.out, compression="gzip")
    manifest = dict(
        plan_sha256="4933ea110c03fa147ecd65ea17e262ade04dff3eab4f87277403a1e8d1086166", deviation="D9", seed=SEED,
        atlas=dict(path=str(a.atlas), sha256=digest(a.atlas), stroma_cells=int(A.n_obs), libraries=libs,
                   labels={k: int(v) for k, v in A.obs["v7_fine_training_label"].astype(str).value_counts().items()},
                   cells_by_library={k: int(v) for k, v in A.obs["library"].astype(str).value_counts().items()}),
        jasmine=dict(path=str(a.jasmine), sha256=digest(a.jasmine), fibroblasts=int(J.n_obs),
                     by_original_library={k: int(v) for k, v in J.obs["library"].astype(str).value_counts().items()},
                     by_assigned_library={k: int(v) for k, v in pd.Series(assigned).value_counts().items()}),
        genes=dict(n=int(len(agenes)), matched_by=matched_by, symbol_mismatches=symbol_mismatch,
                   jasmine_genes_total=int(J.n_vars)),
        cells=int(out.n_obs), nnz=int(x.nnz), out=str(a.out), out_sha256=digest(a.out))
    Path(str(a.out).replace(".h5ad", "_manifest.json")).write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
