#!/usr/bin/env python3
"""Experiment 1, Part C (ii) input. One AnnData for `nbcvae prepare`:

- the stroma cells of the lab's urethra atlas (compartment == "stroma"), in the atlas's own order: counts from layer
  "counts", their own training label and library, condition "atlas";
- then the scMuscle cells with prefilter_IDs == "FAPs":
  - counts from raw.X; genes matched by symbol (scMuscle has no Ensembl IDs);
  - training label "Unassigned (excluded)", compartment "stroma", condition "scmuscle";
  - barcode prefixed "scmuscle|";
  - library = one of the atlas libraries (shuffled with seed 20261124, dealt round-robin over the sorted
    libraries), which only decides which outer fold's model predicts the cell;
  - traced columns: query_sample, query_source, query_fap_subtype, query_injury, query_material, query_age,
    query_soupx.
The gene axis is the atlas genes also present in scMuscle, in atlas order; every gene in --required (JSON list) must
remain. X holds the counts (float32, CSR). Writes OUT and OUT with suffix _manifest.json.
Usage: python -I build_partC_scmuscle_input.py --atlas H5AD --scmuscle H5AD --required JSON --out H5AD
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
TRACE = {"query_sample": "sample", "query_source": "source.label", "query_fap_subtype": "harmony_res.1.2_IDs",
         "query_injury": "injury", "query_material": "material", "query_age": "age", "query_soupx": "soupx.used"}
# scMuscle raw holds SoupX-corrected (fractional) counts for most cells; they are rounded to the nearest integer.


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_counts(name, m):
    d = m.data
    if not (np.isfinite(d).all() and (d >= 0).all() and np.allclose(d, np.rint(d), atol=1e-5)):
        raise ValueError(f"{name}: counts are not non-negative integers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--scmuscle", type=Path, required=True)
    ap.add_argument("--required", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    required = json.loads(a.required.read_text())
    atlas = ad.read_h5ad(a.atlas)
    A = atlas[atlas.obs["compartment"].astype(str).to_numpy() == "stroma"]
    ac = sparse.csr_matrix(A.layers["counts"]).astype(np.float32)
    check_counts("atlas", ac)
    agenes = np.asarray(A.var_names, str)
    s = ad.read_h5ad(a.scmuscle, backed="r")
    idx = np.flatnonzero(s.obs["prefilter_IDs"].astype(str).to_numpy() == "FAPs")
    sobs = s.obs.iloc[idx].copy()
    sgenes = np.asarray(s.raw.var_names, str)
    if pd.Index(sgenes).duplicated().any():
        raise ValueError("duplicate scMuscle gene symbols")
    sx = sparse.csr_matrix(s.raw.X[idx]).astype(np.float64)
    if (sx.data < 0).any() or not np.isfinite(sx.data).all():
        raise ValueError("scmuscle: negative or non-finite values")
    rounding = dict(nonzero_entries=int(sx.nnz),
                    non_integer_entries=int((~np.isclose(sx.data, np.rint(sx.data), atol=1e-5)).sum()),
                    total_before=float(sx.data.sum()))
    sx.data = np.rint(sx.data)
    sx.eliminate_zeros()
    sx = sx.astype(np.float32)
    rounding.update(total_after=float(sx.data.sum()), nonzero_after=int(sx.nnz))
    check_counts("scmuscle", sx)
    spos = pd.Series(np.arange(len(sgenes)), index=sgenes)
    present = np.isin(agenes, sgenes)
    missing_required = [g for g in required if g not in set(agenes[present])]
    if missing_required:
        raise ValueError(f"required genes missing after the gene match: {missing_required}")
    keep_genes = agenes[present]
    ac = ac[:, np.flatnonzero(present)]
    sx = sx[:, spos.reindex(keep_genes).to_numpy().astype(int)]
    libs = sorted(A.obs["library"].astype(str).unique())
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(idx))
    assigned = np.empty(len(idx), dtype=object)
    for k, i in enumerate(order):
        assigned[i] = libs[k % len(libs)]
    obs_a = pd.DataFrame(dict(
        v7_fine_training_label=A.obs["v7_fine_training_label"].astype(str).to_numpy(),
        library=A.obs["library"].astype(str).to_numpy(), compartment="stroma", condition="atlas", source="atlas_v7",
        **{k: "none" for k in TRACE}), index=np.asarray(A.obs_names, str))
    obs_s = pd.DataFrame(dict(
        v7_fine_training_label=EXCLUDED, library=assigned.astype(str), compartment="stroma", condition="scmuscle",
        source="scmuscle2021", **{k: sobs[v].astype(str).to_numpy() for k, v in TRACE.items()}),
        index=["scmuscle|" + b for b in np.asarray(sobs.index, str)])
    obs = pd.concat([obs_a, obs_s])
    if not obs.index.is_unique:
        raise ValueError("duplicate cell identifiers")
    x = sparse.vstack([ac, sx]).tocsr()
    out = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=pd.Index(keep_genes)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(a.out, compression="gzip")
    manifest = dict(
        plan_sha256="4933ea110c03fa147ecd65ea17e262ade04dff3eab4f87277403a1e8d1086166", deviation="D11", seed=SEED,
        atlas=dict(path=str(a.atlas), stroma_cells=int(A.n_obs), libraries=libs),
        scmuscle=dict(path=str(a.scmuscle), faps=int(len(idx)),
                      by_subtype={k: int(v) for k, v in obs_s["query_fap_subtype"].value_counts().items()},
                      by_material={k: int(v) for k, v in obs_s["query_material"].value_counts().items()},
                      by_injury={k: int(v) for k, v in obs_s["query_injury"].value_counts().items()},
                      by_source={k: int(v) for k, v in obs_s["query_source"].value_counts().items()},
                      by_assigned_library={k: int(v) for k, v in pd.Series(assigned).value_counts().items()},
                      by_soupx={k: int(v) for k, v in obs_s["query_soupx"].value_counts().items()},
                      rounding_d12=rounding,
                      median_counts=float(np.median(np.asarray(sx.sum(1)).ravel()))),
        genes=dict(atlas=int(len(agenes)), scmuscle=int(len(sgenes)), kept=int(len(keep_genes)),
                   atlas_genes_dropped=int((~present).sum()), required=len(required), required_missing=0,
                   matched_by="symbol"),
        cells=int(out.n_obs), nnz=int(x.nnz), out=str(a.out), out_sha256=digest(a.out))
    Path(str(a.out).replace(".h5ad", "_manifest.json")).write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
