"""Rebuild cell labels for the Jasmine et al. 2025 (Mucosal Immunol 18:1325) female mouse urethra atlas.

GEO (GSE293686) ships only CellRanger filtered matrices, so labels are reconstructed:
their Seurat recipe (Supplementary File 1) is mirrored in scanpy, cells are over-clustered,
and every cluster is assigned to the paper's own named marker sets (Tables S1, S2, S3, S9, S15)
level by level: stress removal -> compartment -> subtype.  Output is a raw-count h5ad with
`ref_l1` / `ref_l2` labels plus per-cluster assignment margins.
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
SUPP = ROOT / "supp"
OUT = ROOT / "reference"
OUT.mkdir(exist_ok=True)
SEED = 0

LIBS = {
    "UR_1": ("GSM8888376_UR_1_filtered_feature_bc_matrix.h5", "whole", 1),
    "UR_2": ("GSM8888377_UR_2_filtered_feature_bc_matrix.h5", "whole", 2),
    "UREpi_1": ("GSM8888378_UREpi_1_filtered_feature_bc_matrix.h5", "epithelial_prep", 1),
    "UREpi_2": ("GSM8888379_UREpi_2_filtered_feature_bc_matrix.h5", "epithelial_prep", 2),
    "URSt_1": ("GSM8888380_URSt_1_filtered_feature_bc_matrix.h5", "stromal_prep", 1),
    "URSt_2": ("GSM8888381_URSt_2_filtered_feature_bc_matrix.h5", "stromal_prep", 2),
}

# Paper cluster -> name.  S1/S2 numbering comes from the script's subset() calls and Fig 2B;
# S9 names come from Fig 3B; S3/S15 carry names in the table itself.
S1_STRESSED = {"1", "5"}  # removed by subset(idents=c(0,2,3,4,6,7,8,9,10,11))
S2_COMPARTMENT = {
    "0": "Epithelial", "1": "Epithelial", "2": "Epithelial", "3": "Epithelial", "7": "Epithelial", "10": "Epithelial",
    "5": "Immune", "8": "Immune", "9": "Immune",
    "4": "Stromal", "6": "Stromal",
}
S9_NAMES = {
    "0": "Intermediate", "1": "Fibroblast", "2": "Basal", "3": "Vascular endothelium", "4": "Luminal",
    "5": "Squamous", "6": "Smooth muscle", "7": "Myeloid", "8": "Glandular", "9": "Lymphatic endothelium",
    "10": "Proliferating", "11": "Lymphoid", "12": "Glial", "13": "Ackr1+ endothelium",
}
S9_COMPARTMENT = {k: ("Immune" if v in {"Myeloid", "Lymphoid"} else
                      "Stromal" if v in {"Fibroblast", "Vascular endothelium", "Smooth muscle",
                                         "Lymphatic endothelium", "Glial", "Ackr1+ endothelium"} else
                      "Epithelial") for k, v in S9_NAMES.items()}
S3_RENAME = {
    "0_Patrolling monocytes": "Patrolling monocyte", "1_Mac-Activated": "Mac-A", "2_Mac-Endocytic": "Mac-E",
    "3_NK cells": "NK", "4_Gamma Delta T cells": "gd T", "5_T helper cells": "T helper",
    "6_Neutrophils": "Neutrophil", "7_B cells": "B", "8_T cytotoxic": "T cytotoxic", "9_Dendritic cells": "DC",
}
S15_RENAME = {
    "0_Intermediate": "Intermediate", "1_Basal": "Basal", "2_Squamous": "Squamous", "3_Luminal": "Luminal",
    "4_Proliferating": "Proliferating", "5_Glandular": "Glandular", "6_NE": "Neuroendocrine",
}
L1_OF_L2 = {
    **{k: "Epithelial" for k in ["Basal", "Intermediate", "Luminal", "Squamous", "Glandular", "Neuroendocrine", "Proliferating"]},
    "Fibroblast": "Fibroblast", "Smooth muscle": "Smooth muscle", "Glial": "Glial",
    "Vascular endothelium": "Endothelial", "Ackr1+ endothelium": "Endothelial", "Lymphatic endothelium": "Lymphatic endothelium",
    **{k: "Myeloid" for k in ["Mac-A", "Mac-E", "Patrolling monocyte", "Neutrophil", "DC"]},
    **{k: "Lymphoid" for k in ["B", "T helper", "T cytotoxic", "gd T", "NK"]},
}
STROMAL_S9 = {"1", "3", "6", "9", "12", "13"}


def marker_sets(xlsx: str, rename: dict | None = None, keep: set | None = None, top: int = 50) -> dict[str, list[str]]:
    df = pd.read_excel(SUPP / xlsx)
    df["cluster"] = df["cluster"].astype(str).str.strip()
    df["gene"] = df["gene"].astype(str)
    df = df[(df.p_val_adj < 0.05) & (df.avg_log2FC > 0) & (df["pct.1"] >= 0.3)]
    out = {}
    for cl, g in df.groupby("cluster"):
        if keep is not None and cl not in keep:
            continue
        name = rename.get(cl, cl) if rename else cl
        out[name] = list(g.sort_values("avg_log2FC", ascending=False).gene.head(top))
    return out


def load_lib(lib: str) -> ad.AnnData:
    fname, prep, rep = LIBS[lib]
    a = sc.read_10x_h5(RAW / fname)
    a.var_names_make_unique()
    a.obs_names = [f"{lib}_{b}" for b in a.obs_names]
    a.obs["library"] = lib
    a.obs["prep"] = prep
    a.obs["replicate"] = rep
    a.X = sp.csr_matrix(a.X, dtype=np.float32)
    a.var["mt"] = a.var_names.str.startswith("mt-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    keep = (a.obs.n_genes_by_counts > 200) & (a.obs.n_genes_by_counts < 5000) & (a.obs.pct_counts_mt < 15)
    print(f"{lib}: {a.n_obs} -> {int(keep.sum())} after QC (200<nFeature<5000, mt<15%)", flush=True)
    return a[keep.values].copy()


def embed(a: ad.AnnData, res: float, n_pcs: int = 20) -> ad.AnnData:
    """Seurat-like: LogNormalize 1e4, vst-2000 HVG, scale, PCA, kNN(20) on n_pcs, Leiden (over-clustered)."""
    b = a.copy()
    b.layers["counts"] = b.X.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    try:
        sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat_v3", layer="counts")
    except ImportError:  # seurat_v3 needs scikit-misc; fall back to dispersion-based HVGs
        sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat")
    h = b[:, b.var.highly_variable].copy()
    sc.pp.scale(h, max_value=10)
    sc.tl.pca(h, n_comps=max(n_pcs, 30), random_state=SEED)
    sc.pp.neighbors(h, n_neighbors=20, n_pcs=n_pcs, random_state=SEED)
    sc.tl.leiden(h, resolution=res, flavor="igraph", n_iterations=2, random_state=SEED, key_added="oc")
    b.obs["oc"] = h.obs["oc"].values
    b.obsm["X_pca"] = h.obsm["X_pca"]
    return b


def assign(b: ad.AnnData, sets: dict[str, list[str]], tag: str) -> pd.DataFrame:
    """Score each marker set per cell, average per over-cluster, z-score across clusters, take argmax."""
    cols = []
    for name, genes in sets.items():
        genes = [g for g in genes if g in b.var_names]
        col = f"_s_{tag}_{name}"
        sc.tl.score_genes(b, genes, score_name=col, random_state=SEED, use_raw=False)
        cols.append(col)
    m = b.obs.groupby("oc", observed=True)[cols].mean()
    z = (m - m.mean()) / m.std(ddof=0).replace(0, 1)
    best = z.idxmax(axis=1).str.replace(f"_s_{tag}_", "", regex=False)
    srt = np.sort(z.values, axis=1)
    res = pd.DataFrame({"label": best, "z_best": srt[:, -1], "margin": srt[:, -1] - srt[:, -2],
                        "n_cells": b.obs["oc"].value_counts().reindex(m.index).values}, index=m.index)
    b.obs.drop(columns=cols, inplace=True)
    return res


def label_cells(b: ad.AnnData, table: pd.DataFrame) -> pd.Series:
    return b.obs["oc"].map(table["label"]).astype(str)


def run_group(name: str, libs: list[str], compartment_xlsx: str, compartment_map: dict, stress: bool) -> ad.AnnData:
    a = ad.concat([load_lib(x) for x in libs], merge="same")
    log = {}
    if stress:  # mirror the paper: drop the S1 stressed clusters before compartment calls
        b = embed(a, res=2.0)
        t = assign(b, marker_sets("mmc2.xlsx"), "S1")
        t.to_csv(OUT / f"{name}_stress_assignment.csv")
        is_stress = label_cells(b, t).isin(S1_STRESSED).values
        log["stressed_removed"] = int(is_stress.sum())
        print(f"{name}: removing {is_stress.sum()} stressed cells", flush=True)
        a = a[~is_stress].copy()

    b = embed(a, res=2.0)
    ref_sets = marker_sets(compartment_xlsx)
    t = assign(b, ref_sets, "comp")
    t["compartment"] = t["label"].map(compartment_map)
    t.to_csv(OUT / f"{name}_compartment_assignment.csv")
    a.obs["paper_cluster"] = label_cells(b, t).values
    a.obs["compartment"] = a.obs["paper_cluster"].map(compartment_map).values
    a.obs["compartment_margin"] = b.obs["oc"].map(t["margin"]).astype(float).values

    a.obs["ref_l2"] = "unassigned"
    a.obs["ref_l2_margin"] = np.nan
    subsets = {
        "Epithelial": (marker_sets("mmc16.xlsx", rename=S15_RENAME), 1.5),
        "Immune": (marker_sets("mmc4.xlsx", rename=S3_RENAME), 2.0),
        "Stromal": (marker_sets("mmc10.xlsx", rename=S9_NAMES, keep=STROMAL_S9), 1.5),
    }
    for comp, (sets, res) in subsets.items():
        idx = np.where(a.obs["compartment"].values == comp)[0]
        sub = a[idx].copy()
        sb = embed(sub, res=res, n_pcs=15 if comp == "Immune" else 20)
        st = assign(sb, sets, comp)
        st.to_csv(OUT / f"{name}_{comp}_subtype_assignment.csv")
        a.obs.iloc[idx, a.obs.columns.get_loc("ref_l2")] = label_cells(sb, st).values
        a.obs.iloc[idx, a.obs.columns.get_loc("ref_l2_margin")] = sb.obs["oc"].map(st["margin"]).astype(float).values
        log[comp] = sb.obs["oc"].map(st["label"]).value_counts().to_dict()
        print(f"{name} {comp}: {log[comp]}", flush=True)
    a.obs["ref_l1"] = a.obs["ref_l2"].map(L1_OF_L2).fillna("unassigned")
    a.obs["ref_group"] = name
    (OUT / f"{name}_log.json").write_text(json.dumps(log, indent=1, default=int))
    return a


def main() -> None:
    whole = run_group("whole", ["UR_1", "UR_2"], "mmc3.xlsx", S2_COMPARTMENT, stress=True)
    sep = run_group("epistroma", ["UREpi_1", "UREpi_2", "URSt_1", "URSt_2"], "mmc10.xlsx", S9_COMPARTMENT, stress=False)
    ref = ad.concat([whole, sep], merge="same")
    ref.obs["batch"] = ref.obs["library"].astype(str)
    ref.layers["counts"] = ref.X.copy()
    for c in ["library", "prep", "ref_l1", "ref_l2", "ref_group", "compartment", "paper_cluster", "batch"]:
        ref.obs[c] = ref.obs[c].astype(str).astype("category")
    ref.write_h5ad(OUT / "jasmine2025_urethra_reference_counts.h5ad", compression="gzip")

    tab = pd.crosstab(ref.obs["ref_l2"], ref.obs["library"])
    tab["total"] = tab.sum(1)
    tab.to_csv(OUT / "reference_label_counts_by_library.csv")
    print(tab.to_string(), flush=True)

    # Fidelity check against Table S11 (immune counts per epi/stromal library).
    imm = ref.obs[ref.obs.ref_group == "epistroma"]
    s11_map = {"Mac-A": "Mac-A", "Mac-E": "Mac-E", "NK": "NK cells", "DC": "DC", "B": "B cells",
               "T helper": "T cells", "T cytotoxic": "T cells", "gd T": "T cells",
               "Patrolling monocyte": "Mono./Neut.", "Neutrophil": "Mono./Neut."}
    imm = imm[imm.ref_l2.isin(s11_map)]
    ours = pd.crosstab(imm.ref_l2.map(s11_map), imm.library)
    paper = pd.DataFrame({"UREpi_1": [105, 36, 0, 19, 0, 9, 0], "UREpi_2": [338, 44, 0, 30, 4, 12, 0],
                          "URSt_1": [64, 62, 51, 25, 37, 14, 19], "URSt_2": [88, 108, 98, 27, 48, 24, 7]},
                         index=["Mac-A", "T cells", "Mac-E", "NK cells", "Mono./Neut.", "DC", "B cells"])
    cmp = paper.join(ours.reindex(paper.index).fillna(0).astype(int), lsuffix="_paper", rsuffix="_rebuilt")
    cmp.to_csv(OUT / "table_s11_immune_count_check.csv")
    print(cmp.to_string(), flush=True)

    markers = ["Krt5", "Trp63", "Krt14", "Krt4", "Krt13", "Upk1a", "Cxcl17", "Pigr", "Mmp7", "Slpi", "Tuft1", "Mki67",
               "Cldn10", "Aqp5", "Atp6v1b1", "Chga", "Tph1", "Col1a1", "Pdgfra", "Dpt", "Myh11", "Acta2", "Pecam1", "Emcn",
               "Ackr1", "Prox1", "Mmrn1", "Plp1", "Ptprc", "Cx3cr1", "H2-Ab1", "Cd74", "Mrc1", "Lyve1", "Folr2", "Cd163",
               "Plac8", "Ace", "S100a8", "Zfp366", "Flt3", "Cd79a", "Cd3e", "Lef1", "Trgc1", "Il23r", "Gzma", "Klre1", "Nkg7"]
    X = ref[:, markers].X
    det = pd.DataFrame((X > 0).toarray(), columns=markers, index=ref.obs_names)
    det.groupby(ref.obs["ref_l2"].values).mean().round(3).to_csv(OUT / "reference_marker_detection_by_label.csv")


if __name__ == "__main__":
    main()
