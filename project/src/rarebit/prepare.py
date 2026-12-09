"""Turn an AnnData of raw counts into a training dataset for rarebit train (rarebit prepare).

The dataset is a folder with two files:

- counts.h5ad: integer counts (a row per cell, a column per gene) and the obs columns rarebit train reads:
  reference_label and observed_label (both the training label), donor_id, condition and
  sampling_weight.
- dataset_contract.json: the classes, their parent groups, the marker programs, and the sha256 of
  counts.h5ad (training refuses to start if the file changed).

Cells with a missing (NaN, None, empty or blank) or excluded label, or in a class with fewer than
min_cells_per_class labeled cells, are labeled Unassigned (excluded). They are never fitted but are
still predicted, in the fold where their donor is held out.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from rarebit.errors import InputError, MismatchError, MissingInputError
from rarebit.stacked_cvae.artifacts import digest

EXCLUDED = "Unassigned (excluded)"
SCHEMA = "rarebit.cross_dataset.v1"
MIN_DONORS = 8
WRITTEN_OBS = ("reference_label", "observed_label", "donor_id", "condition", "sampling_weight")  # set by prepare


def some_names(names, n=10) -> str:
    """Up to n names for a message, and how many more there are."""
    names = [str(x) for x in names]
    return str(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def named_layers(adata) -> list:
    """The names of adata's layers (newer anndata versions also list None, which stands for X)."""
    return [name for name in adata.layers if name is not None]


def check_obs_columns(obs, keys) -> None:
    """Stop with an InputError on the first (option, column) pair in keys whose column obs lacks."""
    for option, column in keys:
        if column not in obs.columns:
            raise InputError(f"{option} {column!r} is not an obs column; obs columns: {some_names(obs.columns)}.")


def _as_list(values) -> list:
    """Option values as a list: a single string is one value (not its characters), None is none."""
    if values is None:
        return []
    return [values] if isinstance(values, str) else list(values)


def _counts_matrix(adata, layer=None, use_raw=False):
    if layer and use_raw:
        raise InputError("Give layer or use_raw, not both.")
    if use_raw:
        if adata.raw is None:
            raise InputError("use_raw=True but adata.raw is empty.")
        x, genes = adata.raw.X, adata.raw.var_names
    else:
        if layer and layer not in adata.layers:
            raise InputError(f"layer {layer!r} is not in the AnnData; its layers: {some_names(named_layers(adata))}.")
        x, genes = (adata.layers[layer] if layer else adata.X), adata.var_names
        if x is None:
            raise InputError("adata.X is empty (None): name the layer that holds the raw counts (--layer, layer=), "
                             "or read them from adata.raw (--use-raw, use_raw=True); its layers: "
                             f"{some_names(named_layers(adata))}.")
    x = sparse.csr_matrix(x)
    data = np.asarray(x.data)
    if not np.isfinite(data).all() or (data < 0).any() or not np.allclose(data, np.rint(data), rtol=0, atol=1e-5):
        where = f"layer {layer!r}" if layer else ("adata.raw" if use_raw else "adata.X")
        raise InputError(f"{where} must hold raw integer counts (not normalized or log values).")
    x = x.copy()
    x.data = np.rint(data)
    return x.astype(np.int32), pd.Index(genes.astype(str))


def prepare_dataset(
    adata,
    output_dir,
    *,
    label_key: str,
    donor_key: str,
    name: str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    exclude_labels: Iterable[str] = (),
    min_cells_per_class: int = 20,
    parent_by_class: Mapping[str, str] | None = None,
    marker_programs: Mapping[str, Sequence[str] | str] | None = None,
    drop_genes_regex: str | None = None,
    condition_key: str | None = None,
    sampling_weight_key: str | None = None,
    keep_obs: Iterable[str] = (),
    species: str = "unspecified",
    subset_key: str | None = None,
    subset_values: Iterable[str] = (),
    rename_labels: Mapping[str, str] | None = None,
) -> Path:
    """Write counts.h5ad and dataset_contract.json to output_dir; return the contract path.

    parent_by_class groups classes for the hierarchical release (a call can fall back to its
    parent); every class is its own parent by default. marker_programs maps a class (or any
    other program name) to marker genes; the marker-first gene panel (cvae_markers, mlp_plain and
    the MLP members) takes them first, up to a third of its genes. Genes absent from the data are
    dropped from the programs. drop_genes_regex removes genes from the dataset entirely (for
    example mitochondrial and ribosomal genes).
    subset_key/subset_values keep only cells whose obs value is listed (e.g. one compartment),
    and rename_labels maps label values before anything else (class order follows the sorted names).
    exclude_labels, keep_obs and subset_values take a list, or one value as a string. An exclude or
    rename key that matches no label is a warning.
    """
    import anndata as ad

    exclude_labels, keep_obs, subset_values = (_as_list(v) for v in (exclude_labels, keep_obs, subset_values))
    if subset_values and not subset_key:
        raise InputError("subset_values needs subset_key (the obs column to subset on).")
    reserved = sorted(set(keep_obs) & set(WRITTEN_OBS))
    if reserved:
        raise InputError(f"keep_obs names columns that prepare writes itself: {reserved}")
    optional = [("condition_key", condition_key), ("sampling_weight_key", sampling_weight_key),
                ("subset_key", subset_key)]
    check_obs_columns(adata.obs, [("label_key", label_key), ("donor_key", donor_key)]
                      + [(option, key) for option, key in optional if key] + [("keep_obs", c) for c in keep_obs])
    if subset_key:
        adata = adata[adata.obs[subset_key].astype(str).isin(set(map(str, subset_values))).to_numpy()]
        if adata.n_obs == 0:
            raise InputError(f"No cell has {subset_key} in {list(subset_values)}.")
    out = Path(output_dir)
    name = name or out.name
    counts, genes = _counts_matrix(adata, layer=layer, use_raw=use_raw)
    if not genes.is_unique:
        raise InputError("Gene names must be unique (see AnnData.var_names_make_unique).")
    if not adata.obs_names.is_unique:
        raise InputError("Cell names must be unique (see AnnData.obs_names_make_unique).")
    keep_genes = np.ones(len(genes), bool)
    if drop_genes_regex:
        pattern = re.compile(drop_genes_regex)
        keep_genes = np.array([not pattern.search(g) for g in genes])  # anywhere in the name; anchor with ^ or $
    counts, genes = counts[:, keep_genes], genes[keep_genes]

    obs = adata.obs
    label = obs[label_key].astype(object).where(obs[label_key].notna(), EXCLUDED).astype(str)
    present = set(label)
    if rename_labels:
        _warn_unmatched("rename_labels keys", [k for k in rename_labels if k not in present], present, "rename")
        label = label.replace(dict(rename_labels))
        present = set(label)
    exclude = set(map(str, exclude_labels))
    _warn_unmatched("exclude_labels", sorted(exclude - present), present, "exclude")
    # an empty or blank label is a missing label (unannotated cells are often written as "")
    label = label.where(label.astype(str).str.strip().ne("") & ~label.isin(exclude), EXCLUDED)
    size = label[label != EXCLUDED].value_counts()
    classes = sorted(c for c in size.index if size[c] >= min_cells_per_class)
    too_small = sorted(c for c in size.index if size[c] < min_cells_per_class)
    label = label.where(label.isin(classes), EXCLUDED)
    if len(classes) < 2:
        raise InputError(f"At least two classes with >= {min_cells_per_class} labeled cells are needed.")
    # every cell is predicted in its donor's fold, so a missing donor (or condition) would become a donor "nan"
    for key in (donor_key, condition_key):
        if key and obs[key].isna().any():
            raise InputError(f"{int(obs[key].isna().sum())} cells have no value in obs[{key!r}]; "
                             "fill it or remove those cells (for example with subset_key).")
    weight = None
    if sampling_weight_key:
        weight = obs[sampling_weight_key].astype(float).to_numpy()
        if not np.isfinite(weight).all() or (weight < 0).any():
            raise InputError(f"obs[{sampling_weight_key!r}] must be finite and non-negative for every cell.")
    donors = obs[donor_key].astype(str)
    if donors.nunique() < MIN_DONORS:
        raise InputError(
            f"{donors.nunique()} donors found; the held-out-donor folds need at least {MIN_DONORS} "
            "(test, temperature, threshold and development donors are disjoint)."
        )

    parents = {c: c for c in classes}
    if parent_by_class:
        missing = [c for c in classes if c not in parent_by_class]
        if missing:
            raise InputError(f"parent_by_class has no parent for {missing}.")
        parents = {c: str(parent_by_class[c]) for c in classes}
    if len(set(parents.values())) < 2:
        raise InputError("The hierarchical release needs at least two parent groups.")
    present = set(genes)
    programs = {}
    for k, v in (marker_programs or {}).items():
        members = v.split() if isinstance(v, str) else list(v)
        kept = [g for g in members if g in present]
        if kept:
            programs[str(k)] = " ".join(kept)
    if programs and not set(programs) & set(classes):
        warnings.warn("No marker program is named after a class, so the marker review flag stays off; the genes "
                      "still enter the marker-first gene panel. "
                      f"Programs: {sorted(programs)[:10]}; classes: {classes[:10]}.",
                      stacklevel=2)

    frame = pd.DataFrame(
        {
            "reference_label": pd.Categorical(label.to_numpy()),
            "observed_label": pd.Categorical(label.to_numpy()),
            "donor_id": donors.to_numpy(),
            "condition": obs[condition_key].astype(str).to_numpy() if condition_key else "all",
            "sampling_weight": weight if weight is not None else 1.0,
        },
        index=pd.Index(adata.obs_names.astype(str)),
    )
    for column in keep_obs:
        frame[column] = obs[column].to_numpy()
    dataset = ad.AnnData(X=counts, obs=frame, var=pd.DataFrame(index=genes))
    out.mkdir(parents=True, exist_ok=True)
    counts_path = out / "counts.h5ad"
    dataset.write_h5ad(counts_path, compression="gzip")
    contract = {
        "schema": SCHEMA,
        "authority": "reference_labels_as_targets",
        "species": species,
        "target_mode": "reference",
        "dataset": name,
        "counts_path": counts_path.name,
        "counts_sha256": digest(counts_path),
        "classes": classes,
        "parent_by_class": parents,
        "marker_programs": programs,
        "n_cells": int(dataset.n_obs),
        "n_genes": int(dataset.n_vars),
        "n_units": int(donors.nunique()),
        "excluded_label": EXCLUDED,
        "classes_below_min_cells": too_small,
        "label_source": {"label_key": label_key, "donor_key": donor_key, "layer": layer, "use_raw": use_raw,
                         "min_cells_per_class": min_cells_per_class, "drop_genes_regex": drop_genes_regex,
                         "subset": {subset_key: sorted(map(str, subset_values))} if subset_key else None,
                         "rename_labels": dict(rename_labels or {})},
    }
    path = out / "dataset_contract.json"
    path.write_text(json.dumps(contract, indent=1) + "\n")
    return path


def _warn_unmatched(option, keys, labels, verb):
    """Warn that keys of an option match no label (e.g. a key "0" against float labels "0.0")."""
    if keys:
        known = sorted({str(x) for x in labels} - {EXCLUDED})
        warnings.warn(f"{option} {list(keys)} match no label, so they {verb} nothing; the labels are "
                      f"{some_names(known)}.", stacklevel=3)


def read_mapping(path):
    """Read a JSON mapping (class to parent, or program to genes); None passes through."""
    if path is None:
        return None
    if not Path(path).is_file():
        raise MissingInputError(f"{path}: no such file")
    try:
        mapping = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise InputError(f"{path}: not valid JSON ({error})") from None
    if not isinstance(mapping, dict):
        raise InputError(f"{path}: expected a JSON object (a mapping), not {type(mapping).__name__}")
    return mapping


def hide_labels(contract_path, output_dir, fraction: float, *, seed: int = 0) -> Path:
    """Write a copy of a prepared dataset in which only fraction of the labeled cells keep their label.

    Within each donor x class group, max(1, round(fraction * n)) cells keep their label; the rest get
    obs.anchor = False and observed_label = the excluded label (reference_label keeps the truth for
    scoring). Plain training ignores the unlabeled cells; rarebit train --semi-supervised can use them.
    A dataset that already has hidden labels is refused: hide labels from the original dataset.
    """
    import anndata as ad

    if not 0 < fraction < 1:
        raise InputError("fraction must be strictly between 0 and 1.")
    contract = json.loads(Path(contract_path).read_text())
    # hiding again would mark the cells hidden before as anchors that have no label
    hidden_before = f"{contract_path} already has hidden labels; hide labels from the original dataset instead."
    if (contract.get("variant") or {}).get("label_fraction") is not None:
        raise InputError(hidden_before)
    src = Path(contract["counts_path"])
    if not src.is_absolute():
        src = Path(contract_path).parent / src
    if digest(src) != contract["counts_sha256"]:
        raise MismatchError("Dataset checksum mismatch.")
    a = ad.read_h5ad(src)
    obs = a.obs
    if "anchor" in obs and not obs.anchor.astype(bool).all():
        raise InputError(hidden_before)
    observed = obs.observed_label.astype(str).to_numpy()
    labeled = np.isin(observed, contract["classes"])
    rng = np.random.default_rng(seed)
    keep = np.zeros(a.n_obs, bool)
    groups = pd.Series(np.arange(a.n_obs))[labeled].groupby(
        [obs.donor_id.astype(str).to_numpy()[labeled], observed[labeled]])
    for _, members in groups:
        idx = members.to_numpy()
        keep[rng.choice(idx, size=max(1, int(round(fraction * len(idx)))), replace=False)] = True
    hidden = labeled & ~keep
    obs = obs.copy()
    obs["anchor"] = ~hidden
    label = obs.observed_label.astype(str).where(~hidden, contract.get("excluded_label", EXCLUDED))
    obs["observed_label"] = pd.Categorical(label.to_numpy())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts_path = out / "counts.h5ad"
    ad.AnnData(X=a.X, obs=obs, var=a.var).write_h5ad(counts_path, compression="gzip")
    contract = dict(contract, counts_path=counts_path.name, counts_sha256=digest(counts_path),
                    variant=dict(contract.get("variant") or {}, label_fraction=fraction, label_seed=seed,
                                 labeled_cells=int(keep.sum()), unlabeled_cells=int(hidden.sum()),
                                 source_counts_sha256=contract["counts_sha256"]))
    path = out / "dataset_contract.json"
    path.write_text(json.dumps(contract, indent=1) + "\n")
    return path
