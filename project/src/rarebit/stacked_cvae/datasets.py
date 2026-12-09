"""Verified count loader for dataset contracts."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from rarebit.errors import InputError, MismatchError, MissingInputError
from rarebit.nb_cvae import (
    build_class_registry,
)
from rarebit.provenance import stable_hash
from rarebit.stacked_cvae.artifacts import digest

# what a dataset contract defines besides the counts; a run records their hash as contract_hash
CONTRACT_KEYS = ("classes", "parent_by_class", "marker_programs")


class Dataset(dict):
    """A loaded dataset (load_benchmark): a dict whose keys can also be read and set as attributes (data.y is
    data["y"]). Setting an unlisted key is an error (it catches misspellings). Copies ({**data}, data.copy()) are
    plain dicts.

    Per cell, one entry per row of counts:
    counts: raw counts, cells by genes (scipy CSR matrix, float32)
    cells, donors, condition: cell barcode, donor and condition
    donor_ids: donors as integer codes (in sorted donor-name order)
    truth: the reference label (obs reference_label)
    y: the observed training label as a class index (0 for a label outside the trained classes)
    fit_eligible: cells that may be fitted and calibrated (a trained class, not the withheld one, of the training
        condition)
    readout_eligible: fit_eligible cells that may also enter stack readouts and calibration (obs readout_eligible)
    anchor_weight: each cell's weight in the classification loss of the CVAE members (obs anchor_weight; 1 when
        absent); the encoder member (mlp_plain) and the MLP members of rarebit members ignore it
    unlabeled, anchor: cells whose label is hidden (obs anchor False), and the others
    candidates: per cell, the classes it may belong to (its label; every class when unlabeled)
    sampling_weight: obs sampling_weight
    ledger: a table of the cells (barcode, donor, labels, condition, sampling weight) kept for records

    Per gene: genes (names) and current (genes the members may use; all of them when loaded).

    For the dataset: contract (the dataset contract), registry (classes, their indices and parent groups),
    marker_programs (from the contract), graph_sparse_fallback (members build their class graph from parent groups
    when a class has fewer than two training donors), and fit_eligibility_policy (what limits fit_eligible; the run
    options below add to it).

    Run options, set by the commands after loading: noise_calibration (--noise-aware-calibration), fold_exclude
    (per outer fold, the development cells excluded by --fold-exclusions), semi_supervised (--semi-supervised) and
    forbidden_genes (genes the members never use; not set by any command).
    """

    __slots__ = ()
    counts: sparse.csr_matrix
    cells: np.ndarray
    donors: np.ndarray
    condition: np.ndarray
    donor_ids: np.ndarray
    truth: np.ndarray
    y: np.ndarray
    fit_eligible: np.ndarray
    readout_eligible: np.ndarray
    anchor_weight: np.ndarray
    unlabeled: np.ndarray
    anchor: np.ndarray
    candidates: np.ndarray
    sampling_weight: np.ndarray
    ledger: pd.DataFrame
    genes: np.ndarray
    current: np.ndarray
    contract: dict
    registry: object
    marker_programs: dict
    graph_sparse_fallback: bool
    fit_eligibility_policy: dict
    noise_calibration: bool
    fold_exclude: dict
    semi_supervised: bool
    forbidden_genes: list

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        unknown = sorted(set(self) - DATASET_KEYS)
        if unknown:
            raise KeyError(f"unknown dataset keys {unknown}")

    def __setitem__(self, key, value):
        if key not in DATASET_KEYS:
            raise KeyError(f"unknown dataset key {key!r}")
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"dataset has no {key!r}") from None

    def __setattr__(self, key, value):
        self[key] = value

    def __repr__(self):
        cells = len(self["cells"]) if "cells" in self else 0
        return f"Dataset({cells} cells; keys: {', '.join(sorted(self))})"


DATASET_KEYS = frozenset(Dataset.__annotations__)


def load_benchmark(contract_path, *, withheld_class=None, training_condition=None):
    """Load a prepared dataset after checking its counts against the contract: counts, labels, donors, flags."""
    import anndata as ad

    if not Path(contract_path).is_file():
        raise MissingInputError(f"{contract_path}: no such dataset contract")
    contract = json.loads(Path(contract_path).read_text())
    p = Path(contract["counts_path"])
    if not p.is_absolute():
        # relative paths are relative to the contract file, so a dataset folder can move
        p = Path(contract_path).parent / p
    if not p.is_file():
        raise MissingInputError(f"{p}: no such counts file (the counts_path of {contract_path})")
    if digest(p) != contract["counts_sha256"]:
        raise MismatchError("Dataset checksum mismatch.")
    a = ad.read_h5ad(p)
    obs = a.obs.copy()
    counts = sparse.csr_matrix(a.X, dtype=np.float32)
    genes = np.asarray(a.var_names, str)
    if not obs.index.is_unique or len(set(genes)) != len(genes):
        raise InputError("Ambiguous count axes.")
    if (
        not np.isfinite(counts.data).all()
        or (counts.data < 0).any()
        or not np.allclose(counts.data, np.rint(counts.data), rtol=0, atol=1e-5)
    ):
        raise InputError("Counts invalid.")
    classes = [c for c in contract["classes"] if c != withheld_class]
    registry = build_class_registry(
        classes,
        target_variable="observed_label",
        parent_by_class={c: contract["parent_by_class"][c] for c in classes},
    )
    mapping = registry.class_to_index
    truth = obs.reference_label.astype(str).to_numpy()
    observed = obs.observed_label.astype(str).to_numpy()
    y = np.array([mapping.get(v, 0) for v in observed])
    eligible = np.isin(observed, classes) & np.isin(truth, classes)   # drops the withheld class by label and truth
    if training_condition:
        eligible &= obs.condition.astype(str).to_numpy() == training_condition
    # Optional per-cell flag restricting readout, temperature and threshold fitting
    # to a cleaner subset (for example marker-derived anchors with a high margin). Member
    # optimization still uses every fit-eligible cell. Defaults to fit eligibility.
    readout_eligible = eligible.copy()
    if "readout_eligible" in obs:
        readout_eligible &= obs.readout_eligible.astype(bool).to_numpy()
    # Optional per-cell confidence weight for the anchor (identity) loss; defaults to 1.
    anchor_weight = np.ones(len(obs), dtype=np.float32)
    if "anchor_weight" in obs:
        anchor_weight = obs.anchor_weight.astype(float).to_numpy().astype(np.float32)
        if not np.isfinite(anchor_weight).all() or (anchor_weight < 0).any():
            raise InputError("anchor_weight must be finite and non-negative.")
    # Optional unlabeled cells: obs.anchor False marks a cell whose label is not used. Such cells are never
    # fit-eligible (no readout, calibration, selection or checkpoint role); with ``rarebit train --semi-supervised``,
    # members trained with supervision_mode="partial_elbo" also optimize on them through the likelihood and the
    # class-mixture prior, never through a label.
    unlabeled = np.zeros(len(obs), bool)
    if "anchor" in obs:
        unlabeled = ~obs.anchor.astype(bool).to_numpy()
        if np.isin(observed[unlabeled], contract["classes"]).any():
            raise InputError("Unlabeled cells (anchor False) must not carry a class in observed_label.")
        if withheld_class is not None:
            unlabeled &= truth != withheld_class
        if training_condition:
            unlabeled &= obs.condition.astype(str).to_numpy() == training_condition
    cells = np.asarray(obs.index, str)
    donors = obs.donor_id.astype(str).to_numpy()
    ledger = pd.DataFrame(
        dict(
            cell_barcode=cells,
            donor_id=donors,
            generalized_label=observed,
            reference_label=truth,
            condition=obs.condition.astype(str).to_numpy(),
            anchor_role="trusted_anchor",
            sampling_weight=obs.sampling_weight.astype(float).to_numpy(),
        )
    )
    return Dataset(
        counts=counts,
        genes=genes,
        current=np.ones(len(genes), bool),
        cells=cells,
        ledger=ledger,
        registry=registry,
        y=y,
        truth=truth,
        donors=donors,
        donor_ids=pd.Categorical(donors).codes.astype(np.int64),
        anchor=~unlabeled,
        candidates=np.eye(len(classes), dtype=bool)[y] | unlabeled[:, None],
        unlabeled=unlabeled,
        fit_eligible=eligible,
        readout_eligible=readout_eligible,
        anchor_weight=anchor_weight,
        fit_eligibility_policy=dict(
            withheld_class=withheld_class, training_condition=training_condition,
            readout_restricted=bool("readout_eligible" in obs),
            confidence_weighted=bool("anchor_weight" in obs),
            **({"unlabeled_cells": int(unlabeled.sum())} if "anchor" in obs else {}),
        ),
        marker_programs=contract["marker_programs"],
        graph_sparse_fallback=True,
        contract=contract,
        condition=obs.condition.astype(str).to_numpy(),
        sampling_weight=obs.sampling_weight.astype(float).to_numpy(),
    )


def contract_hash(contract):
    """The hash of a dataset contract's classes, parent groups and marker programs (CONTRACT_KEYS), which are not in
    counts.h5ad: rarebit train records it as contract_hash, and fits made under another contract are not reused."""
    return stable_hash({k: contract.get(k) for k in CONTRACT_KEYS})


def check_exclusion_folds(payload, roles, path, *, trained=None):
    """MismatchError when a fold of a rarebit clean file is not one of roles (a run's outer folds) or names other
    test donors than the run's fold of that name: the file was made for another fold layout. With trained (the folds
    a run trains), the file must also list each of them, or those folds would train without their exclusions."""
    known = {role["outer"]: role for role in roles}
    for outer, rec in payload["folds"].items():
        role = known.get(outer)
        if role is None:
            raise MismatchError(f"fold exclusions {path}: {outer} is not an outer fold of the run, which has "
                                f"{len(known)}; the file was made for another fold layout")
        if "test" in rec and sorted(map(str, rec["test"])) != sorted(map(str, role["test"])):
            raise MismatchError(f"fold exclusions {path}: {outer} was made with test donors {list(rec['test'])}, but "
                                f"the run's {outer} tests {list(role['test'])}; the file was made for another fold "
                                "layout")
    missing = [role["outer"] for role in trained or [] if role["outer"] not in payload["folds"]]
    if missing:
        raise MismatchError(f"fold exclusions {path}: no entry for the folds {missing} of the run, which would train "
                            "without exclusions; make the file with rarebit clean on runs that finished every fold "
                            "this run trains")


def load_fold_exclusions(path, data, *, roles=None, trained=None):
    """Per outer fold, a mask of the cells a rarebit clean file excludes from that fold's fits and readouts. A cell
    that is not in data is an InputError; roles and trained as in check_exclusion_folds."""
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text())
    if roles is not None:
        check_exclusion_folds(payload, roles, path, trained=trained)
    where = {c: i for i, c in enumerate(data["cells"])}
    masks = {}
    for outer, rec in payload["folds"].items():
        unknown = [c for c in rec["excluded"] if c not in where]
        if unknown:
            shown = ", ".join(map(repr, unknown[:5])) + (", ..." if len(unknown) > 5 else "")
            raise InputError(f"fold exclusions {path}: {outer} excludes {len(unknown)} cell(s) that are not in the "
                             f"dataset ({shown}); the file was made for another dataset")
        m = np.zeros(len(data["cells"]), bool)
        m[[where[c] for c in rec["excluded"]]] = True
        masks[outer] = m
    return masks


def run_settings(run):
    """A training run's settings (its run_contract.json), or an empty dict for a folder without one."""
    path = Path(run) / "run_contract.json"
    return json.loads(path.read_text()) if path.exists() else {}


def check_fold_names(folds, roles, run):
    """Refuse fold names (folds; None for every fold) that are not outer folds of a run (roles, from its
    donor_roles.json)."""
    names = [role["outer"] for role in roles]
    unknown = sorted(set(folds or ()) - set(names))
    if unknown:
        raise InputError(f"folds (--folds) {unknown} are not outer folds of {run}; its folds are {names}")


def check_run_contract(contract, run, settings=None):
    """MismatchError when a run was trained with another dataset contract than contract (a loaded contract, as in
    data["contract"]): the run's recorded source_sha256 must be the contract's counts_sha256, and its recorded
    contract_hash the contract's (contract_hash). A value the run does not record is not compared. settings: the
    run's run_settings, read when not given."""
    settings = run_settings(run) if settings is None else settings
    differ = []
    if settings.get("source_sha256") not in (None, contract.get("counts_sha256")):
        differ.append("counts or cell labels")  # both are in counts.h5ad
    if settings.get("contract_hash") not in (None, contract_hash(contract)):
        differ.append("classes, parent groups or marker programs")
    if differ:
        trained = settings.get("dataset_contract")
        raise MismatchError(f"{run}: trained with another dataset contract (the {' and the '.join(differ)} differ "
                            f"from this one's); use the contract it was trained with"
                            f"{f' ({trained})' if trained else ''}, or train new runs with this one")


def load_run_data(contract, run, *, training_condition=None):
    """The dataset as a run was trained on it: the run's withheld class and training condition (a given
    training_condition takes precedence), with the run's per-fold exclusions in data["fold_exclude"].

    The contract and the exclusion file (by its recorded sha256) must be those the run was trained with, and the file
    must match its folds."""
    settings = run_settings(run)
    if training_condition is None:
        training_condition = settings.get("training_condition")
    data = load_benchmark(contract, withheld_class=settings.get("withheld_class"),
                          training_condition=training_condition)
    check_run_contract(data["contract"], run, settings)
    path, roles = settings.get("fold_exclusions"), None
    if path is not None:
        recorded = settings.get("fold_exclusions_file_sha256")  # runs trained before it was recorded lack it
        if recorded is not None:
            if not Path(path).is_file():
                raise MissingInputError(f"{run}: the fold exclusions it was trained with, {path}, are missing")
            if digest(path) != recorded:
                raise MismatchError(f"{run}: the fold exclusions it was trained with, {path}, have changed since "
                                    "(their sha256 differs); restore that file, or train a new run with this one")
        roles_path = Path(run) / "donor_roles.json"
        if roles_path.is_file():
            roles = json.loads(roles_path.read_text())["outer_folds"]
    data["fold_exclude"] = load_fold_exclusions(path, data, roles=roles)
    return data


def fold_fit_eligible(data, outer):
    """The cells that may be fitted in one outer fold: fit-eligible and not excluded for that fold."""
    excluded = data.get("fold_exclude", {}).get(outer)
    return data["fit_eligible"] if excluded is None else data["fit_eligible"] & ~excluded


def full_rows(values, rows, n):
    """values (one row per entry of rows) placed in an array of n rows; the other rows are NaN."""
    out = np.full((n, values.shape[1]), np.nan)
    out[rows] = values
    return out
