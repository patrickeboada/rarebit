"""Donor folds: the roles, the labeled cells each role needs, and held-out donors that cannot change a fit."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from rarebit import InputError, MismatchError
from rarebit.stacked_cvae.splits import grouped_roles

from conftest import TRAIN_ARGS


# Donor roles: disjoint and covering every donor, a fixed function of the donor names, sample names, too few donors.


DONORS = [f"donor_{i:02d}" for i in range(1, 14)]


def test_roles_are_disjoint_and_cover_every_donor():
    roles = grouped_roles(DONORS)
    folds = roles["outer_folds"]
    assert len(folds) == 13
    assert sorted(d for f in folds for d in f["test"]) == DONORS  # each donor is held out exactly once
    for f in folds:
        groups = [set(f[k]) for k in ["test", "temperature", "threshold", "development"]]
        assert set.union(*groups) == set(DONORS)
        assert sum(map(len, groups)) == len(DONORS)
        assert sorted(d for inner in f["inner"] for d in inner["assess"]) == sorted(f["development"])
        assert set(f["final_optimize"]) | set(f["final_checkpoint"]) == set(f["development"])


def test_folds_are_a_fixed_function_of_donor_names():
    # Folds come from sha256 of the donor names (seed 20260906), not from the data or the random state.
    roles = grouped_roles(list(reversed(DONORS)))
    assert [f["test"][0] for f in roles["outer_folds"]] == [
        "donor_04", "donor_08", "donor_11", "donor_02", "donor_12", "donor_01", "donor_10",
        "donor_07", "donor_06", "donor_03", "donor_09", "donor_05", "donor_13"]
    assert roles["outer_folds"][0]["temperature"] == ["donor_05", "donor_10"]
    assert roles["role_hash"] == "32c2133af4ef8bf4c1c0566551fa2b5c9564eed7f20787069f072324fb31d83c"


def test_fold_order_with_sample_names():
    # A second fixed fold order, on 13 sample names in three groups.
    samples = [f"{group}_{i}" for group, n in [("site-a", 4), ("site-b", 4), ("site-c", 5)] for i in range(1, n + 1)]
    assert [f["test"][0] for f in grouped_roles(samples)["outer_folds"]] == [
        "site-b_4", "site-a_1", "site-c_5", "site-c_4", "site-a_4", "site-b_1", "site-a_2", "site-c_1",
        "site-b_2", "site-b_3", "site-c_2", "site-c_3", "site-a_3"]


def test_too_few_donors():
    with pytest.raises(ValueError):
        grouped_roles(DONORS[:7])


# The cells of each fold's roles: a role that fits a temperature, thresholds or a checkpoint needs 12 labeled cells, a
# fold-exclusions file must cover every fold the run trains, and --semi-supervised demotes only cells that could be
# fitted (CPU, seconds).


class Stop(Exception):
    pass


def stop(*args, **kwargs):
    raise Stop


def exclusions(path, folds):
    """A fold-exclusion file as rarebit clean writes it (the fields the run reads)."""
    path.write_text(json.dumps({"folds": folds, "excluded_sha256": "x"}))
    return path


def first_fold(contract):
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import grouped_roles

    data = load_benchmark(contract)
    return data, grouped_roles(data["donors"])["outer_folds"]


def prepare(adata, out, **kwargs):
    from rarebit.prepare import prepare_dataset

    return prepare_dataset(adata, out, label_key="cell_type", donor_key="donor",
                           parent_by_class=adata.uns["toy_parents"], marker_programs=adata.uns["toy_markers"], **kwargs)


@pytest.mark.parametrize("role", ["temperature", "final_checkpoint"])
def test_a_role_with_fewer_than_12_labeled_cells_is_refused(toy_adata, tmp_path, monkeypatch, role):
    from rarebit import harness
    from rarebit.stacked_cvae.splits import grouped_roles

    monkeypatch.setattr(harness, "run_fold", stop)
    donors = toy_adata.obs["donor"].astype(str)
    donor = grouped_roles(donors)["outer_folds"][0][role][0]
    keep = ~donors.eq(donor).to_numpy()
    keep[np.flatnonzero(donors.eq(donor).to_numpy() & toy_adata.obs["cell_type"].notna().to_numpy())[:11]] = True
    contract = prepare(toy_adata[keep].copy(), tmp_path / "data")
    run = tmp_path / "run"
    with pytest.raises(InputError, match=rf"fold_00: 11 labeled training cells for the {role.replace('_', ' ')} donors "
                                         rf"\['{donor}'\] \(it needs at least 12\).*leave donors with fewer labeled"):
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(run)] + TRAIN_ARGS)
    assert not run.exists()


def test_exclusions_that_leave_a_role_under_12_cells_are_refused(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)
    data, roles = first_fold(toy_contract)
    role = roles[0]
    checkpoint = np.flatnonzero(np.isin(data["donors"], role["final_checkpoint"]) & data["fit_eligible"])
    path = exclusions(tmp_path / "most.json", {"fold_00": {"test": role["test"],
                                                          "excluded": data["cells"][checkpoint[5:]].tolist()}})
    run = tmp_path / "run"
    with pytest.raises(InputError, match=r"fold_00: its --fold-exclusions leave 5 labeled training cells for the final "
                                         r"checkpoint donors .*\(it needs at least 12\).*at least 12 in its "
                                         r"temperature, threshold and checkpoint roles"):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions",
                      str(path)] + TRAIN_ARGS)
    assert not run.exists()


def test_fold_exclusions_must_cover_every_fold_the_run_trains(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)
    data, roles = first_fold(toy_contract)
    dev = np.flatnonzero(np.isin(data["donors"], roles[0]["development"]) & data["fit_eligible"])
    path = exclusions(tmp_path / "first_fold.json", {"fold_00": {"test": roles[0]["test"],
                                                                "excluded": data["cells"][dev[:5]].tolist()}})
    run = tmp_path / "full"
    missing = [role["outer"] for role in roles[1:]]
    with pytest.raises(MismatchError, match=re.escape(f"no entry for the folds {missing} of the run")):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions",
                      str(path)] + [a for a in TRAIN_ARGS if a != "--smoke"])
    assert not run.exists()
    with pytest.raises(Stop):  # a --smoke run trains the first fold only
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path / "smoke"),
                      "--fold-exclusions", str(path)] + TRAIN_ARGS)


def test_semi_supervised_demotes_only_cells_that_could_be_fitted(toy_adata, tmp_path):
    """An excluded cell of the withheld class or of another condition than the training condition stays out of
    training under --semi-supervised: only fit-eligible excluded cells become unlabeled."""
    from rarebit.harness import open_fold
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import grouped_roles

    a = toy_adata.copy()
    a.obs["stim"] = np.where(np.arange(a.n_obs) % 2, "A", "B")
    data = load_benchmark(prepare(a, tmp_path / "data", condition_key="stim"), withheld_class="TypeD",
                          training_condition="A")
    role = grouped_roles(data["donors"])["outer_folds"][0]
    excluded = np.isin(data["donors"], role["development"]) & (np.arange(len(data["cells"])) % 3 == 0)
    assert (excluded & (data["truth"] == "TypeD")).any() and (excluded & (data["condition"] == "B")).any()
    data.update(fold_exclude={"fold_00": excluded}, semi_supervised=True)
    fold = open_fold(data, argparse.Namespace(output_dir=tmp_path / "run", test_condition=None), role, None)
    demoted = excluded & data["fit_eligible"]
    assert demoted.any() and not data["unlabeled"].any()
    np.testing.assert_array_equal(fold.data["unlabeled"], demoted)
    np.testing.assert_array_equal(fold.data["anchor"], ~demoted)
    np.testing.assert_array_equal(fold.data["candidates"], data["candidates"] | demoted[:, None])


# Held-out donors cannot change a fit.
# Every cell is meant to be scored by models that never saw its donor. These tests check the property behind that
# directly: changing the labels and counts of donors a fit does not use must leave the fit identical, bit for bit.
# - One member fit (fit_member), for each family rarebit train fits. A control checks that changing a training donor's
# counts does change the fit, so the test can fail. - One outer fold of rarebit train and rarebit members: changing the
# fold's test, temperature and threshold donors leaves every member (the CVAEs, the encoder and the four MLPs), its gene
# panel, the stack readouts and the baselines identical, and the members' predictions identical on every other donor's
# cells.
# Ported from the held-out label and count mutation test of the original stacked-CVAE code (see PROVENANCE.md), which
# covered the CVAE and encoder members; the MLP members and the end-to-end fold are new here.


def _assert_equal(a, b, where):
    """a and b are equal, recursively through dicts, lists, arrays and tensors; NaN equals NaN."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), where
        for k in a:
            _assert_equal(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_equal(x, y, f"{where}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, where
        assert torch.equal(a, b) or (a.is_floating_point() and torch.equal(a.isnan(), b.isnan())
                                     and torch.equal(a.nan_to_num(), b.nan_to_num())), \
            f"{where}: max difference {float((a.double() - b.double()).abs().max())}"
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=where)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _same_state(a, b):
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------ one member fit
def _with_a_rare_group(data, donor, cls, keep=5):
    """data with only keep fit-eligible cells of class cls in donor: a donor-class group under the group-size floor of
    12, so the fits also run their rare-group code (the former member's retained rare supervision, the sampler's
    floor)."""
    rows = np.flatnonzero((data["donors"] == donor) & (data["y"] == cls) & data["fit_eligible"])
    eligible = data["fit_eligible"].copy()
    eligible[rows[keep:]] = False
    return type(data)(data, fit_eligible=eligible)


def _change_donors(data, donors, *, labels=True):
    """A copy of data in which every count of the donors' cells is 999 and, with labels, every one of their cells is
    labeled class 0 (label, reference label and candidate classes)."""
    rows = np.isin(data["donors"], donors)
    counts = data["counts"].tolil()
    counts[np.flatnonzero(rows)] = 999
    changed = dict(counts=counts.tocsr())
    if labels:
        y = data["y"].copy()
        y[rows] = 0
        truth = data["truth"].copy()
        truth[rows] = data["registry"].classes[0]
        candidates = data["candidates"].copy()
        candidates[rows] = np.eye(len(data["registry"].classes), dtype=bool)[0]
        changed.update(y=y, truth=truth, candidates=candidates)
    return type(data)(data, **changed)


MEMBER_CASES = {
    "former": ("former", True),
    "former_no_rare_supervision": ("former", False),
    "raw": ("raw", True),
    "restricted": ("restricted", True),
    "encoder": ("encoder", True),
}


@pytest.mark.parametrize("case", list(MEMBER_CASES))
def test_held_out_donors_cannot_change_a_member_fit(toy_contract, tmp_path, case):
    from rarebit import harness
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.options import TrainingOptions
    from rarebit.stacked_cvae.training import fit_member

    family, retain = MEMBER_CASES[case]
    torch.set_num_threads(int(os.environ.get("RAREBIT_TORCH_THREADS", "2")))
    data = load_benchmark(toy_contract)
    donors = sorted(set(data["donors"]))
    optimize, checkpoint, evaluate, held_out = donors[:2], donors[2:3], donors[:1], donors[3:]
    data = _with_a_rare_group(data, optimize[1], cls=len(data["registry"].classes) - 1)
    # the member's configuration as rarebit train builds it, with the command's defaults
    args = harness.build_parser().parse_args(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path)]
                                             + ([] if retain else ["--no-retain-rare-supervision"]))

    def fit(d, name):
        options = TrainingOptions(output_dir=tmp_path / name, source_sha256="toy", code_hash="isolation_test",
                                  device="cpu", epochs=3, batch_size=64, gene_budget=100)
        cfg = harness.member_config(family, 31, args, options)
        result = fit_member(d, options, "fold_00", family, cfg, optimize, checkpoint, evaluate,
                            tmp_path / name / "fit")
        payload = torch.load(tmp_path / name / "fit" / "checkpoint.pt", map_location="cpu", weights_only=False)
        return result, payload

    a, pa = fit(data, "original")
    b, pb = fit(_change_donors(data, held_out), "held_out_changed")
    _assert_equal(pa["state_dict"], pb["state_dict"], "state_dict")
    _assert_equal(pa["gene_positions"], pb["gene_positions"], "gene_positions")
    _assert_equal(pa["graph"], pb["graph"], "graph")  # the class graph of raw and restricted (None otherwise)
    for key in ("rows", "probability", "latent"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    # control: the same change to a training donor's counts changes the fit
    _, pc = fit(_change_donors(data, optimize[1:], labels=False), "training_donor_changed")
    assert not _same_state(pa["state_dict"], pc["state_dict"])


# ---------------------------------------------------------------------------------- one outer fold, end to end
def _fold_files(fold, patterns=("*/seed_*/*/checkpoint.pt", "*/seed_*/*/weights.pt", "*/seed_*/*/predictions.npz")):
    """The fold's member files by path relative to the fold: CVAE and encoder checkpoints, MLP weights and every
    member's predictions."""
    fold = Path(fold)
    return {str(p.relative_to(fold)): p for pattern in patterns for p in fold.glob(pattern)}


@pytest.fixture(scope="module")
def changed_fold_runs(toy_adata, toy_contract, tmp_path_factory):
    """One outer fold of rarebit train (every family, no --reduced-comparators) and rarebit members, on the toy data
    and on a copy whose fold-0 test, temperature and threshold donors are changed. Returns the fold's role, the
    contracts and the runs (by "original" and "held_out_changed"), and a mask of the cells of the other donors."""
    from rarebit import harness
    from rarebit.mlp_members import train_members
    from rarebit.prepare import prepare_dataset
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import grouped_roles

    root = tmp_path_factory.mktemp("isolation")
    role = grouped_roles(toy_adata.obs["donor"].astype(str).to_numpy())["outer_folds"][0]
    held_out = role["test"] + role["temperature"] + role["threshold"]
    # the held-out donors' cells get the genes' counts in reverse order and the next class's label: very different
    # cells, still plausible ones, so the fold's calibration and diagnostics run on them as usual
    changed = toy_adata.copy()
    rows = changed.obs["donor"].isin(held_out).to_numpy()
    changed.X[rows] = changed.X[rows][:, ::-1]
    classes = sorted(changed.obs["cell_type"].dropna().unique())
    nxt = dict(zip(classes, classes[1:] + classes[:1]))
    changed.obs.loc[rows, "cell_type"] = changed.obs.loc[rows, "cell_type"].map(nxt)
    changed_contract = prepare_dataset(changed, root / "data" / "toy", label_key="cell_type", donor_key="donor",
                                       parent_by_class=changed.uns["toy_parents"],
                                       marker_programs=changed.uns["toy_markers"])

    train_args = ["--device", "cpu", "--epochs", "2", "--gene-budget", "100", "--batch-size", "128", "--no-stress",
                  "--smoke"]
    contracts = {"original": toy_contract, "held_out_changed": changed_contract}
    runs = {}
    for name, contract in contracts.items():
        runs[name] = root / "runs" / name
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(runs[name])] + train_args)
        train_members(contract, runs[name], device="cpu", seeds=(2718,), log=lambda *_: None)
    assert json.loads((runs["original"] / "donor_roles.json").read_text())["outer_folds"][0] == role
    data = load_benchmark(toy_contract)
    np.testing.assert_array_equal(data["cells"], load_benchmark(changed_contract)["cells"])
    return dict(role=role, contracts=contracts, runs=runs, other=~np.isin(data["donors"], held_out))


def _assert_same_predictions(files_a, files_b, other):
    """Every predictions.npz of files_a equals its twin in files_b on the cells of other; returns whether any
    prediction of the remaining (held-out) cells differs."""
    moved = False
    for key in sorted(k for k in files_a if k.endswith("predictions.npz")):
        za, zb = np.load(files_a[key]), np.load(files_b[key])
        assert sorted(za.files) == sorted(zb.files), key
        np.testing.assert_array_equal(za["rows"], zb["rows"], err_msg=key)
        keep = other[za["rows"]]
        for array in set(za.files) - {"rows"}:
            np.testing.assert_array_equal(za[array][keep], zb[array][keep], err_msg=f"{key}:{array}")
            moved |= not np.array_equal(za[array][~keep], zb[array][~keep])
    return moved


@pytest.mark.slow
def test_held_out_donors_cannot_change_any_member_of_their_fold(changed_fold_runs):
    from rarebit.mlp_members import MLP_FAMILIES

    role, runs = changed_fold_runs["role"], changed_fold_runs["runs"]
    fold_a, fold_b = (runs[name] / role["outer"] for name in ("original", "held_out_changed"))
    files_a, files_b = _fold_files(fold_a), _fold_files(fold_b)
    assert sorted(files_a) == sorted(files_b)
    families = {Path(k).parts[0] for k in files_a}
    assert families == {"former", "raw", "restricted", "encoder", *MLP_FAMILIES}
    assert sum(k.endswith("weights.pt") for k in files_a) == len(MLP_FAMILIES)  # the MLPs' final fits

    for key in sorted(files_a):
        if key.endswith("checkpoint.pt"):
            pa, pb = (torch.load(f[key], map_location="cpu", weights_only=False) for f in (files_a, files_b))
            for field in ("state_dict", "gene_positions", "genes", "graph"):
                _assert_equal(pa[field], pb[field], f"{key}:{field}")
        elif key.endswith("weights.pt"):
            _assert_equal(torch.load(files_a[key], weights_only=True), torch.load(files_b[key], weights_only=True),
                          key)
    # the change reached the members' inputs: their predictions for the held-out cells moved
    assert _assert_same_predictions(files_a, files_b, changed_fold_runs["other"])

    # fitted on the development donors (stack weights) and the optimizer donors (baselines) only
    for name in ("stack_readouts.json", "simple_baseline_fit.json"):
        _assert_equal(json.loads((fold_a / name).read_text()), json.loads((fold_b / name).read_text()), name)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8"])
def test_held_out_donors_cannot_change_a_knockout_arm(changed_fold_runs, tmp_path, arm):
    """The knockout arms of the noise ablation (rarebit members --arm Z1 to Z8) keep the donor isolation of the
    members they change."""
    from rarebit.member_variants import ARMS, train_variant

    role, runs, contracts = (changed_fold_runs[k] for k in ("role", "runs", "contracts"))
    folds = {}
    for name in ("original", "held_out_changed"):
        out = tmp_path / name
        train_variant(contracts[name], runs[name], out, arm, seeds=(2718,), folds=[role["outer"]], device="cpu",
                      log=lambda *_: None)
        folds[name] = _fold_files(out / role["outer"], ("*/seed_*/*/predictions.npz",))
    assert sorted(folds["original"]) == sorted(folds["held_out_changed"])
    assert {Path(k).parts[0] for k in folds["original"]} == set(ARMS[arm].families)
    assert len(folds["original"]) == len(ARMS[arm].families) * 4  # three inner fits and the final fit
    assert _assert_same_predictions(folds["original"], folds["held_out_changed"], changed_fold_runs["other"])
