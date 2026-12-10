"""The MLP members (rarebit members): fits, the cells they learn from, resume, saved weights and the opt-in arms."""

import json
import math
import re

import numpy as np
import pandas as pd
import pytest
import torch

from rarebit.errors import InputError, MismatchError

from conftest import TRAIN_ARGS, logged


# Regularized MLP members (e7, e8, gate, e8gate) and their use in the library (CPU, seconds).


@pytest.fixture(scope="module")
def members(smoke_runs, toy_contract, tmp_path_factory):
    from rarebit.mlp_members import train_members

    out = tmp_path_factory.mktemp("members") / "a"
    train_members(toy_contract, smoke_runs["a"], out, families=["e7", "e8gate"], device="cpu", seeds=(1, 2),
                  log=lambda *a: None)
    return out


def test_layout_and_panel(members, smoke_runs):
    roles = json.loads((smoke_runs["a"] / "donor_roles.json").read_text())["outer_folds"]
    role = roles[0]
    assert (members / role["outer"] / "mlp_members_complete.json").exists()
    for fam in ["e7", "e8gate"]:
        for fit in [i["fold"] for i in role["inner"]] + ["final"]:
            done = json.loads((members / role["outer"] / fam / "complete" / f"{fit}.json").read_text())
            enc = np.load(smoke_runs["a"] / role["outer"] / "encoder" / "seed_2718" / fit / "predictions.npz")
            for seed in (1, 2):
                z = np.load(members / role["outer"] / fam / f"seed_{seed}" / fit / "predictions.npz")
                assert np.array_equal(z["rows"], enc["rows"])
                np.testing.assert_allclose(z["probability"].sum(1), 1, atol=1e-5)
            assert done["seeds"] == [1, 2]
    e8 = json.loads((members / role["outer"] / "e8gate" / "complete" / "final.json").read_text())
    assert min(e8["best_epochs"]) >= 5  # e8 recipes cannot stop before epoch 5


def test_members_are_reproducible(members, smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import train_members

    again = tmp_path / "again"
    train_members(toy_contract, smoke_runs["a"], again, families=["e7"], device="cpu", seeds=(1,),
                  log=lambda *a: None)
    a = np.load(members / "fold_00" / "e7" / "seed_1" / "final" / "predictions.npz")["probability"]
    b = np.load(again / "fold_00" / "e7" / "seed_1" / "final" / "predictions.npz")["probability"]
    np.testing.assert_array_equal(a, b)


def test_library_pools_members(members, smoke_runs, toy_contract, tmp_path):
    from rarebit.library import select_library

    full = select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "full",
                          families=["former", "raw", "encoder", "e7", "e8gate"], members={"a": members})
    sel = pd.read_csv(tmp_path / "full" / "selected_members_per_fold.csv")
    assert full.cell_barcode.is_unique and len(full) > 0 and len(sel) >= 1
    trim = select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "trim", families=["e7", "e8gate"],
                          members={"a": members})
    chosen = set().union(*[json.loads(m) for m in pd.read_csv(tmp_path / "trim" / "selected_members_per_fold.csv")
                           .members])
    assert chosen <= {"a:e7", "a:e8gate"} and len(trim) == len(full)


def test_missing_family_is_an_error(smoke_runs, toy_contract, tmp_path):
    from rarebit.library import select_library
    from rarebit.mlp_members import train_members

    with pytest.raises(FileNotFoundError, match="e8"):
        select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "x", families=["raw", "e8"])
    with pytest.raises(ValueError, match="unknown member families"):
        train_members(toy_contract, smoke_runs["a"], tmp_path / "y", families=["e9"], device="cpu")


def test_default_members_live_in_the_run_and_set_the_library_pool(smoke_runs, toy_contract, tmp_path):
    import shutil

    from rarebit.library import DEFAULT_POOL, select_library
    from rarebit.mlp_members import train_members

    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)  # never write into the shared smoke runs
    before = (run / "fold_00" / "fold_complete.json").read_text()
    train_members(toy_contract, run, device="cpu", seeds=(1,), log=lambda *a: None)
    assert (run / "fold_00" / "fold_complete.json").read_text() == before  # the harness marker is untouched
    assert (run / "fold_00" / "mlp_members_complete.json").exists()
    select_library(toy_contract, {"a": run}, tmp_path / "lib")
    assert json.loads((tmp_path / "lib" / "library_pool.json").read_text())["families"] == list(DEFAULT_POOL)
    chosen = set().union(*[json.loads(m) for m in pd.read_csv(tmp_path / "lib" / "selected_members_per_fold.csv")
                           .members])
    assert chosen <= {f"a:{f}" for f in DEFAULT_POOL}
    # without members the default stays the runs' own pool
    select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "plain")
    assert json.loads((tmp_path / "plain" / "library_pool.json").read_text())["families"] == ["former", "raw",
                                                                                              "encoder"]


def test_outer_folds_and_fit_rows(smoke_runs, toy_contract):
    """The fold iterator keeps the trained folds (a --smoke run trains fold_00 only) and a fit's rows follow the
    roles."""
    import torch

    from rarebit.mlp_members import load_fit, outer_folds, run_cells

    run = smoke_runs["a"]
    trained, every = list(outer_folds(run)), list(outer_folds(run, trained=False))
    assert [r["outer"] for r, _ in trained] == ["fold_00"] and len(every) > 1
    assert list(outer_folds(run, folds=["fold_01"])) == []
    assert [r["outer"] for r, _ in outer_folds(run, folds=["fold_01"], trained=False)] == ["fold_01"]
    role, fits = trained[0]
    assert [f[0] for f in fits] == [i["fold"] for i in role["inner"]] + ["final"] and fits[-1][3] is None
    data, donors, _ = run_cells(toy_contract, run)
    final = load_fit(data, run, "fold_00", fits[-1], "cpu")
    assert np.array_equal(final.rows, np.arange(len(data["y"])))
    assert set(donors[final.train]) <= set(role["final_optimize"])
    assert set(donors[final.ckpt]) <= set(role["final_checkpoint"])
    assert final.X.shape == (len(data["y"]), len(final.panel)) and final.X.dtype == torch.float32
    inner = load_fit(data, run, "fold_00", fits[0], "cpu")
    assert set(donors[inner.rows]) == set(role["inner"][0]["assess"])


def test_members_refuse_other_seeds_in_a_finished_folder(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, families=["e7"], device="cpu", seeds=(1,), log=lambda *a: None)
    with pytest.raises(ValueError, match=r"trained with seeds \[1\], not \[1, 2\]"):
        train_members(toy_contract, smoke_runs["a"], out, families=["e7"], device="cpu", seeds=(1, 2),
                      log=lambda *a: None)
    # the same seeds again: nothing to do
    train_members(toy_contract, smoke_runs["a"], out, families=["e7"], device="cpu", seeds=(1,), log=lambda *a: None)


# The cells MLP members and their arms learn from: the run's own fit cells (checked against its encoder fit's record),
# and, in the arms' unsupervised parts (M1, M2, T1, S1), never a cell of the withheld class or outside the training
# condition among the cells of the fit's own side (CPU, seconds).


ONE_CPU = dict(families=["e7"], seeds=(1,), folds=["fold_00"], device="cpu", log=lambda *a: None)


@pytest.fixture(scope="module")
def runs(toy_adata, toy_contract, tmp_path_factory):
    """Smoke runs trained with --withheld-class TypeD, and with --training-condition A --test-condition B on a copy of
    the toy data whose every donor has cells of both conditions."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    root = tmp_path_factory.mktemp("member_cells")
    a = toy_adata.copy()
    a.obs["stim"] = np.where(np.arange(a.n_obs) % 2 == 0, "A", "B")
    two = prepare_dataset(a, root / "two", label_key="cell_type", donor_key="donor", condition_key="stim",
                          parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    out = {}
    for name, contract, extra in [("withheld", toy_contract, ["--withheld-class", "TypeD"]),
                                  ("condition", two, ["--training-condition", "A", "--test-condition", "B"])]:
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(root / name)] + TRAIN_ARGS + extra)
        out[name] = (contract, root / name)
    return out


def _fit_cells(contract, run, fit=0):
    from rarebit.mlp_members import load_fit, outer_folds, run_cells

    data, donors, _ = run_cells(contract, run)
    role, fits = next(outer_folds(run))
    return data, donors, role, fits[fit], load_fit(data, run, role["outer"], fits[fit], "cpu")


# ------------------------------------------------------------------------------------------- the run's own cells
def test_member_cells_match_the_runs_own_fits(runs, smoke_runs, toy_contract):
    from rarebit.mlp_members import load_fit, outer_folds, run_cells
    from rarebit.provenance import stable_hash

    for contract, run in [(toy_contract, smoke_runs["a"])] + list(runs.values()):
        data, _, _ = run_cells(contract, run)
        role, fits = next(outer_folds(run))
        for spec in fits:
            m = load_fit(data, run, role["outer"], spec, "cpu")
            folder = run / role["outer"] / "encoder" / "seed_2718" / spec[0]
            record = json.loads((folder / "complete.json").read_text())["fit_record"]
            assert stable_hash(data["cells"][m.train].tolist()) == record["optimization_cell_hash"]
            assert stable_hash(data["cells"][m.ckpt].tolist()) == record["checkpoint_cell_hash"]


def test_members_refuse_cells_the_run_did_not_fit(toy_contract, tmp_path):
    """The run's --fold-exclusions file rewritten after training, or another --training-condition than the run's."""
    from rarebit import harness
    from rarebit.mlp_members import train_members
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import grouped_roles

    data = load_benchmark(toy_contract)
    flags, run = tmp_path / "flags.json", tmp_path / "run"

    def exclude(cells):
        flags.write_text(json.dumps(dict(schema="rarebit.fold_exclusions.v1", folds={"fold_00": dict(excluded=cells)})))

    role = grouped_roles(data["donors"])["outer_folds"][0]
    development = np.flatnonzero(data["fit_eligible"] & np.isin(data["donors"], role["development"]))
    exclude(data["cells"][development[::9]].tolist())
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions", str(flags)]
                 + TRAIN_ARGS)
    train_members(toy_contract, run, tmp_path / "as_trained", **ONE_CPU)
    exclude([])  # rarebit clean rerun to the same path
    with pytest.raises(MismatchError, match="have changed since"):  # the file's checksum, recorded by the run
        train_members(toy_contract, run, tmp_path / "rewritten", **ONE_CPU)
    # a run written before runs recorded that checksum: the members' own cell check still catches the change
    settings = json.loads((run / "run_contract.json").read_text())
    settings.pop("fold_exclusions_file_sha256")
    (run / "run_contract.json").write_text(json.dumps(settings))
    with pytest.raises(MismatchError, match=r"encoder/seed_2718/inner_0: the members would fit other optimization"):
        train_members(toy_contract, run, tmp_path / "rewritten", **ONE_CPU)
    assert not list((tmp_path / "rewritten").rglob("predictions.npz"))
    with pytest.raises(MismatchError, match="--training-condition differs from the run's"):
        train_members(toy_contract, run, tmp_path / "condition", training_condition="other", **ONE_CPU)


# ------------------------------------------------------------------------------- the arms' unsupervised parts
class _Stop(Exception):
    pass


@pytest.fixture
def first_trainer(monkeypatch):
    """train_variant stops at its first VariantTrainer (fold_00, inner_0, e7), which is kept in the list."""
    from rarebit import member_variants

    seen = []

    class Spy(member_variants.VariantTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.append(self)
            raise _Stop

    monkeypatch.setattr(member_variants, "VariantTrainer", Spy)

    def first(contract, run, arm, tmp_path):
        with pytest.raises(_Stop):
            member_variants.train_variant(contract, run, tmp_path / arm, arm, **ONE_CPU)
        return seen.pop()

    return first


def _allowed(name, data):
    """The cells the run lets its members learn from without labels: not of the withheld class TypeD, or of the
    training condition A."""
    return data["truth"] != "TypeD" if name == "withheld" else data["condition"] == "A"


def _fit_side(data, donors, m):
    """Per cell: in a sample (donor and condition) of the fit's training or checkpoint cells."""
    from rarebit.member_variants import sample_codes

    samples = sample_codes(donors, data["condition"])
    return samples, np.isin(samples, samples[np.concatenate([m.train, m.ckpt])])


def test_pretraining_leaves_out_the_withheld_class_and_other_conditions(runs):
    from rarebit.member_variants import pretrain_rows

    for name, (contract, run) in runs.items():
        data, donors, role, spec, m = _fit_cells(contract, run)
        fit_donors = list(spec[1]) + list(spec[2])
        own, allowed = np.isin(donors, fit_donors), _allowed(name, data)
        m1 = pretrain_rows(data, spec[1], spec[2], m.rows, "inductive")
        np.testing.assert_array_equal(m1, np.flatnonzero(own & allowed))
        assert allowed[own].sum() < own.sum()  # something was left out
        # M2 adds the assessed donors' cells as they come
        m2 = pretrain_rows(data, spec[1], spec[2], m.rows, "transductive")
        np.testing.assert_array_equal(m2, np.union1d(m1, m.rows))
        assert not allowed[m.rows].all()


def test_m1_takes_the_runs_own_condition(runs, first_trainer, tmp_path):
    for name, (contract, run) in runs.items():
        data, donors, role, spec, m = _fit_cells(contract, run)
        trainer = first_trainer(contract, run, "M1", tmp_path / name)
        fit_donors = list(spec[1]) + list(spec[2])
        rows = np.asarray(trainer.pre_rows)
        np.testing.assert_array_equal(rows, np.flatnonzero(np.isin(donors, fit_donors) & _allowed(name, data)))


def test_context_pools_and_sample_means_leave_out_the_fit_sides_withheld_cells(runs, first_trainer, tmp_path):
    from rarebit.mlp_members import lognorm

    for name, (contract, run) in runs.items():
        data, donors, role, spec, m = _fit_cells(contract, run)
        samples, fit_side = _fit_side(data, donors, m)
        keep = _allowed(name, data) | ~fit_side
        # a sample is a donor in one condition, so the fit's own samples hold training-condition cells only, and the
        # samples of its donors in another condition are only predicted: they keep every cell
        assert keep.all() if name == "condition" else not keep.all()
        # T1: the pools hold exactly the kept cells of each sample, so no context cell of the fit's own side is
        # withheld or of another condition; the other samples keep every cell
        pools = first_trainer(contract, run, "T1", tmp_path / name).pools
        for s in np.unique(samples):
            pooled = pools.cells[pools.start[s]:pools.start[s] + pools.length[s]].numpy()
            np.testing.assert_array_equal(np.sort(pooled), np.flatnonzero(keep & (samples == s)))
            assert len(pooled) > 0
        torch.manual_seed(0)
        drawn = pools.draw(torch.as_tensor(np.unique(samples[m.train]))).numpy().ravel()
        assert keep[drawn].all()
        # S1: each sample's mean over the kept cells, the reference over the training samples
        shift = first_trainer(contract, run, "S1", tmp_path / name).shift
        U = lognorm(m.X).numpy().astype(np.float64)
        means = np.stack([U[keep & (samples == s)].mean(0) for s in range(samples.max() + 1)])
        expected = means[np.unique(samples[m.train])].mean(0) - means
        np.testing.assert_allclose(shift.numpy(), expected, atol=1e-5)


def test_no_withheld_class_or_condition_keeps_every_cell(smoke_runs, toy_contract, first_trainer, tmp_path):
    """A run trained without either: the arms use every cell, as before."""
    from rarebit.member_variants import Pools, centering_shift, pretrain_rows, sample_codes
    from rarebit.mlp_members import lognorm

    data, donors, role, spec, m = _fit_cells(toy_contract, smoke_runs["a"])
    samples = sample_codes(donors, data["condition"])
    np.testing.assert_array_equal(pretrain_rows(data, spec[1], spec[2], m.rows, "inductive"),
                                  np.flatnonzero(np.isin(donors, list(spec[1]) + list(spec[2]))))
    pools = first_trainer(toy_contract, smoke_runs["a"], "T1", tmp_path).pools
    every = Pools(samples, torch.device("cpu"))
    assert torch.equal(pools.cells, every.cells) and np.array_equal(pools.length, every.length)
    shift = first_trainer(toy_contract, smoke_runs["a"], "S1", tmp_path).shift
    U, codes = lognorm(m.X), torch.as_tensor(samples)
    assert torch.equal(shift, centering_shift(U, codes, int(samples.max()) + 1, m.train))


# A fold's members marker (mlp_members_complete.json) notes the device and threads of its fits: a call that trains
# nothing in the fold leaves it as it is (CPU, seconds).


def _as_if_trained_on_a_gpu(folder):
    """Rewrite every fit record and marker in folder as if the fits had run on a GPU with 8 CPU threads."""
    for path in sorted(folder.rglob("complete/*.json")) + sorted(folder.rglob("mlp_members_complete.json")):
        path.write_text(json.dumps(dict(json.loads(path.read_text()), device="cuda:0", torch_threads=8)))


def test_members_rewrite_a_marker_only_when_the_fold_trained(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import MARKER, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, **ONE_CPU)
    marker = out / "fold_00" / MARKER
    _as_if_trained_on_a_gpu(out)
    before = marker.read_bytes()
    train_members(toy_contract, smoke_runs["a"], out, **ONE_CPU)  # nothing left to train
    assert marker.read_bytes() == before
    marker.unlink()  # a fold without a marker gets one
    train_members(toy_contract, smoke_runs["a"], out, **ONE_CPU)
    assert json.loads(marker.read_text())["device"] == "cpu"
    # a fold that trains a fit again writes its marker again (the records, as of older code, name no device)
    for path in out.rglob("complete/*.json"):
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items()
                                    if k not in ("device", "torch_threads")}))
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), device="cuda:0")))
    (out / "fold_00" / "e7" / "complete" / "final.json").unlink()
    train_members(toy_contract, smoke_runs["a"], out, **ONE_CPU)
    assert json.loads(marker.read_text())["device"] == "cpu"


def test_variants_rewrite_a_marker_only_when_the_fold_trained(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import MARKER

    out = tmp_path / "B0"
    kw = dict(offset_dir=tmp_path / "S2", **ONE_CPU)
    train_variant(toy_contract, smoke_runs["a"], out, "B0", **kw)
    _as_if_trained_on_a_gpu(tmp_path)
    before = {tag: (tmp_path / tag / "fold_00" / MARKER).read_bytes() for tag in ("B0", "S2")}
    train_variant(toy_contract, smoke_runs["a"], out, "B0", **kw)  # nothing left to train
    assert {tag: (tmp_path / tag / "fold_00" / MARKER).read_bytes() for tag in ("B0", "S2")} == before


# Resuming MLP members and their arms: each fit records its device; a resume refuses finished fits of another arm or of
# other seeds, and with a fit left to train, from another device or thread count; unknown arms and numpy seeds (CPU,
# seconds).


ONE = dict(families=["e7"], seeds=(1,), folds=["fold_00"], log=lambda *a: None)


def _records(folder):
    return sorted(folder.rglob("complete/*.json"))


def _files(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_members_record_their_device_and_refuse_another(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import MARKER, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, device=None, **ONE)  # None: auto, the CPU in the tests
    assert len(_records(out)) == 4
    for path in _records(out) + [out / "fold_00" / MARKER]:
        rec = json.loads(path.read_text())
        assert rec["device"] == "cpu" and rec["torch_threads"] == torch.get_num_threads(), path
    # members trained on a GPU, run again on the CPU with nothing left to train (as rarebit run does): no fit changes
    records = {path: json.loads(path.read_text()) for path in _records(out)}
    for path, rec in records.items():
        path.write_text(json.dumps(dict(rec, device="cuda:0")))
    before = _files(out / "fold_00" / "e7")
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert _files(out / "fold_00" / "e7") == before
    # resumed on the CPU with a fit left to train: refused before anything is trained
    final = out / "fold_00" / "e7" / "complete" / "final.json"
    final.unlink()
    with pytest.raises(MismatchError, match=r"inner_0 fit was trained on cuda:0, not cpu; resume with --device cuda:0"):
        train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert not final.exists()
    # records of older code name no device and are not checked
    for path, rec in records.items():
        if path != final:
            path.write_text(json.dumps({k: v for k, v in rec.items() if k not in ("device", "torch_threads")}))
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert json.loads(final.read_text())["device"] == "cpu"


def test_members_refuse_another_thread_count_when_a_fit_is_left(smoke_runs, toy_contract, tmp_path, threads,
                                                                  monkeypatch):
    from rarebit.mlp_members import train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    had = torch.get_num_threads()
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", str(had + 1))
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)  # nothing left to train
    final = out / "fold_00" / "e7" / "complete" / "final.json"
    final.unlink()
    with pytest.raises(MismatchError, match=rf"inner_0 fit was trained with {had} CPU threads, not {had + 1}; resume "
                                            rf"with RAREBIT_TORCH_THREADS={had},"):
        train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert not final.exists()
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", str(had))
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert json.loads(final.read_text())["torch_threads"] == had


def test_variant_records_note_the_device_in_every_folder(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import MARKER

    kw = dict(offset_dir=tmp_path / "S2", rebalance_dirs={"R1": tmp_path / "R1", "R2": tmp_path / "R2"}, device="cpu")
    train_variant(toy_contract, smoke_runs["a"], tmp_path / "B0", "B0", **kw, **ONE)
    for tag in ("B0", "S2", "R1", "R2"):
        assert len(_records(tmp_path / tag)) == 4
        for path in _records(tmp_path / tag) + [tmp_path / tag / "fold_00" / MARKER]:
            rec = json.loads(path.read_text())
            assert rec["device"] == "cpu" and rec["torch_threads"] == torch.get_num_threads(), path
    path = tmp_path / "S2" / "fold_00" / "e7" / "complete" / "inner_1.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), device="cuda:1")))
    before = _files(tmp_path)
    train_variant(toy_contract, smoke_runs["a"], tmp_path / "B0", "B0", **kw, **ONE)  # nothing left to train
    assert _files(tmp_path) == before
    # a fit left to train in B0 is trained into every folder: S2's records are checked too
    (tmp_path / "B0" / "fold_00" / "e7" / "complete" / "final.json").unlink()
    before = _files(tmp_path)
    with pytest.raises(MismatchError, match="S2/fold_00/e7: the inner_1 fit was trained on cuda:1, not cpu"):
        train_variant(toy_contract, smoke_runs["a"], tmp_path / "B0", "B0", **kw, **ONE)
    assert _files(tmp_path) == before


def test_variant_refuses_another_arm_or_other_seeds(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import train_members

    run, b0, s1 = smoke_runs["a"], tmp_path / "B0", tmp_path / "S1"
    train_variant(toy_contract, run, b0, "B0", device="cpu", **ONE)
    before = _files(tmp_path)
    with pytest.raises(MismatchError, match="trained by the default members .*, not arm S1"):
        train_variant(toy_contract, run, b0, "S1", device="cpu", **ONE)
    with pytest.raises(MismatchError, match="trained by the default members .*, not arm S1"):  # one arm per folder
        train_variant(toy_contract, run, b0, "S1", device="cpu", **dict(ONE, families=["e8"]))
    with pytest.raises(MismatchError, match=r"trained with seeds \[1\], not \[2\]"):
        train_variant(toy_contract, run, b0, "B0", device="cpu", **dict(ONE, seeds=(2,)))
    # the offset and rebalance path redoes every family: other seeds are refused before anything is written
    with pytest.raises(MismatchError, match=r"trained with seeds \[1\], not \[2\]"):
        train_variant(toy_contract, run, b0, "B0", offset_dir=tmp_path / "S2", device="cpu",
                      rebalance_dirs={"R1": tmp_path / "R1", "R2": tmp_path / "R2"}, **dict(ONE, seeds=(2,)))
    assert _files(tmp_path) == before and not (tmp_path / "S2").exists()
    # an arm's fits are neither the default members nor another arm's
    train_variant(toy_contract, run, s1, "S1", device="cpu", **ONE)
    with pytest.raises(MismatchError, match="trained by arm S1, not the default members"):
        train_members(toy_contract, run, s1, device="cpu", **ONE)
    with pytest.raises(MismatchError, match="trained by arm S1, not arm M1"):
        train_variant(toy_contract, run, s1, "M1", device="cpu", **ONE)
    # S2, R1 and R2 folders are checked for their own arm
    train_variant(toy_contract, run, tmp_path / "B0b", "B0", offset_dir=tmp_path / "S2b", device="cpu", **ONE)
    with pytest.raises(MismatchError, match="trained by arm S2, not arm R1"):
        train_variant(toy_contract, run, tmp_path / "B0c", "B0", device="cpu",
                      rebalance_dirs={"R1": tmp_path / "S2b", "R2": tmp_path / "R2c"}, **ONE)
    # the same request again: nothing to do
    train_variant(toy_contract, run, s1, "S1", device="cpu", **ONE)
    train_members(toy_contract, run, b0, device="cpu", weights="none", **ONE)  # B0 writes the default members


def test_unknown_arm_is_an_input_error(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant

    with pytest.raises(InputError, match=r"unknown arm 'S3'; choose from \['B0', 'S1'"):
        train_variant(toy_contract, smoke_runs["a"], tmp_path / "x", "S3", device="cpu", **ONE)
    assert not (tmp_path / "x").exists()


def test_numpy_seeds(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import MARKER, train_members

    run = smoke_runs["a"]
    train_members(toy_contract, run, tmp_path / "np", device="cpu", **dict(ONE, seeds=np.array([1])))
    train_members(toy_contract, run, tmp_path / "int", device="cpu", **ONE)
    train_variant(toy_contract, run, tmp_path / "v", "B0", device="cpu", **dict(ONE, seeds=np.array([1], np.int32)))
    for folder in ("np", "v"):
        for path in ("fold_00/e7/complete/final.json", f"fold_00/{MARKER}"):
            assert json.loads((tmp_path / folder / path).read_text())["seeds"] == [1]
        for fit in ("inner_0", "final"):  # the same fits as with Python ints
            rel = f"fold_00/e7/seed_1/{fit}/predictions.npz"
            np.testing.assert_array_equal(np.load(tmp_path / folder / rel)["probability"],
                                          np.load(tmp_path / "int" / rel)["probability"])
    with pytest.raises(InputError, match="whole numbers"):
        train_members(toy_contract, run, tmp_path / "x", device="cpu", **dict(ONE, seeds=["one"]))


# Saved MLP weights: written under their name only after the reload check, counted only with a matching weights.json,
# recovered on the device and thread count each fit was trained with, and required on resume (CPU, seconds).


REFIT = dict(families=["e7"], folds=["fold_00"])  # recover_weights takes the seeds from the records
FINAL = "fold_00/e7/seed_1/final"


def _quiet(*a):
    pass


def _weights_match(folder):
    """weights.json exists and its checksums match weights.pt and predictions.npz."""
    from rarebit.provenance import sha256

    meta = json.loads((folder / "weights.json").read_text())
    return (meta["weights_sha256"] == sha256(folder / "weights.pt")
            and meta["predictions_sha256"] == sha256(folder / "predictions.npz"))


def _network(tmp_path):
    from rarebit.mlp_members import RECIPES, GatedMLP, predict, save_predictions

    torch.manual_seed(0)
    X = torch.poisson(torch.full((40, 12), 2.0))
    model = GatedMLP(12, 3, RECIPES["e7"]["dropout"], False)
    rows, folder = np.arange(40), tmp_path / "final"
    save_predictions(folder, predict(model, X, rows), rows)
    kw = dict(family="e7", seed=1, best_epoch=1, classes=["a", "b", "c"], genes=[f"g{i}" for i in range(12)])
    return model, folder, X, rows, kw


def test_weights_are_named_only_after_the_reload_check(monkeypatch, tmp_path):
    from rarebit.mlp_members import save_weights

    model, folder, X, rows, kw = _network(tmp_path)
    load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: {n: v + 1 for n, v in load(*a, **k).items()})
    with pytest.raises(ValueError, match="reloaded weights differ"):
        save_weights(model, folder, X, rows, **kw)
    assert sorted(p.name for p in folder.iterdir()) == ["predictions.npz"]  # no weights.pt and no temporary file
    monkeypatch.setattr(torch, "load", load)
    save_weights(model, folder, X, rows, **kw)
    assert sorted(p.name for p in folder.iterdir()) == ["predictions.npz", "weights.json", "weights.pt"]
    assert _weights_match(folder)


def test_has_weights(tmp_path):
    from rarebit.mlp_members import has_weights, save_weights

    model, folder, X, rows, kw = _network(tmp_path)
    assert not has_weights(folder)
    save_weights(model, folder, X, rows, **kw)
    assert has_weights(folder)
    (folder / "weights.json").write_text("{")  # cut short
    assert not has_weights(folder)
    save_weights(model, folder, X, rows, **kw)
    np.savez_compressed(folder / "predictions.npz", probability=np.zeros((40, 3), np.float32), rows=rows)
    assert not has_weights(folder)  # the weights of other predictions
    save_weights(model, folder, X, rows, **kw)
    (folder / "weights.pt").unlink()
    assert not has_weights(folder)


def test_recover_weights_refits_fits_without_valid_weights(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import WEIGHTS, WEIGHTS_META, recover_weights, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", weights="none", **ONE)
    folder = out / FINAL
    (folder / WEIGHTS).write_bytes(b"left by an interrupted save")  # and no weights.json
    report = recover_weights(toy_contract, smoke_runs["a"], out, device="cpu", log=_quiet, **REFIT)
    assert [(f["family"], f["seed"], f["equal"]) for f in report["fits"]] == [("e7", 1, True)]
    assert _weights_match(folder) and torch.load(folder / WEIGHTS, weights_only=True)
    refits = []
    recover_weights(toy_contract, smoke_runs["a"], out, device="cpu", log=refits.append, **REFIT)
    assert refits == []  # nothing left to do
    meta = json.loads((folder / WEIGHTS_META).read_text())
    (folder / WEIGHTS_META).write_text(json.dumps(dict(meta, weights_sha256="0" * 64)))  # weights.pt changed since
    recover_weights(toy_contract, smoke_runs["a"], out, device="cpu", log=refits.append, **REFIT)
    assert [json.loads(r)["equal"] for r in refits] == [True] and _weights_match(folder)


def test_members_refuse_a_final_fit_without_weights(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import recover_weights, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", weights="none", **ONE)
    # nothing left to train (as rarebit run calls it): a warning only
    with logged() as lines:
        train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)  # weights="final", the default
    assert [line for line in lines
            if re.search(r"1 final fits have no weights, e\.g\. \['fold_00/e7/seed_1'\].*--recover-weights", line)]
    assert not (out / FINAL / "weights.pt").exists()
    with logged() as lines:  # predictions only: nothing to say
        train_members(toy_contract, smoke_runs["a"], out, device="cpu", weights="none", **ONE)
    assert not [line for line in lines if "no weights" in line]
    # with a fit left to train: refused
    (out / "fold_00" / "e7" / "complete" / "inner_0.json").unlink()
    with pytest.raises(MismatchError, match=r"final fit has no weights for seeds \[1\].*--recover-weights"):
        train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    assert not (out / FINAL / "weights.pt").exists()
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", weights="none", **ONE)  # predictions only
    recover_weights(toy_contract, smoke_runs["a"], out, device="cpu", log=_quiet, **REFIT)
    assert _weights_match(out / FINAL)
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)  # nothing left to do


def test_recover_weights_uses_the_device_each_fit_was_trained_on(smoke_runs, toy_contract, tmp_path, monkeypatch):
    from rarebit.mlp_members import WEIGHTS, recover_weights, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", **ONE)
    record = out / "fold_00" / "e7" / "complete" / "final.json"
    rec = json.loads(record.read_text())
    (out / FINAL / WEIGHTS).write_bytes(b"")  # the weights are lost
    monkeypatch.setenv("RAREBIT_DEVICE", "cuda:99")  # auto would now ask for a GPU that is not there
    # the record's device
    report = recover_weights(toy_contract, smoke_runs["a"], out, device=None, log=_quiet, **REFIT)
    assert [(f["device"], f["equal"]) for f in report["fits"]] == [("cpu", True)]
    # a record of older code: the device of the weights' reload check
    (out / FINAL / WEIGHTS).write_bytes(b"")
    record.write_text(json.dumps({k: v for k, v in rec.items() if k not in ("device", "torch_threads")}))
    report = recover_weights(toy_contract, smoke_runs["a"], out, device=None, log=_quiet, **REFIT)
    assert [(f["device"], f["equal"]) for f in report["fits"]] == [("cpu", True)]
    # neither: auto
    (out / FINAL / WEIGHTS).write_bytes(b"")
    (out / FINAL / "weights.json").unlink()
    with pytest.raises(InputError, match="RAREBIT_DEVICE"):
        recover_weights(toy_contract, smoke_runs["a"], out, device=None, log=_quiet, **REFIT)
    # a recorded device this machine lacks; a device given is used as given
    record.write_text(json.dumps(dict(rec, device="cuda:99")))
    with pytest.raises(InputError, match=r"e7/seed_1/final: trained on cuda:99, which is not usable here"):
        recover_weights(toy_contract, smoke_runs["a"], out, device=None, log=_quiet, **REFIT)
    report = recover_weights(toy_contract, smoke_runs["a"], out, device="cpu", log=_quiet, **REFIT)
    assert [(f["device"], f["equal"]) for f in report["fits"]] == [("cpu", True)]


def test_recover_weights_uses_the_thread_count_each_fit_was_trained_with(smoke_runs, toy_contract, tmp_path, threads,
                                                                         monkeypatch):
    from rarebit.mlp_members import RECOVERY, Trainer, recover_weights, train_members

    out = tmp_path / "m"
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "1")
    train_members(toy_contract, smoke_runs["a"], out, device="cpu", weights="none", **ONE)
    assert json.loads((out / "fold_00" / "e7" / "complete" / "final.json").read_text())["torch_threads"] == 1
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "3")
    used, fit = [], Trainer.fit
    monkeypatch.setattr(Trainer, "fit", lambda self, *a: used.append(torch.get_num_threads()) or fit(self, *a))
    report = recover_weights(toy_contract, smoke_runs["a"], out, log=_quiet, **REFIT)
    assert used == [1] and torch.get_num_threads() == 3  # the fit's own count for the refit, then the current one
    assert [(f["torch_threads"], f["equal"]) for f in report["fits"]] == [(1, True)]
    assert json.loads((out / RECOVERY).read_text())["fits"][0]["torch_threads"] == 1
    assert _weights_match(out / FINAL)


# Opt-in variants of the MLP members (rarebit.member_variants), on CPU with toy data.


QUIET = dict(device="cpu", log=lambda *a: None)


@pytest.fixture(scope="module")
def default_members(smoke_runs, toy_contract, tmp_path_factory):
    from rarebit.mlp_members import train_members

    out = tmp_path_factory.mktemp("default") / "a"
    train_members(toy_contract, smoke_runs["a"], out, seeds=(1, 2), **QUIET)
    return out


@pytest.fixture(scope="module")
def b0(smoke_runs, toy_contract, tmp_path_factory):
    from rarebit.member_variants import train_variant

    root = tmp_path_factory.mktemp("b0")
    train_variant(toy_contract, smoke_runs["a"], root / "B0", "B0", seeds=(1, 2), offset_dir=root / "S2", **QUIET)
    return root


def _prediction_files(root):
    return sorted(p.relative_to(root) for p in root.rglob("predictions.npz"))


@pytest.mark.slow
def test_b0_equals_the_package_members(default_members, b0):
    """With every option off, the variant trainer writes the default members bit for bit."""
    assert (_prediction_files(default_members) == _prediction_files(b0 / "B0")
            and len(_prediction_files(default_members)) == 4 * 2 * 4)
    for rel in _prediction_files(default_members):
        a, b = np.load(default_members / rel), np.load(b0 / "B0" / rel)
        assert np.array_equal(a["rows"], b["rows"])
        assert np.array_equal(a["probability"], b["probability"]), rel
    for rel in sorted(p.relative_to(default_members) for p in default_members.rglob("complete/*.json")):
        a, b = (json.loads((r / rel).read_text()) for r in (default_members, b0 / "B0"))
        a.pop("seconds"), b.pop("seconds")
        assert a == b
    marker = "fold_00/mlp_members_complete.json"
    assert json.loads((default_members / marker).read_text()) == json.loads((b0 / "B0" / marker).read_text())


@pytest.mark.slow
def test_b0_network_and_trainer_are_the_members():
    """Under arm B0, VariantNet and VariantTrainer build and train mlp_members' network step for step."""
    from rarebit.member_variants import ARMS, VariantNet, VariantTrainer
    from rarebit.mlp_members import RECIPES, GatedMLP, Trainer

    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.poisson(3, (240, 30)), dtype=torch.float32)
    y, codes = rng.integers(0, 3, 240), rng.integers(0, 4, 240)
    train, ckpt = np.arange(160), np.arange(160, 240)
    for fam in ("e7", "e8gate"):
        recipe = dict(RECIPES[fam], epochs=6)
        torch.manual_seed(0)
        a = GatedMLP(30, 3, recipe["dropout"], recipe["gate"]).state_dict()
        torch.manual_seed(0)
        b = VariantNet(30, 3, recipe["dropout"], recipe["gate"], ARMS["B0"]).state_dict()
        assert list(a) == list(b) and all(torch.equal(a[n], b[n]) for n in a)
        m1, e1 = Trainer(recipe).fit(X, y, codes, codes.astype(str), train, ckpt, 3, 7)
        m2, e2 = VariantTrainer(recipe, ARMS["B0"], fam).fit(X, y, codes, codes.astype(str), train, ckpt, 3, 7)
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert e1 == e2 and list(s1) == list(s2) and all(torch.equal(s1[n], s2[n]) for n in s1)


def test_knockout_arms_change_only_their_part(monkeypatch):
    """The Z arms replace recipe values, skip count augmentation (Z1, Z8) or checkpoint selection (Z5, Z8); B0's
    recipe is returned as it is."""
    from rarebit import member_variants as mv
    from rarebit import mlp_members
    from rarebit.mlp_members import RECIPES

    assert mv.arm_recipe(RECIPES["e7"], mv.ARMS["B0"]) is RECIPES["e7"]
    changes = {"Z1": {}, "Z2": dict(dropout=0.0), "Z3": dict(wd=0.0), "Z4": dict(ls=0.0), "Z5": {},
               "Z6": dict(exponent=0.0), "Z7": dict(exponent=1.0), "Z8": dict(dropout=0.0, wd=0.0, ls=0.0)}
    for name, change in changes.items():
        assert mv.arm_recipe(RECIPES["e7"], mv.ARMS[name]) == dict(RECIPES["e7"], **change), name
    assert mv.ARMS["Z4"].families == ("e7", "gate") and all(RECIPES[f]["ls"] == 0 for f in ("e8", "e8gate"))
    assert [n for n, a in mv.ARMS.items() if not a.augment] == ["Z1", "Z8"]
    assert [n for n, a in mv.ARMS.items() if not a.early_stop] == ["Z5", "Z8"]

    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.poisson(3, (240, 30)), dtype=torch.float32)
    y, codes = rng.integers(0, 3, 240), rng.integers(0, 4, 240)
    train, ckpt = np.arange(160), np.arange(160, 240)
    recipe = dict(RECIPES["e7"], epochs=6)
    calls = []
    original = mv.augment
    monkeypatch.setattr(mv, "augment", lambda x: calls.append(len(x)) or original(x))
    fit = (X, y, codes, codes.astype(str), train, ckpt, 3, 7)
    mv.VariantTrainer(recipe, mv.ARMS["Z1"], "e7").fit(*fit)
    assert calls == []
    mv.VariantTrainer(recipe, mv.ARMS["B0"], "e7").fit(*fit)
    assert calls

    def no_scoring(*args):
        raise AssertionError("Z5 scored a checkpoint")

    monkeypatch.setattr(mlp_members, "selection_score", no_scoring)
    _, epoch = mv.VariantTrainer(mv.arm_recipe(recipe, mv.ARMS["Z5"]), mv.ARMS["Z5"], "e7").fit(*fit)
    assert epoch == 6


@pytest.mark.slow
def test_s2_layout_and_record(b0):
    assert _prediction_files(b0 / "S2") == _prediction_files(b0 / "B0")
    rec = json.loads((b0 / "S2" / "fold_00" / "e7" / "complete" / "final.json").read_text())
    assert rec["arm"] == "S2" and 0 <= rec["samples_with_offset"] <= rec["samples"]
    for rel in _prediction_files(b0 / "S2"):
        np.testing.assert_allclose(np.load(b0 / "S2" / rel)["probability"].sum(1), 1, atol=1e-5)
    if rec["samples_with_offset"] == 0:  # no sample moved: the offset arm equals B0 on that fit
        rel = "fold_00/e7/seed_1/final/predictions.npz"
        np.testing.assert_allclose(np.load(b0 / "S2" / rel)["probability"], np.load(b0 / "B0" / rel)["probability"],
                                   atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["S1", "M1", "M2", "T1", "X1", "K1", "K2", "A1", "A2", "O1", "O2", "G1",
                                 "Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8"])
def test_every_arm_trains_and_differs_from_b0(arm, smoke_runs, toy_contract, tmp_path, b0):
    from rarebit.member_variants import ARMS, train_variant

    train_variant(toy_contract, smoke_runs["a"], tmp_path / arm, arm, seeds=(1, 2), folds=["fold_00"], **QUIET)
    fams = ARMS[arm].families
    files = _prediction_files(tmp_path / arm)
    assert len(files) == len(fams) * min(2, ARMS[arm].n_seeds) * 4
    for rel in files:
        p = np.load(tmp_path / arm / rel)["probability"]
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    rec = json.loads((tmp_path / arm / "fold_00" / fams[0] / "complete" / "final.json").read_text())
    assert rec["arm"] == arm
    if arm.startswith("M"):
        assert rec["n_pretrain"] > 0
    if arm == "G1":
        assert rec["n_generative"] == 2 * rec["generative_fits"][0]["latent"] + 2
        assert [g["family"] for g in rec["generative_fits"]] == ["former", "raw"]
        assert len(rec["feature_weight_share"]) == 2 and all(0 < s < 1 for s in rec["feature_weight_share"])
        assert rec["generative_seconds"] >= 0
    if arm.startswith("Z"):  # the knockout's recipe is recorded with its fits
        from rarebit.member_variants import arm_recipe
        from rarebit.mlp_members import RECIPES

        assert rec["recipe"] == arm_recipe(RECIPES[fams[0]], ARMS[arm])
        assert (rec["augment"], rec["early_stop"]) == (ARMS[arm].augment, ARMS[arm].early_stop)
        if not ARMS[arm].early_stop:
            assert rec["best_epochs"] == [rec["recipe"]["epochs"]] * 2
    if arm not in ("X1", "K2"):  # the option changes the member (K2 keeps every gene of the 100-gene toy panel)
        rel = f"fold_00/{fams[0]}/seed_1/final/predictions.npz"
        assert not np.array_equal(np.load(tmp_path / arm / rel)["probability"],
                                  np.load(b0 / "B0" / rel)["probability"])


@pytest.mark.slow
def test_arm_is_reproducible_on_cpu(smoke_runs, toy_contract, tmp_path):
    from rarebit.member_variants import train_variant

    for name in ("a", "b"):
        train_variant(toy_contract, smoke_runs["a"], tmp_path / name, "T1", families=["e7"], seeds=(3,),
                      folds=["fold_00"], **QUIET)
    rel = "fold_00/e7/seed_3/final/predictions.npz"
    np.testing.assert_array_equal(np.load(tmp_path / "a" / rel)["probability"],
                                  np.load(tmp_path / "b" / rel)["probability"])


@pytest.mark.slow
def test_sample_codes():
    from rarebit.member_variants import sample_codes

    d = np.array(["a", "a", "b", "b"])
    assert len(set(sample_codes(d, np.array(["x", "x", "x", "x"])))) == 2  # one condition: sample = donor
    assert len(set(sample_codes(d, np.array(["x", "y", "x", "x"])))) == 3  # a donor in two conditions


@pytest.mark.slow
def test_centering_brings_training_samples_to_the_reference():
    from rarebit.member_variants import centering_shift, sample_means

    g = torch.Generator().manual_seed(0)
    samples = torch.tensor([0] * 30 + [1] * 20 + [2] * 10)
    U = torch.rand(60, 7, generator=g) + samples.unsqueeze(1) * 0.5
    train = np.arange(50)  # samples 0 and 1 train; sample 2 is new
    shift = centering_shift(U, samples, 3, train)
    means = sample_means(U, samples, 3)
    ref = means[:2].mean(0)
    after = sample_means(U + shift[samples], samples, 3)
    for s in range(3):
        torch.testing.assert_close(after[s], ref, atol=1e-5, rtol=0)


@pytest.mark.slow
def test_sample_offsets_recover_a_known_shift():
    from rarebit.member_variants import sample_offsets

    g = torch.Generator().manual_seed(1)
    k, genes, per = 4, 6, 12
    centers = torch.rand(k, genes, generator=g) * 3
    y = np.tile(np.repeat(np.arange(k), per), 3)  # three samples, every type 12 cells
    samples = torch.arange(3).repeat_interleave(k * per)
    U = centers[torch.as_tensor(y)] + 0.01 * torch.randn(len(y), genes, generator=g)
    true_shift = torch.tensor([0.5, -0.2, 0.0, 0.3, 0.1, -0.4])
    U[samples == 2] += true_shift  # the new sample is shifted
    train = np.flatnonzero(samples.numpy() < 2)
    rows = np.flatnonzero(samples.numpy() == 2)
    prob = np.full((len(rows), k), 0.02, dtype=np.float32)
    prob[np.arange(len(rows)), y[rows]] = 0.94
    delta, types = sample_offsets(U, prob, rows, y, train, samples, 3, k)
    torch.testing.assert_close(delta[2], true_shift, atol=0.02, rtol=0)
    assert int(types[2]) == k and float(delta[:2].abs().max()) == 0
    # too few confident types: no offset
    prob[y[rows] >= 2] = 0.25
    delta, types = sample_offsets(U, prob, rows, y, train, samples, 3, k)
    assert int(types[2]) == 2 and float(delta.abs().max()) == 0


@pytest.mark.slow
def test_pretrain_rows(toy_contract):
    from rarebit.member_variants import pretrain_rows
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract)
    names = sorted(set(data["donors"]))
    opt, ckp, other = names[:3], names[3:4], names[4:6]
    rows = np.flatnonzero(np.isin(data["donors"], other + opt[:1]))
    m1 = pretrain_rows(data, opt, ckp, rows, "inductive")
    m2 = pretrain_rows(data, opt, ckp, rows, "transductive")
    assert set(data["donors"][m1]) == set(opt + ckp)
    assert set(data["donors"][m2]) == set(opt + ckp + other) and len(m2) == len(np.unique(m2))


@pytest.mark.slow
def test_schedule():
    from rarebit.member_variants import schedule

    assert schedule(0, 10, 60) == pytest.approx(1e-4) and schedule(9, 10, 60) == pytest.approx(1e-3)
    assert schedule(10, 10, 60) == pytest.approx(1e-3) and schedule(599, 10, 60) == pytest.approx(1e-5, rel=1e-3)
    mid = schedule(10 + 295, 10, 60)
    assert mid == pytest.approx(1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * 295 / 590)))
    assert schedule(50, 10, 60, base=3e-4, cosine=False) == pytest.approx(3e-4)


@pytest.mark.slow
def test_context_pools():
    from rarebit.member_variants import Pools

    samples = np.array([0] * 100 + [1] * 10 + [2] * 70)
    pools = Pools(samples, torch.device("cpu"))
    torch.manual_seed(0)
    drawn = pools.draw(torch.tensor([0, 1, 2]), n=64)
    assert drawn.shape == (3, 64)
    for s in range(3):
        assert set(samples[drawn[s].numpy()]) == {s}
    assert len(set(drawn[0].tolist())) == 64 and len(set(drawn[2].tolist())) == 64  # without replacement
    a, b = pools.fixed(2, seed=5), pools.fixed(2, seed=5)
    assert a.shape == (4, 64) and torch.equal(a, b) and set(samples[a.numpy().ravel()]) == {2}
    assert not torch.equal(a, pools.fixed(2, seed=6))


@pytest.mark.slow
def test_hard_gate_keeps_topk_genes():
    from rarebit.member_variants import ARMS, Arm, VariantNet

    torch.manual_seed(0)
    net = VariantNet(50, 3, 0.0, True, Arm("K2", gate_topk=10)).eval()
    counts = torch.poisson(torch.full((5, 50), 2.0))
    seen = {}
    net.body[0].register_forward_hook(lambda m, i, o: seen.update(x=i[0]))
    net(counts)
    assert ((seen["x"] != 0).sum(1) <= 10).all()
    assert VariantNet(50, 3, 0.0, True, ARMS["K2"]).topk == 50  # never more genes than the panel


@pytest.mark.slow
def test_gene_token_net_handles_empty_cells():
    from rarebit.member_variants import GeneTokenNet

    torch.manual_seed(0)
    net = GeneTokenNet(40, 3).eval()
    counts = torch.poisson(torch.full((4, 40), 1.0))
    counts[0] = 0
    assert torch.isfinite(net(counts)).all()


@pytest.mark.slow
def test_library_pools_the_gene_token_member(smoke_runs, toy_contract, tmp_path):
    from rarebit.library import select_library
    from rarebit.member_variants import train_variant

    train_variant(toy_contract, smoke_runs["a"], tmp_path / "x1", "X1", seeds=(1, 2, 3, 4, 5), **QUIET)
    assert len(list((tmp_path / "x1" / "fold_00" / "gtx").glob("seed_*"))) == 3  # three seeds
    lib = select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "lib",
                         families=["former", "raw", "encoder", "gtx"], members={"a": tmp_path / "x1"})
    sel = pd.read_csv(tmp_path / "lib" / "selected_members_per_fold.csv")
    assert lib.cell_barcode.is_unique and len(sel) >= 1


@pytest.mark.slow
def test_cli_arm(smoke_runs, toy_contract, tmp_path):
    from rarebit import cli

    cli.main(["members", "--contract", str(toy_contract), "--run", str(smoke_runs["a"]), "--output-dir",
              str(tmp_path / "o2"), "--arm", "O2", "--device", "cpu", "--seeds", "1,2,3,4,5", "--folds", "fold_00"])
    assert (tmp_path / "o2" / "fold_00" / "e7" / "seed_5" / "final" / "predictions.npz").exists()
    with pytest.raises(SystemExit):
        cli.main(["members", "--contract", str(toy_contract), "--run", str(smoke_runs["a"]), "--arm", "O2"])


@pytest.mark.slow
def test_generative_features(smoke_runs, toy_contract):
    """G1: size, standardization on training cells, no label read, the fit's own CVAE."""
    from rarebit.member_variants import cvae_outputs, generative_features
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    run = smoke_runs["a"]
    data = load_benchmark(toy_contract)
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    elig = data["fit_eligible"]
    for name, opt, ckp, assess in [(i["fold"], i["optimize"], i["checkpoint"], i["assess"]) for i in role["inner"]] + [
            ("final", role["final_optimize"], role["final_checkpoint"], None)]:
        train = indices(data, opt)
        train = train[elig[train]]
        ckpt = indices(data, ckp)
        ckpt = ckpt[elig[ckpt]]
        rows = np.arange(len(data["y"])) if assess is None else indices(data, assess)
        need = np.union1d(np.union1d(train, ckpt), rows)
        gen, used = generative_features(run, role["outer"], name, data, opt, ckp, need, train, "cpu")
        g = gen.numpy()
        assert [u["family"] for u in used] == ["former", "raw"]
        assert g.shape == (len(data["y"]), used[0]["latent"] + used[1]["latent"] + 2) and np.isfinite(g).all()
        np.testing.assert_allclose(g[train].mean(0), 0, atol=1e-4)
        sd = g[train].std(0)
        assert np.all((np.abs(sd - 1) < 1e-3) | (sd < 1e-3))
        assert (g[np.setdiff1d(np.arange(len(data["y"])), need)] == 0).all()
        # no label is read: shuffled labels give the same features
        shuffled = dict(data, y=np.random.default_rng(0).permutation(data["y"]))
        g2, _ = generative_features(run, role["outer"], name, shuffled, opt, ckp, need, train, "cpu")
        assert np.array_equal(g, g2.numpy())
        # the latent equals the one stored with the CVAE fit for its predicted cells
        for family in ("former", "raw"):
            folder = run / role["outer"] / family / "seed_2718" / name
            stored = np.load(folder / "predictions.npz")
            lat, res = cvae_outputs(folder, data, stored["rows"], "cpu")
            np.testing.assert_allclose(lat, stored["latent"], atol=1e-4)
            assert (res > 0).all()
        # a CVAE fit with other donors is refused
        with pytest.raises(ValueError):
            generative_features(run, role["outer"], name, data, ckp, opt, need, train, "cpu")


@pytest.fixture(scope="module")
def rebalanced(smoke_runs, toy_contract, tmp_path_factory):
    from rarebit.member_variants import train_variant

    root = tmp_path_factory.mktemp("rebalance")
    train_variant(toy_contract, smoke_runs["a"], root / "B0", "B0", seeds=(1, 2),
                  rebalance_dirs={"R1": root / "R1", "R2": root / "R2"}, **QUIET)
    return root


@pytest.mark.slow
def test_rebalance_leaves_b0_unchanged(rebalanced, b0):
    """With rebalance_dirs, arm B0 still writes the same files as without it."""
    files = _prediction_files(b0 / "B0")
    assert _prediction_files(rebalanced / "B0") == files and files
    for rel in files:
        a, b = np.load(b0 / "B0" / rel), np.load(rebalanced / "B0" / rel)
        assert np.array_equal(a["rows"], b["rows"]) and np.array_equal(a["probability"], b["probability"]), rel
    for rel in sorted(p.relative_to(b0 / "B0") for p in (b0 / "B0").rglob("complete/*.json")):
        a, b = (json.loads((r / rel).read_text()) for r in (b0 / "B0", rebalanced / "B0"))
        a.pop("seconds"), b.pop("seconds")
        assert a == b
    marker = "fold_00/mlp_members_complete.json"
    assert json.loads((b0 / "B0" / marker).read_text()) == json.loads((rebalanced / "B0" / marker).read_text())


@pytest.mark.slow
def test_rebalance_outputs(rebalanced):
    from rarebit.member_variants import REBALANCE_EPOCHS

    for tag in ("R1", "R2"):
        assert _prediction_files(rebalanced / tag) == _prediction_files(rebalanced / "B0")
        for rel in _prediction_files(rebalanced / tag):
            z = np.load(rebalanced / tag / rel)
            assert np.isfinite(z["probability"]).all()
            np.testing.assert_allclose(z["probability"].sum(1), 1, atol=1e-5)
            assert np.array_equal(z["rows"], np.load(rebalanced / "B0" / rel)["rows"])
        rec = json.loads((rebalanced / tag / "fold_00" / "e7" / "complete" / "final.json").read_text())
        assert rec["arm"] == tag and len(rec["class_train_counts"]) > 1
        assert sum(rec["class_train_counts"]) == rec["n_train"]
        marker = json.loads((rebalanced / tag / "fold_00" / "mlp_members_complete.json").read_text())
        assert marker["arm"] == tag
    r1 = json.loads((rebalanced / "R1" / "fold_00" / "gate" / "complete" / "final.json").read_text())
    assert len(r1["epoch_losses"]) == 2 and all(len(x) == REBALANCE_EPOCHS for x in r1["epoch_losses"])
    r2 = json.loads((rebalanced / "R2" / "fold_00" / "gate" / "complete" / "final.json").read_text())
    assert len(r2["b0_head_norms"]) == 2 and len(r2["b0_head_norms"][0]) == len(r2["class_train_counts"])
    rel = "fold_00/e7/seed_1/final/predictions.npz"
    for tag in ("R1", "R2"):  # the re-balanced members differ from B0
        assert not np.array_equal(np.load(rebalanced / tag / rel)["probability"],
                                  np.load(rebalanced / "B0" / rel)["probability"])


def _toy_member(seed=0, gate=False):
    from rarebit.member_variants import ARMS, VariantNet

    torch.manual_seed(seed)
    return VariantNet(30, 4, 0.3, gate, ARMS["B0"])


@pytest.mark.slow
def test_retrain_head_changes_only_the_final_layer():
    from rarebit.member_variants import retrain_head
    from rarebit.mlp_members import RECIPES

    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.poisson(3, (200, 30)), dtype=torch.float32)
    y = rng.integers(0, 4, 200)
    codes = rng.integers(0, 3, 200)
    train = np.arange(150)
    for gate in (False, True):
        model = _toy_member(gate=gate)
        before = {n: v.clone() for n, v in model.state_dict().items()}
        r1, losses = retrain_head(model, RECIPES["gate" if gate else "e7"], X, y, codes, train, 4, seed=5)
        after = r1.state_dict()
        for n, v in before.items():
            if n.startswith("head."):
                assert not torch.equal(after[n], v), n
            else:
                assert torch.equal(after[n], v), n
        assert all(torch.equal(model.state_dict()[n], v) for n, v in before.items())  # the input model is untouched
        assert len(losses) == 10 and all(np.isfinite(losses))
        r1b, _ = retrain_head(model, RECIPES["gate" if gate else "e7"], X, y, codes, train, 4, seed=5)
        assert all(torch.equal(r1b.state_dict()[n], v) for n, v in after.items())  # reproducible on CPU


@pytest.mark.slow
def test_rebalance_weights_balance_groups():
    from rarebit.member_variants import rebalance_weights

    groups = np.array([0] * 10 + [1] * 3 + [2] * 1 + [3] * 40)
    w = rebalance_weights(groups)
    totals = np.bincount(groups, weights=w)
    np.testing.assert_allclose(totals, [1.0, 1.0, 1 / 3, 1.0])


@pytest.mark.slow
def test_normalized_head():
    from rarebit.member_variants import normalized_head

    model = _toy_member(seed=3)
    before = {n: v.clone() for n, v in model.state_dict().items()}
    r2 = normalized_head(model)
    np.testing.assert_allclose(r2.head.weight.norm(dim=1).detach().numpy(), 1.0, atol=1e-6)
    assert torch.count_nonzero(r2.head.bias) == 0
    assert all(torch.equal(model.state_dict()[n], v) for n, v in before.items())
    assert all(torch.equal(r2.state_dict()[n], v) for n, v in before.items() if not n.startswith("head."))


@pytest.mark.slow
def test_cli_rebalance(smoke_runs, toy_contract, tmp_path):
    from rarebit import cli

    base = ["members", "--contract", str(toy_contract), "--run", str(smoke_runs["a"]), "--device", "cpu",
            "--seeds", "1,2,3,4,5", "--folds", "fold_00"]
    cli.main(base + ["--output-dir", str(tmp_path / "b0"), "--arm", "B0", "--rebalance-dirs",
                     f"R1={tmp_path / 'r1'},R2={tmp_path / 'r2'}"])
    for d in ("b0", "r1", "r2"):
        assert (tmp_path / d / "fold_00" / "e8gate" / "seed_5" / "final" / "predictions.npz").exists()
    with pytest.raises(SystemExit):
        cli.main(base + ["--output-dir", str(tmp_path / "x"), "--arm", "A2", "--rebalance-dirs",
                         f"R1={tmp_path / 'a'},R2={tmp_path / 'b'}"])
    with pytest.raises(SystemExit):
        cli.main(base[:-4] + ["--rebalance-dirs", f"R1={tmp_path / 'a'},R2={tmp_path / 'b'}"])


def test_gene_token_family_takes_only_its_arms(tmp_path):
    """--families gtx with an arm whose change the gene-token network ignores (S1, K2, A1) or cannot take (T1, M1, G1;
    S2 and R1/R2 from B0) is refused before anything is read or written."""
    from rarebit.member_variants import train_variant

    out = tmp_path / "out"
    for arm, extra in [("S1", {}), ("K2", {}), ("A1", {}), ("T1", {}), ("M1", {}), ("G1", {}),
                       ("B0", {"offset_dir": tmp_path / "s2"}),
                       ("B0", {"rebalance_dirs": {"R1": tmp_path / "r1", "R2": tmp_path / "r2"}})]:
        with pytest.raises(InputError, match="gene-token family"):
            train_variant(tmp_path / "none.json", tmp_path / "no_run", out, arm, families=["gtx"], **extra)
    assert not out.exists() and not (tmp_path / "s2").exists()
