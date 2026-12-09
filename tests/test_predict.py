"""The novelty score, rarebit export and rarebit predict (CPU, toy data)."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rarebit.errors import InputError, MissingInputError
from rarebit.novelty import depth_percentile

from conftest import TRAIN_ARGS


# Continuous novelty score: written by train, recomputed by `rarebit novelty`, carried into the library output.


def test_depth_percentile_ranks_within_depth_tertiles():
    ref = np.arange(9, dtype=float)
    ref_lib = np.repeat([10.0, 100.0, 1000.0], 3)  # one depth tertile per row of three
    pct = depth_percentile(ref, ref_lib, np.array([1.0, 1.0, 8.0]), np.array([10.0, 1000.0, 1000.0]))
    # 1.0 is the middle value among the shallow cells but below every deep cell
    assert np.allclose(pct, [2 / 3, 0.0, 1.0])


def test_train_writes_novelty_and_the_command_reproduces_it(toy_contract, smoke_runs, tmp_path):
    from rarebit.novelty import COMPONENTS, run_novelty

    run = smoke_runs["a"]
    written = pd.read_csv(run / "fold_00" / "novelty.csv.gz")
    assert set(written.role) == {"threshold", "test"}
    assert written.novelty_score.between(0, 1).all()
    for k in COMPONENTS:
        assert written[f"pct_{k}"].between(0, 1).all()
    assert written[written.role == "threshold"].novelty_flag_5pct.mean() <= 0.06
    assert "novelty_within_type" not in written  # a library column: it needs the library's call
    files = run_novelty(toy_contract, run, tmp_path / "again", device="cpu")
    assert len(files) == 1
    again = pd.read_csv(files[0])
    pd.testing.assert_frame_equal(written, again)
    assert run_novelty(toy_contract, run, tmp_path / "again", device="cpu") == []  # skips finished folds


def test_library_carries_the_novelty_score(toy_contract, smoke_runs, tmp_path):
    from rarebit.library import select_library

    lib = select_library(toy_contract, smoke_runs, tmp_path / "lib")
    nov = pd.read_csv(smoke_runs["a"] / "fold_00" / "novelty.csv.gz", dtype={"cell_barcode": str})
    nov = nov[nov.role == "test"].set_index("cell_barcode")
    assert lib.novelty_score.notna().all()
    assert np.allclose(lib.novelty_score.to_numpy(), nov.novelty_score.loc[lib.cell_barcode.astype(str)].to_numpy())
    # the score is reported, not used: the release is the same as without it
    columns = {"novelty_score", "novelty_flag_5pct", "novelty_within_type", "novelty_within_type_cells"}
    assert columns <= set(lib.columns)


def test_typicality_center_for_a_class_without_a_large_donor():
    """A class with no donor of 12 or more cells gets the median of its own cells, not the center of every cell."""
    from rarebit.diagnostics import latent_typicality_apply, latent_typicality_fit

    rng = np.random.default_rng(0)
    z = np.vstack([rng.normal(0, 1, (800, 4)), rng.normal(3, 0.3, (48, 4))])
    y = np.r_[np.zeros(800, int), np.ones(48, int)]  # class 1: 8 donors x 6 cells
    d = np.r_[np.repeat(np.arange(8), 100), np.repeat(np.arange(8), 6)].astype(str)
    fit = latent_typicality_fit(z, y, d, n_classes=2)
    dist = latent_typicality_apply(z, np.eye(2)[y], fit)
    assert np.allclose(fit["centers"][1], np.median(z[y == 1], axis=0))
    assert np.median(dist[y == 1]) < 3 * np.median(dist[y == 0])


def test_within_type_score_compares_cells_with_their_own_type():
    from rarebit.novelty import within_type_score

    # type 0: reference values 0..9 on every part; type 1: only 5 reference cells (below the minimum of 10)
    reference = {k: np.r_[np.arange(10.0), np.arange(5.0)] for k in ("pmax_stack", "latent", "residual")}
    reference_type = np.r_[np.zeros(10, int), np.ones(5, int)]
    values = {k: np.array([4.0, 20.0, 1.0]) for k in reference}
    score, cells = within_type_score(reference, reference_type, values, np.array([0, 0, 1]))
    assert np.allclose(score[:2], [0.5, 1.0]) and np.isnan(score[2])
    assert cells.tolist() == [10, 10, 5]


def test_library_within_type_follows_the_librarys_call(toy_contract, smoke_runs, tmp_path):
    """Each test cell is compared with the threshold cells the library calls the same type as the cell's prediction."""
    from rarebit.library import FAMILIES, fold_release, select_library, threshold_calls
    from rarebit.stacked_cvae.datasets import load_benchmark

    lib = select_library(toy_contract, smoke_runs, tmp_path / "lib")
    data = load_benchmark(toy_contract)
    classes = list(data["registry"].classes)
    role = json.loads((smoke_runs["a"] / "donor_roles.json").read_text())["outer_folds"][0]
    res = fold_release(data, {k: v for k, v in smoke_runs.items()}, role, former_runs=list(smoke_runs),
                       families=FAMILIES)
    calls = threshold_calls(data, res)
    reference = calls.value_counts()  # threshold cells per called type
    want = [int(reference.get(classes.index(c), 0)) for c in lib.prediction]
    assert lib.novelty_within_type_cells.tolist() == want
    has = lib.novelty_within_type_cells >= 10
    assert lib.novelty_within_type[has].between(0, 1).all() and lib.novelty_within_type[~has].isna().all()


# Missing novelty parts, predict's input checks and its edge inputs.


FAMILIES = ["former", "raw", "encoder"]


def _quiet(*a, **k):
    pass


def test_within_type_score_gives_no_value_to_missing_parts():
    """A part that is missing or not finite used to rank above every reference cell (1.0, most novel)."""
    from rarebit.novelty import within_type_score

    reference = {k: np.arange(10.0) for k in ("pmax_stack", "latent", "residual")}
    values = {k: np.array([4.0, np.nan, 4.0, 4.0]) for k in reference}
    values["latent"][2] = np.inf
    score, cells = within_type_score(reference, np.zeros(10, int), values, np.array([0, 0, 0, 1]))
    assert score[0] == 0.5 and np.isnan(score[1]) and np.isnan(score[2]) and np.isnan(score[3])
    assert cells.tolist() == [10, 10, 10, 0]  # the type's reference count, as for any other cell of the type


def test_library_test_cells_without_novelty_rows(toy_contract, smoke_runs, tmp_path):
    """Test cells the run's novelty table lacks (as with rarebit library --test-condition A on a run tested on B) have
    no novelty value, within type included; the other cells keep theirs."""
    from rarebit.library import FAMILIES as POOL, fold_release, select_library, threshold_calls
    from rarebit.stacked_cvae.datasets import load_benchmark

    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)
    path = run / "fold_00" / "novelty.csv.gz"
    nov = pd.read_csv(path, dtype={"cell_barcode": str})
    test = nov[nov.role == "test"].cell_barcode
    dropped = set(test.iloc[::2])
    nov[~nov.cell_barcode.isin(dropped)].to_csv(path, index=False)
    full = select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "full").set_index("cell_barcode")
    lib = select_library(toy_contract, {"a": run}, tmp_path / "lib").set_index("cell_barcode")
    gone = lib.index.isin(list(dropped))
    assert gone.sum() == len(dropped) and (lib.novelty_within_type_cells >= 10).any()
    assert lib.novelty_score[gone].isna().all() and lib.novelty_within_type[gone].isna().all()
    # the count is still the number of threshold cells the library calls the cell's type
    data = load_benchmark(toy_contract)
    classes = list(data["registry"].classes)
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    res = fold_release(data, {"a": run}, role, former_runs=["a"], families=POOL)
    per_type = threshold_calls(data, res).value_counts()
    assert lib.novelty_within_type_cells.tolist() == [int(per_type.get(classes.index(c), 0)) for c in lib.prediction]
    kept = lib.loc[~gone]
    pd.testing.assert_series_equal(kept.novelty_within_type, full.loc[kept.index, "novelty_within_type"])


@pytest.fixture(scope="module")
def models(smoke_runs, toy_contract, tmp_path_factory):
    """A library of the CVAE and encoder members of smoke run a, exported with and without the novelty score."""
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    root = tmp_path_factory.mktemp("models")
    runs = {"a": smoke_runs["a"]}
    select_library(toy_contract, runs, root / "library", families=FAMILIES)
    for name, novelty in (("model", True), ("model_nonov", False)):
        report = export_bundle(toy_contract, runs, root / "library", root / name, novelty=novelty, log=_quiet)
        assert report["exported"] == ["fold_00"]
    return root


def _first_fold_cells(contract, run):
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    data = load_benchmark(contract)
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    return data, indices(data, role["test"])


def test_predict_refuses_values_that_are_not_counts(models, toy_contract, smoke_runs):
    from rarebit.bundle import Bundle, predict_cells

    bundle = Bundle(models / "model")
    data, test = _first_fold_cells(toy_contract, smoke_runs["a"])
    counts = sparse.csr_matrix(data["counts"][test], dtype=np.float32)
    cells, genes = data["cells"][test], data["genes"]

    def predict(x):
        return predict_cells(bundle, x, genes, cells, folds="fold_00", novelty=False, log=_quiet)[0]

    base = predict(counts.astype(np.int32))
    pd.testing.assert_frame_equal(predict(counts), base)  # whole numbers stored as floats
    pd.testing.assert_frame_equal(predict(counts.toarray()), base)  # a dense array
    lognorm = counts.multiply(1e4 / np.asarray(counts.sum(1))).tocsr()
    lognorm.data = np.log1p(lognorm.data)
    for bad in (lognorm, -counts.astype(np.int32)):
        with pytest.raises(InputError, match="raw counts"):
            predict(bad)
    for value in (np.nan, np.inf, 0.5):
        x = counts.copy()
        x.data[3] = value
        with pytest.raises(InputError, match="1 values are not"):
            predict(x)
    x = counts.copy()
    x.data = x.data + 1e-6  # within the tolerance rarebit prepare and read_input accept
    assert len(predict(x)) == len(base)


def test_predict_edge_inputs(models, toy_contract, smoke_runs):
    from rarebit.bundle import Bundle, predict_cells

    bundle = Bundle(models / "model")
    data, test = _first_fold_cells(toy_contract, smoke_runs["a"])
    counts, cells, genes = data["counts"][test], data["cells"][test], data["genes"]
    with pytest.raises(InputError, match="no cells"):
        predict_cells(bundle, counts[:0], genes, [], folds="fold_00", log=_quiet)
    with pytest.raises(InputError, match="no cells"):
        predict_cells(bundle, counts[:0], genes, [], folds="fold_00", novelty=False, log=_quiet)
    with pytest.raises(InputError, match="one value per cell: 3 values"):
        predict_cells(bundle, counts, genes, cells, ["d1"] * 3, folds="fold_00", log=_quiet)
    with pytest.raises(InputError, match="cell names"):
        predict_cells(bundle, counts, genes, cells[1:], folds="fold_00", log=_quiet)
    long, info = predict_cells(bundle, counts, genes, cells, data["donors"][test], folds="fold_00", log=_quiet)
    assert info["novelty"] == "computed" and long.novelty_score.notna().all()


def test_predict_reports_a_model_without_novelty_reference(models, toy_contract, smoke_runs):
    """A model exported with --no-novelty has no novelty score; predict said "computed"."""
    from rarebit.bundle import predict_cells

    data, test = _first_fold_cells(toy_contract, smoke_runs["a"])
    long, info = predict_cells(models / "model_nonov", data["counts"][test], data["genes"], data["cells"][test],
                               folds="fold_00", log=_quiet)
    assert long.novelty_score.isna().all()
    assert info["novelty"].startswith("not computed") and "no novelty reference" in info["novelty"]


# Export folds: the library's folds are exported, and exports into one folder add up.


def test_export_takes_the_librarys_folds(toy_contract, smoke_runs, tmp_path):
    """A fold complete in the run but not in the library is not exported, and naming it is an error."""
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library

    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)
    select_library(toy_contract, {"a": run}, tmp_path / "lib", families=FAMILIES)
    # fold_01 finishes after the library was made
    (run / "fold_01").mkdir()
    shutil.copyfile(run / "fold_00" / "fold_complete.json", run / "fold_01" / "fold_complete.json")
    report = export_bundle(toy_contract, {"a": run}, tmp_path / "lib", tmp_path / "model", log=_quiet)
    assert report["exported"] == ["fold_00"] and set(report["folds"]) == {"fold_00"}
    assert Bundle(tmp_path / "model").folds == ["fold_00"]
    for folds in (["fold_01"], ["fold_00", "fold_09"]):
        with pytest.raises(InputError, match=r"are not folds of the library \(its folds: \['fold_00'\]\)"):
            export_bundle(toy_contract, {"a": run}, tmp_path / "lib", tmp_path / "other", folds=folds, log=_quiet)
    (run / "fold_00" / "fold_complete.json").unlink()
    with pytest.raises(MissingInputError, match=r"\['fold_00'\] of the library are not complete"):
        export_bundle(toy_contract, {"a": run}, tmp_path / "lib", tmp_path / "other", log=_quiet)
    assert not (tmp_path / "other").exists()


def test_exporting_no_new_fold_keeps_the_listed_ones(toy_contract, smoke_runs, tmp_path):
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library

    select_library(toy_contract, smoke_runs, tmp_path / "lib", families=FAMILIES)
    export_bundle(toy_contract, smoke_runs, tmp_path / "lib", tmp_path / "model", log=_quiet)
    report = export_bundle(toy_contract, smoke_runs, tmp_path / "lib", tmp_path / "model", folds=[], log=_quiet)
    assert report["exported"] == [] and Bundle(tmp_path / "model").folds == ["fold_00"]
    # an export of another library into the same folder lists only its own folds
    select_library(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "other", families=FAMILIES)
    export_bundle(toy_contract, {"a": smoke_runs["a"]}, tmp_path / "other", tmp_path / "model", folds=[],
                  log=_quiet)
    assert Bundle(tmp_path / "model").folds == []


@pytest.fixture(scope="module")
def three_folds(tmp_path_factory):
    """A run with three outer folds (12 donors) and its contract."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset
    from rarebit.toy import make_toy_anndata

    root = tmp_path_factory.mktemp("three_folds")
    a = make_toy_anndata(n_donors=12, cells_per_class=10, n_classes=4, n_genes=150, seed=3)
    contract = prepare_dataset(a, root / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = root / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--device", "cpu", "--epochs", "2",
                  "--gene-budget", "100", "--batch-size", "128", "--no-stress", "--reduced-comparators",
                  "--outer-folds", "3"])
    return contract, run


def _hide_folds(run, folds):
    """Take folds back to unfinished (as while the run still trains them); returns a function that restores them."""
    held = {run / f / "fold_complete.json": (run / f / "fold_complete.json").read_text() for f in folds}
    for path in held:
        path.unlink()
    return lambda: [path.write_text(text) for path, text in held.items()]


@pytest.mark.slow
def test_export_after_more_folds_finished(three_folds, tmp_path):
    """The library was made while folds 01 and 02 were still training; export used to fail on them (KeyError)."""
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library

    contract, source = three_folds
    run = tmp_path / "run"
    shutil.copytree(source, run)
    restore = _hide_folds(run, ["fold_01", "fold_02"])
    select_library(contract, {"r": run}, tmp_path / "lib", families=FAMILIES)
    restore()
    report = export_bundle(contract, {"r": run}, tmp_path / "lib", tmp_path / "model", log=_quiet)
    assert report["exported"] == ["fold_00"] and Bundle(tmp_path / "model").folds == ["fold_00"]


@pytest.mark.slow
def test_exports_into_one_folder_add_up(three_folds, tmp_path):
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library

    contract, run = three_folds
    select_library(contract, {"r": run}, tmp_path / "lib", families=FAMILIES)
    model = tmp_path / "model"
    for folds, listed in ((["fold_00"], ["fold_00"]), (["fold_02"], ["fold_00", "fold_02"]),
                          (["fold_01"], ["fold_00", "fold_01", "fold_02"])):
        export_bundle(contract, {"r": run}, tmp_path / "lib", model, folds=folds, log=_quiet)
        bundle = Bundle(model)
        assert bundle.folds == listed
        assert bundle.index["test_donors"] == {o: bundle.fold(o)["roles"]["test"] for o in listed}
    # a fold folder removed since is no longer listed
    shutil.rmtree(model / "fold_02")
    export_bundle(contract, {"r": run}, tmp_path / "lib", model, folds=["fold_01"], log=_quiet)
    assert Bundle(model).folds == ["fold_00", "fold_01"]
    # the same as one export of every fold
    export_bundle(contract, {"r": run}, tmp_path / "lib", tmp_path / "all", log=_quiet)
    export_bundle(contract, {"r": run}, tmp_path / "lib", model, folds=["fold_02"], log=_quiet)
    a, b = (json.loads((m / "bundle.json").read_text()) for m in (model, tmp_path / "all"))
    assert a == b


@pytest.mark.slow
def test_library_into_the_folder_of_a_larger_library(three_folds, tmp_path):
    """A one-fold library written over a three-fold one: its pooled metrics are its own."""
    from rarebit.library import select_library

    contract, source = three_folds
    run = tmp_path / "run"
    shutil.copytree(source, run)
    select_library(contract, {"r": run}, tmp_path / "lib", families=FAMILIES)
    restore = _hide_folds(run, ["fold_01", "fold_02"])
    small = select_library(contract, {"r": run}, tmp_path / "lib", families=FAMILIES)
    fresh = select_library(contract, {"r": run}, tmp_path / "fresh", families=FAMILIES)
    restore()
    assert sorted(p.name for p in (tmp_path / "lib" / "combined").glob("fold_*")) == ["fold_00"]
    pd.testing.assert_frame_equal(small, fresh)
    for name in ("pooled_metrics.csv", "per_class_f1.csv", "combined/method_comparison.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "lib" / name), pd.read_csv(tmp_path / "fresh" / name))


# rarebit export and predict: the output folder, moved inputs, cells without counts, the companion files, an empty X and
# a novelty reference cell named "NA" (CPU, toy data).


@pytest.fixture(scope="module")
def smoke_export(smoke_runs, toy_contract, tmp_path_factory):
    """A copy of smoke run "a", its library (the run's own members) and the library exported."""
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    root = tmp_path_factory.mktemp("export_checks")
    shutil.copytree(smoke_runs["a"], root / "run")
    select_library(toy_contract, {"a": root / "run"}, root / "library", families=FAMILIES)
    export_bundle(toy_contract, {"a": root / "run"}, root / "library", root / "model", log=_quiet)
    return dict(run=root / "run", library=root / "library", model=root / "model")


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_export_refuses_a_run_or_library_folder_as_output(smoke_export, toy_contract, tmp_path):
    """Export into a run folder used to overwrite its folds' calibration.json and then fail."""
    from rarebit import cli
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    folders = {name: tmp_path / name for name in ("run", "library", "other_run", "other_library")}
    run, lib = folders["run"], folders["library"]
    shutil.copytree(smoke_export["run"], run)
    select_library(toy_contract, {"a": run}, lib, families=FAMILIES)
    shutil.copytree(run, folders["other_run"])
    shutil.copytree(lib, folders["other_library"])
    before = {name: _snapshot(folder) for name, folder in folders.items()}
    for output, message in [(run, "is one of the runs, members folders or the library given"),
                            (lib, "is one of the runs, members folders or the library given"),
                            (tmp_path / "x" / ".." / "run", "is one of the runs"),
                            (folders["other_run"], r"holds a training run or a library \(donor_roles.json\)"),
                            (folders["other_library"], r"holds a training run or a library \(library_settings.json\)")]:
        with pytest.raises(InputError, match=message):
            export_bundle(toy_contract, {"a": run}, lib, output, log=_quiet)
    with pytest.raises(SystemExit, match="rarebit export: output .* holds a training run"):
        cli.main(["export", "--contract", str(toy_contract), "--run", f"a={run}", "--library", str(lib),
                  "--output", str(folders["other_run"])])
    assert {name: _snapshot(folder) for name, folder in folders.items()} == before


def test_export_after_a_move_names_the_missing_path(smoke_export, toy_contract, tmp_path):
    from rarebit import cli
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    shutil.copytree(smoke_export["run"], tmp_path / "old" / "run")
    select_library(toy_contract, {"a": tmp_path / "old" / "run"}, tmp_path / "old" / "library", families=FAMILIES)
    shutil.move(tmp_path / "old", tmp_path / "new")
    new = tmp_path / "new"
    message = (r"old/run, recorded in .*new/library/library_settings.json, does not exist: if the runs, library or "
               r"dataset were moved, run `rarebit library` again from the new location")
    with pytest.raises(MissingInputError, match=message):
        export_bundle(toy_contract, {"a": new / "run"}, new / "library", new / "model", log=_quiet)
    base = ["export", "--run", f"a={new / 'run'}", "--library", str(new / "library"), "--output", str(new / "model")]
    with pytest.raises(SystemExit, match="rarebit export: .*" + message):
        cli.main(base + ["--contract", str(toy_contract)])
    with pytest.raises(SystemExit, match="rarebit export: --contract .*gone.json: no such file"):
        cli.main(base + ["--contract", str(tmp_path / "gone.json")])
    assert not (new / "model").exists()


def test_predict_sends_cells_without_counts_to_review(smoke_export, toy_contract, monkeypatch):
    """A cell with no counts in the genes the members read is never released, however sure the members are (all-zero
    rows used to be released)."""
    from scipy import sparse

    from rarebit import bundle as module
    from rarebit.bundle import Bundle, predict_cells

    bundle = Bundle(smoke_export["model"])
    data, test = _first_fold_cells(toy_contract, smoke_export["run"])
    counts = sparse.csr_matrix(data["counts"][test], dtype=np.float32)
    cells, genes = data["cells"][test], data["genes"]
    base, base_info = predict_cells(bundle, counts, genes, cells, log=_quiet)
    sure = 5 + int(np.flatnonzero(base.resolution.to_numpy()[5:] == "broad_identity")[0])
    run_checkpoint = module._run_checkpoint

    def as_sure(*args, **kwargs):  # the members see the five empty cells as they see a released cell
        out = run_checkpoint(*args, **kwargs)
        out["probability"][:5] = out["probability"][sure]
        return out

    monkeypatch.setattr(module, "_run_checkpoint", as_sure)
    zeroed = counts.tolil()
    zeroed[:5] = 0
    long, info = predict_cells(bundle, zeroed.tocsr(), genes, cells, log=_quiet)
    empty = long.cell_barcode.isin(cells[:5])
    assert (long.resolution[empty] == "review_required").all() and long.review[empty].all()
    assert (long.released_label[empty] == "Unresolved").all()
    pd.testing.assert_frame_equal(long[~empty], base[~empty])  # the other cells do not change
    assert info["cells_without_counts"] == 5 and base_info["cells_without_counts"] == 0


def test_predict_companion_files(smoke_export, toy_contract, tmp_path, capsys):
    """Outputs that differ after the first dot keep their own .json; a .json output is refused; a summary left by an
    earlier output of the same name with several folds is removed."""
    import anndata as ad

    from rarebit import cli

    data, test = _first_fold_cells(toy_contract, smoke_export["run"])
    counts = data["counts"][test].astype(np.float32).tolil()
    counts[0] = 0
    a = ad.AnnData(X=counts.tocsr(), obs=pd.DataFrame(index=list(map(str, data["cells"][test]))),
                   var=pd.DataFrame(index=list(data["genes"])))
    a.write_h5ad(tmp_path / "cells.h5ad")
    base = ["predict", "--model", str(smoke_export["model"]), "--input", str(tmp_path / "cells.h5ad"), "--no-novelty"]
    (tmp_path / "sample.v1_summary.csv.gz").write_text("stale")
    for name in ("sample.v1.csv.gz", "sample.v2.csv"):
        cli.main(base + ["--output", str(tmp_path / name)])
        assert "cells without counts in the model's genes (sent to review): 1" in capsys.readouterr().out
    for stem, name in (("sample.v1", "sample.v1.csv.gz"), ("sample.v2", "sample.v2.csv")):
        info = json.loads((tmp_path / f"{stem}.json").read_text())
        assert info["output"] == str(tmp_path / name) and info["cells_without_counts"] == 1
    assert not (tmp_path / "sample.v1_summary.csv.gz").exists() and not (tmp_path / "sample.json").exists()
    with pytest.raises(SystemExit) as stop:
        cli.main(base + ["--output", str(tmp_path / "calls.json")])
    assert stop.value.code == 2 and "--output must be a .csv or .csv.gz file" in capsys.readouterr().err
    assert not (tmp_path / "calls.json").exists()


def test_an_input_without_x_names_layer_and_raw(toy_adata, tmp_path):
    import anndata as ad

    from rarebit.bundle import read_input

    a = ad.AnnData(obs=toy_adata.obs.copy(), var=toy_adata.var.copy())
    a.layers["counts"] = toy_adata.X.copy()
    a.write_h5ad(tmp_path / "layer_only.h5ad")
    with pytest.raises(InputError, match=r"X .*--layer.*--use-raw"):  # it used to fail inside scipy
        read_input(tmp_path / "layer_only.h5ad")
    counts, genes, cells, _ = read_input(tmp_path / "layer_only.h5ad", layer="counts")
    assert counts.shape == toy_adata.shape


def test_the_novelty_reference_keeps_a_threshold_cell_named_na(toy_adata, tmp_path):
    """Export used to read a threshold cell named "NA" as missing, so the novelty reference lost its library call."""
    from rarebit import harness
    from rarebit.bundle import REFERENCE_FILE, export_bundle
    from rarebit.library import select_library
    from rarebit.prepare import prepare_dataset
    from rarebit.stacked_cvae.splits import grouped_roles

    a = toy_adata.copy()
    donor = grouped_roles(a.obs["donor"])["outer_folds"][0]["threshold"][0]
    names = list(a.obs_names)
    names[int(np.flatnonzero(a.obs["donor"].astype(str) == donor)[0])] = "NA"
    a.obs_names = names
    contract = prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run)] + TRAIN_ARGS)
    select_library(contract, {"a": run}, tmp_path / "library", families=FAMILIES)
    export_bundle(contract, {"a": run}, tmp_path / "library", tmp_path / "model", log=_quiet)
    nov = pd.read_csv(run / "fold_00" / "novelty.csv.gz", dtype={"cell_barcode": str}, keep_default_na=False)
    threshold = nov[nov.role == "threshold"].cell_barcode.tolist()
    calls = np.load(tmp_path / "model" / "fold_00" / REFERENCE_FILE)["library_call"]
    assert "NA" in threshold and len(calls) == len(threshold)
    assert calls[threshold.index("NA")] >= 0 and (calls >= 0).all()


# Saved MLP weights, weight recovery, ``rarebit export`` and ``rarebit predict`` (CPU, toy data).


MLP_FAMILIES = ["e7", "e8gate"]
SEEDS = (1, 2)


@pytest.fixture(scope="module")
def run(smoke_runs, tmp_path_factory):
    """A copy of smoke run "a" with MLP members (and weights) written into it."""
    from rarebit.mlp_members import train_members

    path = tmp_path_factory.mktemp("predict") / "run"
    shutil.copytree(smoke_runs["a"], path)
    return path


@pytest.fixture(scope="module")
def with_members(run, toy_contract):
    from rarebit.mlp_members import train_members

    train_members(toy_contract, run, None, families=MLP_FAMILIES, device="cpu", seeds=SEEDS, log=_quiet)
    return run


@pytest.fixture(scope="module", params=["mlp", "checkpoint"])
def exported(request, with_members, toy_contract, tmp_path_factory):
    """Two libraries (MLP members only; CVAE and encoder members only), each exported."""
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    families = MLP_FAMILIES if request.param == "mlp" else ["former", "raw", "encoder"]
    root = tmp_path_factory.mktemp(f"lib_{request.param}")
    select_library(toy_contract, {"a": with_members}, root / "library", families=families)
    report = export_bundle(toy_contract, {"a": with_members}, root / "library", root / "model", log=_quiet)
    return dict(kind=request.param, library=root / "library", model=root / "model", report=report,
                run=with_members)


def _test_cells(contract, run, outer="fold_00"):
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    data = load_benchmark(contract)
    role = next(r for r in json.loads((run / "donor_roles.json").read_text())["outer_folds"] if r["outer"] == outer)
    test = indices(data, role["test"])
    return data, test


def _stored(library):
    return pd.read_csv(library / "library_predictions.csv.gz", dtype=str, keep_default_na=False)


def test_weights_do_not_change_predictions(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import WEIGHTS, WEIGHTS_META, load_weights, train_members

    out = {}
    for mode in ("none", "final"):
        out[mode] = tmp_path / mode
        train_members(toy_contract, smoke_runs["a"], out[mode], families=MLP_FAMILIES, device="cpu", seeds=SEEDS,
                      weights=mode, log=_quiet)
    n_final = 0
    for path in sorted(out["none"].rglob("predictions.npz")):
        rel = path.relative_to(out["none"])
        a, b = np.load(path), np.load(out["final"] / rel)
        assert np.array_equal(a["probability"], b["probability"]) and np.array_equal(a["rows"], b["rows"])
        assert not (path.parent / WEIGHTS).exists()
        saved = (out["final"] / rel).parent
        assert (saved / WEIGHTS).exists() == (rel.parent.name == "final")
        if rel.parent.name == "final":
            n_final += 1
            meta = json.loads((saved / WEIGHTS_META).read_text())
            assert meta["reload_check"]["equal"] and meta["provenance"]["source_sha256"]
            model, _ = load_weights(saved)
            assert sum(p.numel() for p in model.parameters()) > 0
    assert n_final == len(MLP_FAMILIES) * len(SEEDS)


def test_recover_weights(smoke_runs, toy_contract, tmp_path):
    from rarebit.mlp_members import RECOVERY, WEIGHTS, recover_weights, train_members

    out = tmp_path / "m"
    train_members(toy_contract, smoke_runs["a"], out, families=MLP_FAMILIES, device="cpu", seeds=SEEDS, weights="none",
                  log=_quiet)
    report = recover_weights(toy_contract, smoke_runs["a"], out, families=MLP_FAMILIES, device="cpu", log=_quiet)
    assert len(report["fits"]) == len(MLP_FAMILIES) * len(SEEDS) and all(f["equal"] for f in report["fits"])
    assert len(list(out.rglob(WEIGHTS))) == len(MLP_FAMILIES) * len(SEEDS)
    assert json.loads((out / RECOVERY).read_text())["fits"] == report["fits"]
    # a fit whose stored predictions differ gets no weights
    victim = next(out.rglob("final/predictions.npz"))
    (victim.parent / WEIGHTS).unlink()
    z = dict(np.load(victim))
    z["probability"] = z["probability"].copy()
    z["probability"][0, 0] += 1e-3
    np.savez_compressed(victim, **z)
    again = recover_weights(toy_contract, smoke_runs["a"], out, families=MLP_FAMILIES, device="cpu", log=_quiet)
    bad = [f for f in again["fits"] if not f["equal"]]
    assert len(bad) == 1 and not (victim.parent / WEIGHTS).exists()


def test_library_writes_settings(exported):
    s = json.loads((exported["library"] / "library_settings.json").read_text())
    assert s["families"] == json.loads((exported["library"] / "library_pool.json").read_text())["families"]
    assert s["calibration"] == "every_donor_bound" and s["provenance"]["source_sha256"]


def test_export_reproduces_the_library(exported):
    from rarebit.bundle import Bundle

    report = exported["report"]
    assert report["exported"] and not report["refused"]
    for outer in report["exported"]:
        rec = report["folds"][outer]
        assert rec["same_selection"] and rec["calibration_round_trip_exact"] and rec["bundle_frame_equal"]
        assert rec["library"]["cells_differing"] == 0 and rec["library"]["max_abs_probability_difference"] <= 1e-12
        fold = Bundle(exported["model"]).fold(outer)
        kinds = {m["kind"] for m in fold["members"]}
        assert kinds == ({"mlp"} if exported["kind"] == "mlp" else {"checkpoint"})


def test_predict_from_stored_member_probabilities_is_exact(exported, toy_contract):
    """Predict's blend and frame, fed the stored member probabilities, give the library's frame exactly."""
    from rarebit.bundle import Bundle, as_written, compare_frames, frame_from_members

    bundle = Bundle(exported["model"])
    data, test = _test_cells(toy_contract, exported["run"])
    fold = bundle.fold("fold_00")
    per_seed = {}
    for m in fold["members"]:
        per_seed[m["key"]] = []
        for sd in m["seeds"]:
            z = np.load(exported["run"] / "fold_00" / m["family"] / sd / "final" / "predictions.npz")
            p = np.full((len(data["y"]), z["probability"].shape[1]), np.nan, dtype=np.float32)
            p[z["rows"]] = z["probability"]
            per_seed[m["key"]].append(p[test])
    frame = frame_from_members(bundle, fold, per_seed, data["cells"][test], data["donors"][test])
    cmp = compare_frames(as_written(frame), _stored(exported["library"]), bundle.classes)
    assert cmp["cells_differing"] == 0 and cmp["max_abs_probability_difference"] <= 1e-12


def test_predict_round_trip(exported, toy_contract):
    """Predict from counts reproduces the stored library frame up to near ties (CPU)."""
    from rarebit.bundle import Bundle, check_against_stored, predict_cells

    bundle = Bundle(exported["model"])
    data, test = _test_cells(toy_contract, exported["run"])
    long, info = predict_cells(bundle, data["counts"][test], data["genes"], data["cells"][test],
                               data["donors"][test], folds="fold_00", novelty=False, log=_quiet)
    fold = bundle.fold("fold_00")
    res = check_against_stored(long.drop(columns="fold"), _stored(exported["library"]), bundle.classes,
                               bundle.parent_by_class, fold["cal"])
    assert res["cells"] == len(test)
    assert res["differing_not_near_tie"] == 0 and res["max_abs_probability_difference"] <= 5e-5


def test_inputs(exported, toy_contract, tmp_path):
    """Gene order and extra genes do not matter; missing, duplicated and fractional inputs are errors."""
    import anndata as ad
    from scipy import sparse

    from rarebit.bundle import Bundle, predict_cells, read_input

    bundle = Bundle(exported["model"])
    data, test = _test_cells(toy_contract, exported["run"])
    counts = sparse.csr_matrix(data["counts"][test], dtype=np.float32)
    genes = pd.Index(data["genes"])
    base, _ = predict_cells(bundle, counts, genes, data["cells"][test], folds="fold_00", log=_quiet)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(genes))
    extra = sparse.csr_matrix(rng.poisson(1.0, size=(len(test), 50)).astype(np.float32))
    shuffled = sparse.hstack([counts[:, order], extra]).tocsr()
    names = list(genes[order]) + [f"EXTRA{i}" for i in range(50)]
    again, _ = predict_cells(bundle, shuffled, names, data["cells"][test], folds="fold_00", log=_quiet)
    pd.testing.assert_frame_equal(base, again)
    # the same counts read from an .h5ad, from X, a layer and raw, and with 1e-6 added
    a = ad.AnnData(X=shuffled.copy(), obs=pd.DataFrame(index=list(map(str, data["cells"][test]))),
                   var=pd.DataFrame(index=names))
    a.layers["counts"] = shuffled.copy()
    a.raw = a.copy()
    noisy = a.copy()
    noisy.X = noisy.X.copy()
    noisy.X.data = noisy.X.data + 1e-6
    a.write_h5ad(tmp_path / "x.h5ad")
    noisy.write_h5ad(tmp_path / "noisy.h5ad")
    for path, kw in [("x.h5ad", {}), ("x.h5ad", dict(layer="counts")), ("x.h5ad", dict(use_raw=True)),
                     ("noisy.h5ad", {})]:
        c, g, cells, _ = read_input(tmp_path / path, **kw)
        got, _ = predict_cells(bundle, c, g, cells, folds="fold_00", log=_quiet)
        pd.testing.assert_frame_equal(base, got)
    fold = bundle.fold("fold_00")
    member = fold["members"][0]
    folder = exported["model"] / "fold_00" / "members" / member["run"] / member["family"] / member["seeds"][0]
    if member["kind"] == "mlp":
        panel = json.loads((folder / "weights.json").read_text())["genes"]
    else:
        import torch

        panel = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)["genes"]
    drop = genes.get_loc(panel[0])
    keep = [i for i in range(len(genes)) if i != drop]
    with pytest.raises(ValueError, match="panel genes are not in the input"):
        predict_cells(bundle, counts[:, keep], genes[keep], data["cells"][test], folds="fold_00", log=_quiet)
    with pytest.raises(ValueError, match="unique"):
        predict_cells(bundle, counts, list(genes[:-1]) + [genes[0]], data["cells"][test], folds="fold_00",
                      log=_quiet)
    half = a.copy()
    half.X = half.X.copy().astype(np.float32)
    half.X.data[0] = 0.5
    half.write_h5ad(tmp_path / "half.h5ad")
    with pytest.raises(ValueError, match="raw integer counts"):
        read_input(tmp_path / "half.h5ad")
    dup = a.copy()
    dup.var_names = names[:-1] + [names[0]]
    dup.write_h5ad(tmp_path / "dup.h5ad")
    with pytest.raises(ValueError, match="unique"):
        read_input(tmp_path / "dup.h5ad")


def test_predict_command_creates_output_folder(exported, toy_contract, tmp_path):
    """`rarebit predict` writes into an output folder that does not exist yet (as in the README quick start)."""
    import anndata as ad

    from rarebit import cli

    data, test = _test_cells(toy_contract, exported["run"])
    a = ad.AnnData(X=data["counts"][test].astype(np.float32),
                   obs=pd.DataFrame({"donor": data["donors"][test]}, index=list(map(str, data["cells"][test]))),
                   var=pd.DataFrame(index=list(data["genes"])))
    a.write_h5ad(tmp_path / "cells.h5ad")
    out = tmp_path / "new" / "folder" / "calls.csv.gz"
    cli.main(["predict", "--model", str(exported["model"]), "--input", str(tmp_path / "cells.h5ad"),
              "--donor-key", "donor", "--fold", "fold_00", "--no-novelty", "--output", str(out)])
    calls = pd.read_csv(out)
    assert len(calls) == len(test) and (out.parent / "calls.json").exists()


def test_manifest_mismatch(exported, tmp_path):
    from rarebit.bundle import Bundle

    copy = tmp_path / "model"
    shutil.copytree(exported["model"], copy)
    path = copy / "fold_00" / "calibration.json"
    path.write_text(path.read_text().replace("0", "1", 1))
    with pytest.raises(ValueError, match="changed since export"):
        Bundle(copy).fold("fold_00")


def test_novelty_and_summary(exported, toy_contract):
    """Predict's novelty score matches the run's (when the run has one), and the all-folds summary."""
    from rarebit.bundle import Bundle, predict_cells, summarize_folds

    bundle = Bundle(exported["model"])
    data, test = _test_cells(toy_contract, exported["run"])
    long, info = predict_cells(bundle, data["counts"][test], data["genes"], data["cells"][test], folds="all",
                               keep_components=True, log=_quiet)
    stored_path = exported["run"] / "fold_00" / "novelty.csv.gz"
    if stored_path.exists() and bundle.fold("fold_00")["novelty"]:
        assert info["novelty"] == "computed"
        stored = pd.read_csv(stored_path, dtype={"cell_barcode": str}, float_precision="round_trip")
        stored = stored[stored.role == "test"].set_index("cell_barcode").loc[long.cell_barcode.astype(str)]
        np.testing.assert_allclose(long["pmax_stack"], stored["pmax_stack"], atol=1e-5)
        np.testing.assert_allclose(long["latent"], stored["latent"], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(long["residual"], stored["residual"].astype(np.float32), rtol=1e-4, atol=1e-4)
        same = (long["novelty_flag_5pct"].astype(bool).to_numpy() == stored["novelty_flag_5pct"].to_numpy())
        assert same.mean() >= 0.95
        # the within-type score uses the library's call, like the library table's
        fold0 = long[long.fold == "fold_00"].set_index("cell_barcode")
        lib = _stored(exported["library"]).set_index("cell_barcode").loc[fold0.index]
        a = fold0["novelty_within_type"].to_numpy(float)
        b = pd.to_numeric(lib["novelty_within_type"], errors="coerce").to_numpy(float)
        both = ~np.isnan(a) & ~np.isnan(b)
        assert (np.isnan(a) == np.isnan(b)).mean() >= 0.95 and both.any()
        assert (np.abs(a - b)[both] <= 0.05).mean() >= 0.95
    summary = summarize_folds(long)
    assert len(summary) == len(test) and (summary["folds_giving_it"] <= summary["folds"]).all()


def test_duplicate_cell_names_are_refused(exported, toy_contract):
    from rarebit.bundle import predict_cells

    data, test = _test_cells(toy_contract, exported["run"])
    cells = data["cells"][test].copy()
    cells[1] = cells[0]
    with pytest.raises(ValueError, match="cell names must be unique"):
        predict_cells(exported["model"], data["counts"][test], data["genes"], cells, device="cpu", log=_quiet)


def test_export_again_replaces_changed_files(exported, toy_contract, tmp_path):
    """Exporting into a folder that holds an older export replaces a checkpoint that differs."""
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.provenance import sha256

    model = tmp_path / "model"
    shutil.copytree(exported["model"], model)
    stale = next(model.rglob("checkpoint.pt"))  # a selected CVAE, or one the novelty score uses
    original = sha256(stale)
    stale.write_bytes(b"an older checkpoint")
    export_bundle(toy_contract, {"a": exported["run"]}, exported["library"], model, log=_quiet)
    assert sha256(stale) == original
    bundle = Bundle(model)
    for outer in bundle.folds:
        bundle.fold(outer)  # every file matches the fold's new manifest
