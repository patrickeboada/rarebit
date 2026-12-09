"""The command line and rarebit run's config: option and input checks, devices and threads, messages and progress."""

import inspect
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from rarebit import InputError, MismatchError
from rarebit.devices import cuda_usable, resolve_device
from rarebit.errors import MissingInputError


# The command line: option helpers, config checks, error messages and progress output (no training).


ROOT = Path(__file__).resolve().parents[1]


def test_named_dirs_and_lists():
    from rarebit.cli import csv_list, named_dirs

    assert named_dirs(["a=runs/a", "b=x=y"], "--run") == {"a": "runs/a", "b": "x=y"}
    for bad in (["base"], ["=runs/a"], ["a="], ["a=x", "a=y"]):
        with pytest.raises(SystemExit):
            named_dirs(bad, "--run")
    assert csv_list("e7,,e8,") == ["e7", "e8"]


def test_calibration_choices_match_the_release_rules():
    from rarebit.cli import CALIBRATION_CHOICES
    from rarebit.release import CALIBRATIONS

    assert sorted(CALIBRATION_CHOICES) == sorted(CALIBRATIONS)


def test_config_check():
    from rarebit.cli import check_config

    for path in (ROOT / "configs" / "toy.json", ROOT / "examples" / "rare_type_demo" / "config.json"):
        check_config(json.loads(path.read_text()))  # the shipped configs pass
    toy = json.loads((ROOT / "configs" / "toy.json").read_text())
    for bad, message in [(dict(toy, max_step=5), "max_step"), (dict(toy, train=dict(toy["train"], epoch=3)), "epoch"),
                         (dict(toy, prepare=dict(toy["prepare"], label=1)), "prepare.label"),
                         ({"output_dir": "x", "library": {}}, "either"), (dict(toy, dataset_contract="c"), "either")]:
        with pytest.raises(SystemExit, match=message):
            check_config(bad)


def test_user_errors_end_the_command_without_a_traceback(smoke_runs, toy_contract, tmp_path):
    from rarebit.cli import main

    with pytest.raises(SystemExit, match="exists: pass --resume"):
        main(["train", "--dataset-contract", str(toy_contract), "--output-dir", str(smoke_runs["a"])])
    with pytest.raises(SystemExit, match="--dataset-contract .*: no such file"):
        main(["train", "--dataset-contract", str(tmp_path / "nope.json"), "--output-dir", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


def test_progress_records_go_to_the_rarebit_logger(capsys):
    import logging

    from rarebit.logs import LOGGER, configure_logging, log

    saved = LOGGER.handlers[:], LOGGER.level, LOGGER.propagate
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.NOTSET)
    LOGGER.propagate = True
    try:
        log("quiet", n=1)  # from Python, quiet until configured
        assert capsys.readouterr().out == ""
        configure_logging()
        configure_logging()  # a second call adds nothing
        log("shown", n=1)
        assert capsys.readouterr().out == '{"event": "shown", "n": 1}\n'
    finally:
        LOGGER.handlers[:] = saved[0]
        LOGGER.setLevel(saved[1])
        LOGGER.propagate = saved[2]


# The command line: rarebit run's config and prepare section, the members options, and missing inputs (no training: the
# training functions are replaced by stubs that record their arguments).


def toy_config():
    return json.loads((ROOT / "configs" / "toy.json").read_text())


def record(monkeypatch, module, name, result=None):
    """Replace module.name by a stub that records its arguments and returns result."""
    calls = []
    monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append((args, kwargs)) or result)
    return calls


@pytest.fixture
def run_folder(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "donor_roles.json").write_text(json.dumps({"outer_folds": []}))
    return run


def test_config_check_sections_library_and_values():
    from rarebit.cli import check_config

    toy = toy_config()
    for bad, message in [([toy], "expected a JSON object"),
                         (dict(toy, train=None), "'train' must be a JSON object"),
                         (dict(toy, prepare="toy/toy.h5ad"), "'prepare' must be a JSON object"),
                         (dict(toy, library={}), "'library' must map each run name"),
                         (dict(toy, library=["base"]), "'library' must map each run name"),
                         (dict(toy, library={"_doc": "comment", "base": []}), "cannot start with '_'"),
                         (dict(toy, library={"base": "--no-stress"}), "'base' must map to a list"),
                         (dict(toy, library={"base": [1]}), "'base' must map to a list"),
                         (dict(toy, library={"library": []}), "cannot name a run folder"),
                         (dict(toy, library={"": []}), "cannot name a run folder"),
                         (dict(toy, library={"a/b": []}), "cannot name a run folder"),
                         (dict(toy, train=dict(toy["train"], flags="--no-stress")), "train.flags must be a list"),
                         (dict(toy, output_dir=None), "'output_dir' must be a path"),
                         (dict(toy, max_steps="20"), "'max_steps' must be a whole number"),
                         (dict(toy, max_steps=True), "'max_steps' must be a whole number"),
                         (dict(toy, mlp_members="no"), "'mlp_members' must be true or false"),
                         (dict(toy, calibration="every_donor"), "'calibration' must be one of"),
                         (dict(toy, former_runs=["bse"]), "'former_runs' must list runs of the library")]:
        with pytest.raises(SystemExit, match=message):
            check_config(bad)
    check_config(dict(toy, max_steps=5, mlp_members=False, calibration="held_out", former_runs=["base"]))


def test_config_check_refuses_what_rarebit_prepare_refuses():
    from rarebit.cli import check_config

    toy = toy_config()
    prepare = toy["prepare"]
    for section, message in [({k: v for k, v in prepare.items() if k != "label_key"},
                              r"config: prepare: missing required keys \['label_key'\]"),
                             (dict(prepare, layer="counts", use_raw=True), "--use-raw: not allowed with .*--layer"),
                             (dict(prepare, layer=["counts", "spliced"]), "layer takes one value"),
                             (dict(prepare, use_raw="yes"), "use_raw is a switch"),
                             (dict(prepare, min_cells_per_class=2.5), "invalid int value"),
                             (dict(prepare, exclude_label=[["Doublet"]]), "exclude_label takes a value or a list"),
                             (dict(prepare, parents=["toy/toy_parents.json"]), "parents takes a path or a mapping")]:
        with pytest.raises(SystemExit, match=message):
            check_config(dict(toy, prepare=section))
    check_config(dict(toy, prepare=dict(prepare, exclude_label="Doublet", keep_obs=["donor"], use_raw=False,
                                        layer=None, parents={"TypeA": "Group1"}, _note="a comment")))


def test_config_prepare_takes_whole_number_floats():
    """JSON may write 20 as 20.0: a whole-number option takes it as 20 (2.5 is still refused, above)."""
    from rarebit.cli import _prepare_args, check_config

    toy = toy_config()
    section = json.loads(json.dumps(dict(toy["prepare"], min_cells_per_class=20.0)))
    check_config(dict(toy, prepare=section))
    value = _prepare_args(section).min_cells_per_class
    assert value == 20 and type(value) is int


def test_run_config_prepare_section_parses_as_rarebit_prepare(toy_adata, tmp_path, monkeypatch):
    from rarebit import cli, harness

    def stop(args):
        raise SystemExit("stopped before training")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harness, "main", stop)
    toy_adata.write_h5ad("toy.h5ad")
    prepare = {"input": "toy.h5ad", "output_dir": "dataset", "label_key": "cell_type", "donor_key": "donor",
               "exclude_label": "TypeD", "keep_obs": "cell_type", "parents": toy_adata.uns["toy_parents"]}
    Path("cfg.json").write_text(json.dumps({"prepare": prepare, "output_dir": "runs", "library": {"base": []}}))
    with pytest.raises(SystemExit, match="stopped before training"):
        cli.main(["run", "cfg.json"])
    contract = json.loads(Path("dataset/dataset_contract.json").read_text())
    assert contract["classes"] == ["TypeA", "TypeB", "TypeC"]  # TypeD, not its letters
    assert contract["parent_by_class"] == {"TypeA": "Group1", "TypeB": "Group1", "TypeC": "Group2"}
    assert "cell_type" in ad.read_h5ad("dataset/counts.h5ad").obs


def test_run_config_file_problems(tmp_path):
    from rarebit import cli

    with pytest.raises(SystemExit, match="none.json: no such file"):
        cli.main(["run", str(tmp_path / "none.json")])
    (tmp_path / "broken.json").write_text('{"output_dir": ')
    with pytest.raises(SystemExit, match="not valid JSON"):
        cli.main(["run", str(tmp_path / "broken.json")])


def test_members_passes_families_device_and_weights_as_given(toy_contract, run_folder, tmp_path, monkeypatch):
    from rarebit import cli, member_variants, mlp_members

    variant = record(monkeypatch, member_variants, "train_variant")
    members = record(monkeypatch, mlp_members, "train_members")
    recover = record(monkeypatch, mlp_members, "recover_weights", {"fits": []})
    base = ["members", "--contract", str(toy_contract), "--run", str(run_folder)]
    arm = base + ["--output-dir", str(tmp_path / "arm"), "--arm", "K1"]
    cli.main(arm)
    cli.main(arm + ["--families", "gate", "--device", "cpu"])
    assert [kwargs["families"] for _, kwargs in variant] == [None, ["gate"]]  # None: the arm's own families
    assert [kwargs["device"] for _, kwargs in variant] == [None, "cpu"]
    cli.main(base)
    cli.main(base + ["--recover-weights"])
    (_, kwargs), = members
    assert kwargs["families"] == ["e7", "e8", "gate", "e8gate"] and kwargs["weights"] == "final"
    assert kwargs["device"] is None and recover[0][1]["device"] is None  # auto, or each fit's own device


def test_member_families_default_matches_the_package():
    from rarebit.cli import MEMBER_FAMILIES, csv_list
    from rarebit.mlp_members import MLP_FAMILIES

    assert csv_list(MEMBER_FAMILIES) == list(MLP_FAMILIES)


def test_members_refuses_what_an_arm_would_ignore(toy_contract, run_folder, tmp_path, monkeypatch):
    from rarebit import cli, member_variants

    variant = record(monkeypatch, member_variants, "train_variant")
    base = ["members", "--contract", str(toy_contract), "--run", str(run_folder), "--output-dir", str(tmp_path / "x")]
    for extra, message in [(["--arm", "b0"], "'b0': not an arm; the arms are B0, S1, "),
                           (["--arm", "Z9"], "'Z9': not an arm"),
                           (["--arm", "B0", "--recover-weights"], "do not apply with --arm"),
                           (["--arm", "B0", "--weights", "final"], "do not apply with --arm"),
                           (["--arm", "B0", "--families", ","], "name at least one family")]:
        with pytest.raises(SystemExit, match=message):
            cli.main(base + extra)
    assert variant == []


def test_folds_needs_at_least_one_fold(toy_contract, run_folder, tmp_path, monkeypatch):
    from rarebit import bundle, cli, mlp_members, novelty

    calls = [record(monkeypatch, mlp_members, "train_members"), record(monkeypatch, novelty, "run_novelty", []),
             record(monkeypatch, bundle, "export_bundle", {"exported": [], "refused": []})]
    common = ["--contract", str(toy_contract), "--folds"]
    for argv in (["members", "--run", str(run_folder)], ["novelty", "--run", str(run_folder)],
                 ["export", "--run", f"a={run_folder}", "--library", str(tmp_path), "--output", str(tmp_path / "m")]):
        with pytest.raises(SystemExit) as stop:
            cli.main(argv + common)
        assert stop.value.code == 2  # a usage error: before, members trained no fold and novelty every fold
    assert calls == [[], [], []]


def test_members_and_novelty_need_a_run_folder(toy_contract, tmp_path):
    from rarebit import cli

    missing = tmp_path / "no_run"
    for command in ("members", "novelty"):
        with pytest.raises(SystemExit, match="no_run: no donor_roles.json"):
            cli.main([command, "--contract", str(toy_contract), "--run", str(missing)])
    assert not missing.exists()  # members used to create it (the output defaults to the run)
    with pytest.raises(MissingInputError, match="--contract .*: no such file"):
        cli._members(["--contract", str(tmp_path / "none.json"), "--run", str(missing)])


def test_prepare_missing_files(toy_adata, tmp_path):
    from rarebit import cli

    toy_adata.write_h5ad(tmp_path / "toy.h5ad")
    base = ["--output-dir", str(tmp_path / "dataset"), "--label-key", "cell_type", "--donor-key", "donor"]
    with pytest.raises(SystemExit, match="rarebit prepare: --input .*none.h5ad: no such file"):
        cli.main(["prepare", "--input", str(tmp_path / "none.h5ad")] + base)
    with pytest.raises(MissingInputError):
        cli._prepare(["--input", str(tmp_path / "none.h5ad")] + base)
    with pytest.raises(SystemExit, match="parents.json: no such file"):
        cli.main(["prepare", "--input", str(tmp_path / "toy.h5ad"), "--parents", str(tmp_path / "parents.json")] + base)
    assert not (tmp_path / "dataset").exists()


def test_predict_names_a_missing_donor_column(toy_adata, tmp_path, monkeypatch):
    from rarebit import bundle, cli

    def no_prediction(*args, **kwargs):
        raise AssertionError("predicted")

    monkeypatch.setattr(bundle, "Bundle", lambda folder: None)  # no model is read before the checks
    monkeypatch.setattr(bundle, "predict_cells", no_prediction)
    toy_adata.write_h5ad(tmp_path / "cells.h5ad")
    base = ["predict", "--model", str(tmp_path / "model"), "--output", str(tmp_path / "calls.csv.gz")]
    with pytest.raises(SystemExit, match=r"--donor-key 'patient' is not an obs column; obs columns: \['cell_type'"):
        cli.main(base + ["--input", str(tmp_path / "cells.h5ad"), "--donor-key", "patient"])
    with pytest.raises(SystemExit, match="--input .*none.h5ad: no such file"):
        cli.main(base + ["--input", str(tmp_path / "none.h5ad")])


def test_release_and_suspects_name_a_missing_file(toy_contract, tmp_path):
    from rarebit import cli

    with pytest.raises(SystemExit, match="rarebit release: --roles .*roles.json: no such file"):
        cli.main(["release", "--contract", str(toy_contract), "--roles", str(tmp_path / "roles.json"),
                  "--predictions", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="rarebit suspects: --predictions .*calls.csv.gz: no such file"):
        cli.main(["suspects", "--contract", str(toy_contract), "--predictions", str(tmp_path / "calls.csv.gz"),
                  "--output", str(tmp_path / "suspects.csv")])
    assert not (tmp_path / "out").exists()


# Options and inputs that cannot be used are refused with a message, before anything is written: library and clean
# (max_steps, run folders), --folds of novelty and members, suspects (method, repeated cells, withheld class, test
# condition) and prepare (no X) (CPU, seconds).


QUIET = dict(log=lambda *a: None)


def test_library_and_clean_refuse_max_steps_under_1(smoke_runs, toy_contract, tmp_path):
    from rarebit.library import clean_folds, select_library

    for steps in (0, -1):
        refused = pytest.raises(InputError, match=re.escape(f"max_steps (--max-steps) must be a whole number of at "
                                                            f"least 1, not {steps}"))
        with refused:
            select_library(toy_contract, smoke_runs, tmp_path / "lib", max_steps=steps)
        with refused:
            clean_folds(toy_contract, smoke_runs, max_steps=steps)
    assert not (tmp_path / "lib").exists()


def test_library_and_clean_name_a_folder_that_is_not_a_run(smoke_runs, toy_contract, tmp_path):
    from rarebit.cli import main
    from rarebit.library import clean_folds, select_library

    (tmp_path / "empty").mkdir()
    for folder, why in (("missing", "no such folder"), ("empty", "no donor_roles.json, so not a `rarebit train` run")):
        runs = {"a": smoke_runs["a"], "b": tmp_path / folder}
        refused = pytest.raises(MissingInputError, match=re.escape(f"run b ({tmp_path / folder}): {why}"))
        with refused:
            select_library(toy_contract, runs, tmp_path / "lib")
        with refused:
            clean_folds(toy_contract, runs)
    assert not (tmp_path / "lib").exists()
    with pytest.raises(SystemExit, match=re.escape(f"rarebit library: run b ({tmp_path / 'missing'}): no such folder")):
        main(["library", "--contract", str(toy_contract), "--run", f"a={smoke_runs['a']}", "--run",
              f"b={tmp_path / 'missing'}", "--output-dir", str(tmp_path / "lib")])


def test_novelty_and_members_refuse_fold_names_the_run_does_not_have(smoke_runs, toy_contract, tmp_path):
    from rarebit.cli import main
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import recover_weights, train_members
    from rarebit.novelty import run_novelty

    run = smoke_runs["a"]
    folds = [f"fold_{i:02d}" for i in range(8)]
    refused = pytest.raises(InputError, match=re.escape(f"folds (--folds) ['fold_0'] are not outer folds of {run}; "
                                                        f"its folds are {folds}"))
    with refused:
        run_novelty(toy_contract, run, tmp_path / "novelty", folds=["fold_0"], device="cpu", **QUIET)
    one = dict(families=["e7"], seeds=(1,), folds=["fold_00", "fold_0"], device="cpu", **QUIET)
    with refused:
        train_members(toy_contract, run, tmp_path / "members", **one)
    with refused:
        train_variant(toy_contract, run, tmp_path / "variant", "B0", **one)
    with refused:
        recover_weights(toy_contract, run, tmp_path / "recovered", families=["e7"], folds=["fold_0"], device="cpu",
                        **QUIET)
    for command in ("novelty", "members"):
        with pytest.raises(SystemExit, match=re.escape(f"rarebit {command}: folds (--folds) ['fold_0']")):
            main([command, "--contract", str(toy_contract), "--run", str(run), "--output-dir",
                  str(tmp_path / command), "--device", "cpu", "--folds", "fold_0"])
    assert not [p for p in tmp_path.iterdir()]


def _held_out(data, rows):
    """A table of confident held-out predictions that agree with the labels, for the cells at rows of data."""
    classes = list(data["registry"].classes)
    p = np.full((len(rows), len(classes)), 0.1 / (len(classes) - 1))
    p[np.arange(len(rows)), data["y"][rows]] = 0.9
    table = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    table.insert(0, "cell_barcode", data["cells"][rows])
    return table


def test_suspects_check_the_method_repeated_cells_and_the_withheld_class(toy_contract, tmp_path):
    from rarebit.noise import suspect_report
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract)
    table = _held_out(data, np.arange(len(data["cells"])))
    pd.concat([table.assign(method=m, scenario="clean") for m in ("global_former_raw", "logistic")]).to_csv(
        tmp_path / "run.csv", index=False)
    with pytest.raises(InputError, match=re.escape("method (--method) 'global_former_rwa' is not in ")
                       + ".*" + re.escape("its methods are ['global_former_raw', 'logistic']")):
        suspect_report(toy_contract, tmp_path / "run.csv", method="global_former_rwa")
    report, _ = suspect_report(toy_contract, tmp_path / "run.csv", method="logistic")
    assert len(report) == data["fit_eligible"].sum()
    table.to_csv(tmp_path / "library.csv", index=False)
    with pytest.raises(InputError, match="has no method column, so method"):
        suspect_report(toy_contract, tmp_path / "library.csv", method="logistic")
    with pytest.raises(InputError, match=r"withheld class \(--withheld-class\) 'TypeZ' is not a class of the dataset "
                                         r"contract; its classes are \['TypeA', 'TypeB', 'TypeC', 'TypeD'\]"):
        suspect_report(toy_contract, tmp_path / "library.csv", withheld_class="TypeZ")
    pd.concat([table, table.iloc[[3, 3, 5]]]).to_csv(tmp_path / "repeated.csv", index=False)
    with pytest.raises(InputError, match=re.escape(f"2 cell(s) have more than one row ('{data['cells'][3]}', "
                                                   f"'{data['cells'][5]}'); give one held-out prediction per cell")):
        suspect_report(toy_contract, tmp_path / "repeated.csv")


def test_suspects_score_the_cells_of_the_test_condition(toy_adata, tmp_path):
    """A run trained with --training-condition A --test-condition B predicts the B cells only: those are scored."""
    from rarebit.noise import suspect_report
    from rarebit.prepare import prepare_dataset
    from rarebit.stacked_cvae.datasets import load_benchmark

    a = toy_adata.copy()
    a.obs["stim"] = np.where(np.arange(a.n_obs) % 2, "A", "B")
    contract = prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor", condition_key="stim",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    data = load_benchmark(contract)
    b = np.flatnonzero(data["condition"] == "B")
    _held_out(data, b).to_csv(tmp_path / "test_condition.csv", index=False)
    report, summary = suspect_report(contract, tmp_path / "test_condition.csv")
    assert sorted(report.cell_barcode) == sorted(data["cells"][b[data["fit_eligible"][b]]])
    assert summary["conditions"] == ["B"] and summary["flagged"] == 0
    # every labeled cell of the conditions the table predicts still needs its prediction
    first = b[data["fit_eligible"][b]][0]
    _held_out(data, b[b != first]).to_csv(tmp_path / "one_missing.csv", index=False)
    with pytest.raises(InputError, match="1 labeled cells have no prediction"):
        suspect_report(contract, tmp_path / "one_missing.csv")


def test_prepare_names_the_layer_options_when_x_is_empty(toy_adata, tmp_path):
    import anndata as ad

    from rarebit.prepare import prepare_dataset

    a = ad.AnnData(obs=toy_adata.obs.copy(), var=toy_adata.var.copy(), layers={"counts": toy_adata.X.copy()})
    with pytest.raises(InputError, match=re.escape("adata.X is empty (None): name the layer that holds the raw counts "
                                                   "(--layer, layer=), or read them from adata.raw (--use-raw, "
                                                   "use_raw=True); its layers: ['counts']")):
        prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor")
    assert not (tmp_path / "data").exists()
    assert prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor", layer="counts").is_file()


# Missing dataset files, rarebit members options that were ignored or ended in a traceback, and the archive name inside
# saved weights.


def test_a_missing_contract_or_counts_file_is_named(tmp_path):
    from rarebit.stacked_cvae.datasets import load_benchmark

    with pytest.raises(MissingInputError, match="no such dataset contract"):
        load_benchmark(tmp_path / "missing.json")
    contract = tmp_path / "dataset_contract.json"
    contract.write_text(json.dumps(dict(counts_path="counts.h5ad", counts_sha256="0")))
    with pytest.raises(MissingInputError, match="no such counts file"):
        load_benchmark(contract)


def test_members_seeds_must_be_whole_numbers(tmp_path):
    from rarebit.cli import main

    with pytest.raises(SystemExit, match="--seeds '1,x': give whole numbers"):
        main(["members", "--contract", str(tmp_path / "c.json"), "--run", str(tmp_path / "run"), "--arm", "B0",
              "--output-dir", str(tmp_path / "out"), "--seeds", "1,x"])


def test_members_refuses_weights_with_recover_weights(tmp_path):
    from rarebit.cli import main

    contract, run = tmp_path / "c.json", tmp_path / "run"
    contract.write_text("{}")
    run.mkdir()
    (run / "donor_roles.json").write_text(json.dumps({"outer_folds": []}))
    with pytest.raises(SystemExit, match="--weights does not apply with --recover-weights"):
        main(["members", "--contract", str(contract), "--run", str(run), "--recover-weights", "--weights", "none"])


def test_saved_weights_name_their_archive_as_before(tmp_path):
    """weights.pt is written under its own name (in a temporary folder), so the archive inside it is named weights,
    as before the reload check moved it into place; the file's bytes, and so weights_sha256, stay the same."""
    import zipfile

    import numpy as np
    import torch

    from rarebit.mlp_members import RECIPES, GatedMLP, save_weights

    recipe = RECIPES["e7"]
    torch.manual_seed(0)
    model = GatedMLP(5, 3, recipe["dropout"], recipe["gate"]).eval()
    X = torch.rand(8, 5)
    folder = tmp_path / "final"
    folder.mkdir()
    np.savez_compressed(folder / "predictions.npz", probability=np.zeros((8, 3), np.float32), rows=np.arange(8))
    save_weights(model, folder, X, np.arange(8), family="e7", seed=1, best_epoch=1, classes=["a", "b", "c"],
                 genes=[f"g{i}" for i in range(5)])
    names = zipfile.ZipFile(folder / "weights.pt").namelist()
    assert names and all(name.startswith("weights/") for name in names)
    assert sorted(p.name for p in folder.iterdir()) == ["predictions.npz", "weights.json", "weights.pt"]


# rarebit run: finished runs are reused only with the settings they were trained with, the library pool without the MLP
# members, and config values checked before anything runs (training is replaced by stubs, except in the first test).


TRAIN = {"device": "cpu", "epochs": 2, "gene_budget": 100, "batch_size": 128,
         "flags": ["--no-stress", "--reduced-comparators"]}


def write(path, cfg):
    path.write_text(json.dumps(cfg))
    return str(path)


def test_a_finished_run_is_skipped_only_with_the_settings_it_was_trained_with(toy_adata, toy_contract, tmp_path,
                                                                             monkeypatch, capsys):
    from rarebit import cli, harness
    from rarebit.prepare import prepare_dataset

    cfg = dict(dataset_contract=str(toy_contract), output_dir=str(tmp_path / "runs"), train=TRAIN,
               library={"base": []}, mlp_members=False)
    path = write(tmp_path / "cfg.json", cfg)
    cli.main(["run", path, "--smoke"])
    trained = record(monkeypatch, harness, "main")  # from here on nothing may train
    cli.main(["run", path, "--smoke"])  # the same config skips the finished run
    assert "base: already complete, skipped" in capsys.readouterr().out
    # the same dataset prepared without the marker programs: another dataset contract
    other = prepare_dataset(toy_adata, tmp_path / "other", label_key="cell_type", donor_key="donor",
                            parent_by_class=toy_adata.uns["toy_parents"])
    for change, message in [(dict(train=dict(TRAIN, epochs=3)), "epochs 2 -> 3"),
                            (dict(library={"base": ["--class-balance-mode", "effective_number"]}),
                             "class_balance_mode None -> 'effective_number'"),
                            (dict(dataset_contract=str(other)), "contract_hash '")]:
        with pytest.raises(SystemExit, match=f"base: .* was trained with other settings than this config gives "
                                             f"\\(.*{message}.*\\); use another output_dir"):
            cli.main(["run", write(tmp_path / "changed.json", dict(cfg, **change)), "--smoke"])
    assert trained == []


def test_without_mlp_members_the_library_pools_the_original_members(toy_contract, tmp_path, monkeypatch):
    """"mlp_members": false keeps the original pool even when the runs already hold MLP members."""
    from rarebit import cli, harness, library, mlp_members

    record(monkeypatch, harness, "main")
    members = record(monkeypatch, mlp_members, "train_members")
    selected = record(monkeypatch, library, "select_library")
    cfg = dict(dataset_contract=str(toy_contract), output_dir=str(tmp_path / "runs"), train=TRAIN,
               library={"base": [], "balanced": ["--class-balance-mode", "effective_number"]})
    cli.main(["run", write(tmp_path / "cfg.json", dict(cfg, mlp_members=False))])
    cli.main(["run", write(tmp_path / "cfg.json", cfg)])
    assert len(members) == 2  # the second config trains them
    assert [kwargs["families"] for _, kwargs in selected] == [library.FAMILIES, "auto"]


def test_one_run_without_mlp_members_refuses_the_library_settings():
    from rarebit.cli import check_config

    toy = {k: v for k, v in toy_config().items() if k != "max_steps"}
    single = dict(toy, library={"base": []}, mlp_members=False)
    for key, value in [("max_steps", 5), ("calibration", "held_out"), ("former_runs", ["base"])]:
        with pytest.raises(SystemExit, match=rf"\['{key}'\] would be ignored: one run without the MLP members"):
            check_config(dict(single, **{key: value}))
    check_config(single)
    check_config(dict(single, mlp_members=True, max_steps=5, calibration="held_out", former_runs=["base"]))


def test_max_steps_below_one_is_refused(toy_contract, tmp_path, monkeypatch, capsys):
    from rarebit import cli, library

    for steps in (0, -1, 0.0):
        with pytest.raises(SystemExit, match="'max_steps' must be a whole number of at least 1"):
            cli.check_config(dict(toy_config(), max_steps=steps))
    calls = [record(monkeypatch, library, "select_library"), record(monkeypatch, library, "clean_folds")]
    for argv in (["library", "--output-dir", str(tmp_path / "lib")], ["clean", "--output", str(tmp_path / "c.json")]):
        with pytest.raises(SystemExit) as stop:
            cli.main(argv + ["--contract", str(toy_contract), "--run", f"a={tmp_path}", "--max-steps", "0"])
        assert stop.value.code == 2 and "--max-steps must be at least 1" in capsys.readouterr().err
    assert calls == [[], []]


def test_config_check_parses_every_runs_train_options(toy_contract, tmp_path, monkeypatch):
    """A bad option of the second run stops before the first one trains (it used to stop after it)."""
    from rarebit import cli, harness

    toy = toy_config()
    for bad, message in [(dict(toy, library={"base": [], "balanced": ["--class-balance-mode", "effective"]}),
                          r"library: 'balanced': rarebit train: argument --class-balance-mode: invalid choice"),
                         (dict(toy, library={"base": [], "b": ["--outer-folds"]}),
                          "library: 'b': rarebit train: argument --outer-folds: expected one argument"),
                         (dict(toy, library={"base": [], "b": ["--epochs", "0"]}), "library: 'b': --epochs 0: must be"),
                         (dict(toy, train=dict(toy["train"], flags=["--nostress"])),
                          "train: rarebit train: unrecognized arguments: --nostress"),
                         (dict(toy, train=dict(toy["train"], batch_size="many")),
                          "train: rarebit train: argument --batch-size: invalid int value: 'many'")]:
        with pytest.raises(SystemExit, match=message):
            cli.check_config(bad)
    trained = record(monkeypatch, harness, "main")
    cfg = dict(dataset_contract=str(toy_contract), output_dir=str(tmp_path / "runs"), train=TRAIN,
               library={"base": [], "balanced": ["--class-balance-mode", "effective"]})
    with pytest.raises(SystemExit, match="invalid choice"):
        cli.main(["run", write(tmp_path / "cfg.json", cfg)])
    assert trained == []


def test_whole_number_floats_in_the_train_section_and_max_steps(toy_contract, tmp_path, monkeypatch):
    """JSON may write 10 as 10.0: the train section's numbers and max_steps take it as 10; 2.5 is refused."""
    from rarebit import cli, harness, library

    toy = toy_config()
    cli.check_config(dict(toy, train=dict(toy["train"], epochs=10.0, gene_budget=150.0, batch_size=256.0),
                          max_steps=20.0))
    for bad, message in [(dict(toy, train=dict(toy["train"], epochs=2.5)), "invalid int value: '2.5'"),
                         (dict(toy, max_steps=2.5), "'max_steps' must be a whole number")]:
        with pytest.raises(SystemExit, match=message):
            cli.check_config(bad)
    trained = record(monkeypatch, harness, "main")
    selected = record(monkeypatch, library, "select_library")
    cfg = dict(dataset_contract=str(toy_contract), output_dir=str(tmp_path / "runs"),
               train=dict(TRAIN, epochs=10.0, gene_budget=150.0), library={"base": [], "b": []}, max_steps=5.0,
               mlp_members=False)
    cli.main(["run", write(tmp_path / "cfg.json", cfg)])
    (args, _), _ = trained
    assert args[0][args[0].index("--epochs") + 1] == "10" and args[0][args[0].index("--gene-budget") + 1] == "150"
    steps = selected[0][1]["max_steps"]
    assert steps == 5 and type(steps) is int


# Device names, GPU detection and the CPU thread count (rarebit.devices), and how a run records and keeps them.


class Stop(Exception):
    pass


def stop(*args, **kwargs):
    raise Stop


@pytest.fixture
def gpus(monkeypatch):
    """A pretend machine: GPUs of one architecture and a PyTorch built for some architectures (a ROCm build when hip
    is a version)."""
    def make(count=1, capability=(9, 0), built=("sm_80", "sm_90"), hip=None):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(built))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "a GPU")
        monkeypatch.setattr(torch.version, "hip", hip)
        monkeypatch.delenv("RAREBIT_DEVICE", raising=False)
        cuda_usable.cache_clear()

    yield make
    cuda_usable.cache_clear()


def test_device_names_are_checked_and_written_one_way(gpus):
    gpus(count=2)
    assert [resolve_device(d) for d in ("cuda", "CUDA", " gpu ", "cuda:00", "cuda:01")] == [
        "cuda:0", "cuda:0", "cuda:0", "cuda:0", "cuda:1"]
    assert resolve_device("") == resolve_device("   ") == resolve_device(None) == "cuda:0"  # empty means auto
    for name in ("gpu0", "cuda0", "cuda:", "cuda:-1", "cuda:1.0", "cuda: 1", "garbage", "cpu:0", "xpu"):
        with pytest.raises(InputError, match="not a device; use auto, cpu, gpu, cuda or cuda:N"):
            resolve_device(name)
    for name in ("mps", "MPS", "mps:0"):
        with pytest.raises(InputError, match=r"Apple GPUs \(mps\) are not supported.*torch\.binomial.*use cpu"):
            resolve_device(name)


def test_a_bad_rarebit_device_says_to_fix_or_unset_the_variable(gpus, monkeypatch):
    gpus(count=1)
    for value, problem in [("garbage", "not a device"), ("mps", "Apple GPUs (mps) are not supported"),
                           ("cuda:3", "torch finds 1 CUDA GPU(s)")]:
        monkeypatch.setenv("RAREBIT_DEVICE", value)
        with pytest.raises(InputError) as error:
            resolve_device()
        message = str(error.value)
        assert message.startswith(f"RAREBIT_DEVICE={value!r}: ") and problem in message, message
        # auto reads the variable again, so the advice is to fix or unset it
        assert "fix or unset RAREBIT_DEVICE" in message and "or auto to use a GPU" not in message, message
    monkeypatch.setenv("RAREBIT_DEVICE", "cuda")
    assert resolve_device() == "cuda:0"
    monkeypatch.setenv("RAREBIT_DEVICE", "  ")
    assert resolve_device() == "cuda:0"  # blank means unset


def test_auto_takes_a_rocm_gpu_and_a_build_without_an_architecture_list(gpus):
    gpus(capability=(9, 0), built=("gfx90a", "gfx942"), hip="6.2.41133")  # ROCm lists gfx targets, no sm_
    assert resolve_device() == "cuda:0"
    gpus(capability=(9, 0), built=())  # torch's own check passes an empty list too
    assert resolve_device() == "cuda:0"
    gpus(capability=(9, 0), built=("sm_80",))
    with pytest.warns(UserWarning, match="not among the architectures"):
        assert resolve_device() == "cpu"


def test_the_cpu_fallback_says_whether_pytorch_can_still_run_on_the_gpu(gpus):
    gpus(capability=(12, 0), built=("sm_80", "sm_90", "compute_90"))  # PTX that compiles for the newer GPU
    with pytest.warns(UserWarning, match="--device gpu") as record:
        assert resolve_device() == "cpu"
    assert "cannot run" not in str(record[0].message)
    for capability, built in [((12, 0), ("sm_80", "sm_90")),  # no PTX at all
                              ((8, 0), ("sm_90", "compute_90"))]:  # PTX only for a newer GPU than this one
        gpus(capability=capability, built=built)
        with pytest.warns(UserWarning) as record:
            assert resolve_device() == "cpu"
        message = str(record[0].message)
        assert "This PyTorch cannot run on it" in message and "--device gpu" not in message, message


def test_resolving_a_device_sets_the_thread_count(threads, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "3")
    assert resolve_device("cpu") == "cpu" and torch.get_num_threads() == 3
    for value in ("0", "-2", "two", "1.5"):
        monkeypatch.setenv("RAREBIT_TORCH_THREADS", value)
        with pytest.raises(InputError, match=f"RAREBIT_TORCH_THREADS={value!r}: not a thread count"):
            resolve_device("cpu")
    from rarebit.devices import configure_threads

    monkeypatch.delenv("RAREBIT_TORCH_THREADS")
    assert configure_threads() == 4 and torch.get_num_threads() == 4  # the default


def test_the_members_command_uses_the_same_thread_count(smoke_runs, toy_contract, tmp_path, threads, monkeypatch):
    """rarebit members (and novelty, predict, the arms) set the thread count as rarebit train does."""
    from rarebit.mlp_members import train_members

    torch.set_num_threads(1)
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "3")
    train_members(toy_contract, smoke_runs["a"], tmp_path / "members", families=["e7"], device="cpu", folds=[],
                  log=lambda *a: None)
    assert torch.get_num_threads() == 3


def test_a_run_records_and_keeps_its_thread_count(toy_contract, tmp_path, threads, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)  # settings are written before the first fold
    run = tmp_path / "run"
    args = ["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--device", "cpu", "--smoke"]
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "3")
    with pytest.raises(Stop):
        harness.main(args)
    assert json.loads((run / "run_contract.json").read_text())["torch_threads"] == 3
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "2")
    with pytest.raises(MismatchError, match=r"Resume contract differs in \['torch_threads'\]"):
        harness.main(args + ["--resume"])
    monkeypatch.setenv("RAREBIT_TORCH_THREADS", "3")
    with pytest.raises(Stop):
        harness.main(args + ["--resume"])


def test_a_resume_takes_another_name_of_the_recorded_device(gpus, toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    gpus(count=1)
    monkeypatch.setattr(harness, "run_fold", stop)
    run = tmp_path / "run"
    args = ["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--smoke"]
    with pytest.raises(Stop):
        harness.main(args + ["--device", "cuda"])
    path = run / "run_contract.json"
    for name in ("gpu", "cuda", "cuda:0"):
        settings = json.loads(path.read_text())
        path.write_text(json.dumps(dict(settings, device="cuda")))  # as runs recorded --device cuda before
        with pytest.raises(Stop):
            harness.main(args + ["--device", name, "--resume"])
        assert json.loads(path.read_text())["device"] == "cuda:0"
    with pytest.raises(MismatchError, match=r"\['device'\]"):
        harness.main(args + ["--device", "cpu", "--resume"])


# Device choice: auto takes a CUDA GPU only when the installed PyTorch was built for it, otherwise the CPU; explicit
# devices and RAREBIT_DEVICE are honored; a run records the device it used.


@pytest.fixture
def machine(monkeypatch):
    """A pretend machine: GPUs of one architecture and a PyTorch built for some architectures."""
    def make(count=1, capability=(9, 0), built=("sm_80", "sm_90")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(built))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "a GPU")
        monkeypatch.delenv("RAREBIT_DEVICE", raising=False)
        cuda_usable.cache_clear()

    yield make
    cuda_usable.cache_clear()


def test_auto_takes_a_gpu_pytorch_was_built_for(machine):
    machine(capability=(8, 6), built=("sm_50", "sm_80"))  # same major version: kernels for sm_80 run on sm_86
    assert resolve_device() == resolve_device("auto") == resolve_device(None) == resolve_device("AUTO") == "cuda:0"


def test_auto_takes_the_cpu_without_a_usable_gpu(machine):
    machine(count=0)
    assert resolve_device() == "cpu"
    machine(capability=(12, 0), built=("sm_80", "sm_90", "compute_90"))  # a newer GPU than this PyTorch knows
    with pytest.warns(UserWarning, match="not among the architectures"):
        assert resolve_device() == "cpu"
    assert resolve_device("gpu") == "cuda:0"  # asked for by name, it is used anyway


def test_named_devices(machine):
    machine(count=2)
    assert [resolve_device(d) for d in ("cpu", "CPU", "gpu", "cuda", "cuda:1")] == ["cpu", "cpu", "cuda:0", "cuda:0",
                                                                                     "cuda:1"]
    with pytest.raises(InputError, match="finds 2 CUDA GPU"):
        resolve_device("cuda:2")
    with pytest.raises(InputError, match="not a device"):
        resolve_device("cuda:x")
    machine(count=0)
    with pytest.raises(InputError, match="finds 0 CUDA GPU"):
        resolve_device("gpu")


def test_environment_sets_the_default(machine, monkeypatch):
    machine()
    monkeypatch.setenv("RAREBIT_DEVICE", "cpu")
    assert resolve_device() == resolve_device("auto") == "cpu"
    assert resolve_device("gpu") == "cuda:0"  # a device named in the call wins
    monkeypatch.setenv("RAREBIT_DEVICE", "cuda:3")
    with pytest.raises(InputError, match="RAREBIT_DEVICE"):
        resolve_device()


def test_commands_and_functions_default_to_auto():
    from rarebit import harness
    from rarebit.bundle import predict_cells
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import recover_weights, train_members
    from rarebit.novelty import fold_novelty, run_novelty
    from rarebit.stacked_cvae.options import TrainingOptions

    assert harness.build_parser().parse_args(["--dataset-contract", "c", "--output-dir", "o"]).device == "auto"
    assert TrainingOptions.__dataclass_fields__["device"].default == "auto"
    for function in (predict_cells, train_variant, train_members, fold_novelty, run_novelty):
        assert inspect.signature(function).parameters["device"].default == "auto", function.__name__
    # refits need the device each fit was trained on, which recover_weights reads from the fit records
    assert inspect.signature(recover_weights).parameters["device"].default is None


def test_a_run_records_the_device_it_used(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(harness, "run_fold", stop)  # settings are written before the first fold
    monkeypatch.setenv("RAREBIT_DEVICE", "cpu")
    with pytest.raises(Stop):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path / "run"), "--smoke"])
    assert json.loads((tmp_path / "run" / "run_contract.json").read_text())["device"] == "cpu"
