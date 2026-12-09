"""rarebit train: one fold end to end, its options, the run contract, conditions and the metric tables (CPU)."""

import json
import re
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

import rarebit
from rarebit import InputError, MismatchError
from rarebit.prepare import EXCLUDED

from conftest import TRAIN_ARGS


# End-to-end on CPU: one outer fold of training, the library readout, and the config runner (seconds).


def test_training_predicts_the_held_out_donor(smoke_runs, toy_contract):
    run = smoke_runs["a"]
    manifest = json.loads((run / "execution_manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["n_completed_outer_folds"] == 1
    roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
    pred = pd.read_csv(run / "fold_00" / "predictions.csv.gz")
    methods = {"global_former_raw", "global_former_encoder", "former", "raw", "encoder", "logistic", "centroid"}
    assert methods <= set(pred.method)
    stack = pred[pred.method == "global_former_raw"]
    assert set(stack.donor_id) == set(roles[0]["test"])  # only the held-out donor is predicted
    p = stack[[c for c in stack.columns if c.startswith("p_")]].to_numpy()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)


def test_training_is_deterministic(smoke_runs, toy_contract, tmp_path):
    import rarebit

    # the same settings as the fixture's run, given to the Python entry point as keywords
    again = rarebit.train(toy_contract, tmp_path / "again", device="cpu", epochs=2, gene_budget=100, batch_size=128,
                          no_stress=True, reduced_comparators=True, smoke=True)
    a = pd.read_csv(smoke_runs["a"] / "fold_00" / "predictions.csv.gz")
    b = pd.read_csv(again / "fold_00" / "predictions.csv.gz")
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(rarebit.InputError, match="no option 'epoch'"):
        rarebit.train(toy_contract, tmp_path / "typo", epoch=2)


def test_library_readout(smoke_runs, toy_contract, tmp_path):
    from rarebit.library import select_library

    lib = select_library(toy_contract, smoke_runs, tmp_path / "lib")
    test = json.loads((smoke_runs["a"] / "donor_roles.json").read_text())["outer_folds"][0]["test"]
    data_donors = pd.read_csv(smoke_runs["a"] / "fold_00" / "predictions.csv.gz").query("method == 'raw'")
    assert len(lib) == len(data_donors) and set(lib.donor_id) == set(test)
    sel = pd.read_csv(tmp_path / "lib" / "selected_members_per_fold.csv")
    members = json.loads(sel.members[0])
    assert members and set(members) <= {f"{r}:{f}" for r in "ab" for f in ["former", "raw", "encoder"]}
    assert (tmp_path / "lib" / "combined" / "method_comparison.csv").exists()


def test_config_runner(toy_adata, tmp_path, monkeypatch):
    from rarebit.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "toy").mkdir()
    toy_adata.write_h5ad("toy/toy.h5ad")
    cfg = {"prepare": {"input": "toy/toy.h5ad", "output_dir": "toy/dataset", "label_key": "cell_type",
                       "donor_key": "donor", "parents": toy_adata.uns["toy_parents"]},
           "output_dir": "toy/runs",
           "train": {"device": "cpu", "epochs": 2, "gene_budget": 100, "batch_size": 128,
                     "flags": ["--no-stress", "--reduced-comparators"]},
           "library": {"base": [], "wide": ["--gene-budget", "120"]}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    main(["run", "cfg.json", "--smoke"])
    lib = pd.read_csv(tmp_path / "toy/runs/library/library_predictions.csv.gz")
    assert len(lib) > 0 and lib.cell_barcode.is_unique
    pool = json.loads((tmp_path / "toy/runs/library/library_pool.json").read_text())["families"]
    assert pool == ["former", "raw", "e7", "e8", "gate", "e8gate"]  # the MLP members are the default
    assert (tmp_path / "toy/runs/base/fold_00/e8gate/seed_2718/final/predictions.npz").exists()


def test_config_runner_without_members(toy_adata, tmp_path, monkeypatch):
    from rarebit.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "toy").mkdir()
    toy_adata.write_h5ad("toy/toy.h5ad")
    cfg = {"prepare": {"input": "toy/toy.h5ad", "output_dir": "toy/dataset", "label_key": "cell_type",
                       "donor_key": "donor", "parents": toy_adata.uns["toy_parents"]},
           "output_dir": "toy/runs", "mlp_members": False,
           "train": {"device": "cpu", "epochs": 2, "gene_budget": 100, "batch_size": 128,
                     "flags": ["--no-stress", "--reduced-comparators"]},
           "library": {"base": []}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    main(["run", "cfg.json", "--smoke"])
    assert not (tmp_path / "toy/runs/library").exists()  # one configuration, original behavior
    assert not (tmp_path / "toy/runs/base/fold_00/e7").exists()


def test_head_learning_rate_groups():
    from types import SimpleNamespace

    import torch

    from rarebit.stacked_cvae.training import build_optimizer

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body, self.energy_head = torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)

    cfg = SimpleNamespace(learning_rate=1e-3, weight_decay=0.0, head_lr_multiplier=20.0)
    groups = build_optimizer(Toy(), cfg, "raw").param_groups
    assert [g["lr"] for g in groups] == [1e-3, 2e-2] and len(groups[1]["params"]) == 2
    assert len(build_optimizer(Toy(), cfg, "encoder").param_groups) == 1
    assert len(build_optimizer(Toy(), SimpleNamespace(learning_rate=1e-3, weight_decay=0.0), "raw").param_groups) == 1


def test_training_defaults_and_the_legacy_opt_out(smoke_runs, toy_contract, tmp_path):
    import numpy as np
    import torch

    from rarebit import harness

    def config(run, family):
        return torch.load(run / "fold_00" / family / "seed_2718" / "final" / "checkpoint.pt", map_location="cpu",
                          weights_only=False)["config"]

    # defaults since 1.0.0: head learning rate x20 on the CVAE members, rare former groups kept
    assert config(smoke_runs["a"], "raw")["head_lr_multiplier"] == 20.0
    former = config(smoke_runs["a"], "former")
    assert former["head_lr_multiplier"] == 20.0 and former["retain_unsupported_supervision"] is True
    assert harness.build_parser().parse_args(["--dataset-contract", "x", "--output-dir", "y"]).batch_size == 512
    # the opt-out restores the 0.1.0 settings
    run = tmp_path / "legacy"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--head-lr-multiplier", "1",
                  "--no-retain-rare-supervision"] + TRAIN_ARGS)
    assert config(run, "raw")["head_lr_multiplier"] == 1.0
    former = config(run, "former")
    assert former["head_lr_multiplier"] == 1.0 and former["retain_unsupported_supervision"] is False
    a = np.load(smoke_runs["a"] / "fold_00" / "raw" / "seed_2718" / "final" / "predictions.npz")["probability"]
    b = np.load(run / "fold_00" / "raw" / "seed_2718" / "final" / "predictions.npz")["probability"]
    assert not np.array_equal(a, b)


def test_config_runner_does_not_take_a_smoke_run_for_a_full_one(toy_contract, tmp_path):
    from rarebit.cli import main

    run = tmp_path / "runs" / "base"
    run.mkdir(parents=True)
    (run / "execution_manifest.json").write_text(json.dumps({"status": "complete", "engineering_smoke": True}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dataset_contract": str(toy_contract), "output_dir": str(tmp_path / "runs"),
                                  "train": {"device": "cpu"}, "library": {"base": []}}))
    with pytest.raises(SystemExit, match="holds a --smoke run"):
        main(["run", str(config)])
    with pytest.raises(SystemExit, match="holds a full run"):
        (run / "execution_manifest.json").write_text(json.dumps({"status": "complete", "engineering_smoke": False}))
        main(["run", str(config), "--smoke"])


def test_run_records_absolute_paths(smoke_runs, toy_contract, tmp_path, monkeypatch):
    """A run started with relative paths resumes from the same folder and is readable from any other."""
    from rarebit import harness

    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)
    contract = json.loads((run / "run_contract.json").read_text())
    assert contract["dataset_contract"] == str(toy_contract.resolve())
    contract["output_dir"] = str(run)
    (run / "run_contract.json").write_text(json.dumps(contract))
    monkeypatch.chdir(toy_contract.parent)
    harness.main(["--dataset-contract", toy_contract.name, "--output-dir", str(run), "--resume"] + TRAIN_ARGS)
    assert json.loads((run / "run_contract.json").read_text())["dataset_contract"] == str(toy_contract.resolve())


def test_resume_refuses_a_changed_dataset_contract(smoke_runs, toy_contract, tmp_path):
    """Parent groups and marker programs are not in counts.h5ad; changing them must stop a resume."""
    from rarebit import harness

    data = tmp_path / "data"
    shutil.copytree(toy_contract.parent, data)
    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)
    contract = json.loads((run / "run_contract.json").read_text())
    contract.update(output_dir=str(run), dataset_contract=str((data / toy_contract.name).resolve()))
    (run / "run_contract.json").write_text(json.dumps(contract))
    args = ["--dataset-contract", str(data / toy_contract.name), "--output-dir", str(run), "--resume"] + TRAIN_ARGS
    harness.main(args)  # unchanged: resumes
    dataset = json.loads((data / toy_contract.name).read_text())
    dataset["marker_programs"].pop(sorted(dataset["marker_programs"])[0])
    (data / toy_contract.name).write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match=r"Resume contract differs in \['contract_hash'\]"):
        harness.main(args)


@pytest.mark.slow
def test_library_reads_a_run_trained_with_the_stress_scenarios(smoke_runs, toy_contract, tmp_path):
    """The default training also predicts perturbed copies of the test cells (extra mixture_source_* columns). The
    clean scenario's calls equal those of the same run without the stress scenarios, and the doublet rows name both
    source types."""
    from rarebit import harness
    from rarebit.library import METHOD, select_library

    run = tmp_path / "stress"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run)]
                 + [a for a in TRAIN_ARGS if a != "--no-stress"])
    own = pd.read_csv(run / "fold_00" / "predictions.csv.gz")
    assert set(own.scenario) == set(harness.SCENARIOS)
    clean = own[own.scenario == "clean"].reset_index(drop=True)
    before = pd.read_csv(smoke_runs["a"] / "fold_00" / "predictions.csv.gz")
    pd.testing.assert_frame_equal(clean[before.columns], before, check_dtype=False)
    doublets = own[own.scenario == "synthetic_doublet_50pct"]
    assert doublets.mixture_source_b.notna().all() and clean.mixture_source_b.isna().all()
    lib = select_library(toy_contract, {"a": run}, tmp_path / "lib")
    assert lib.cell_barcode.is_unique and len(lib) > 0
    combined = pd.read_csv(tmp_path / "lib" / "combined" / "fold_00" / "predictions.csv.gz")
    assert METHOD in set(combined.method) and len(combined) == len(own) + len(lib)


def test_training_with_marker_programs_not_named_after_classes(toy_adata, tmp_path):
    """The marker review flag needs class-named programs; without them it stays off instead of failing."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    markers = {f"{c}_markers": g for c, g in toy_adata.uns["toy_markers"].items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        contract = prepare_dataset(toy_adata, tmp_path / "data", label_key="cell_type", donor_key="donor",
                                   parent_by_class=toy_adata.uns["toy_parents"], marker_programs=markers)
    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run)] + TRAIN_ARGS)
    assert json.loads((run / "fold_00" / "diagnostics.json").read_text())["marker_review_applicable"] is False


def test_member_overrides_are_checked_before_training(toy_contract, tmp_path):
    from rarebit import harness

    for item, message in [("supervised_weight3", "expected FIELD=VALUE"), ("use_shrinkage=Ture", "takes true or false"),
                          ("supervised_weight=x", "takes a float"), ("no_such_field=1", "unknown member field"),
                          ("gradient_strategy=pcgrad", "has no effect")]:
        run = tmp_path / item.replace("=", "_")
        with pytest.raises(ValueError, match=message):
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run),
                          "--member-override", item] + TRAIN_ARGS)
        assert not run.exists()


def test_member_overrides_out_of_range_are_refused_before_training(toy_contract, tmp_path):
    """Out-of-range rates, probabilities and a seed stop before the run folder is written; the NB-CVAE configuration
    used to accept them and fail in the first fit, after which the corrected command needed another folder."""
    from rarebit import harness

    for item, message in [("dropout_rate=1.5", "configuration is not valid"),
                          ("learning_rate=-0.001", "configuration is not valid"),
                          ("thinning_keep_probability=1.5", "configuration is not valid"),
                          ("gene_dropout_probability=2", "configuration is not valid"),
                          ("weight_decay=-1", "configuration is not valid"), ("seed=7", "one fit repeated")]:
        run = tmp_path / item.partition("=")[0]
        with pytest.raises(InputError, match=message):
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--member-override", item]
                         + TRAIN_ARGS)
        assert not run.exists()


def test_existing_output_folder_needs_resume(smoke_runs, toy_contract):
    from rarebit import harness

    with pytest.raises(FileExistsError, match="pass --resume"):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(smoke_runs["a"])] + TRAIN_ARGS)


def test_checkpoint_averaging_can_be_turned_off(toy_contract, tmp_path):
    from rarebit import harness

    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--member-override",
                  "use_top_checkpoint_average=false"] + TRAIN_ARGS)
    receipts = [json.loads(p.read_text()) for p in run.glob("fold_00/raw/seed_*/*/complete.json")]
    assert receipts and all(r["checkpoint_choice"] == "best_checkpoint" for r in receipts)


def test_reuse_members_of_another_run(smoke_runs, toy_contract, tmp_path):
    """--reuse-nonformer-from copies the other members' fits from a finished run with the same settings into the new
    run, which then finishes like any run (its novelty step included) with the same calls."""
    from rarebit import harness

    source, run = smoke_runs["a"], tmp_path / "reuse"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--reuse-nonformer-from",
                  str(source)] + TRAIN_ARGS)
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    reused = json.loads((run / "fold_00" / "frozen_member_reuse.json").read_text())
    assert len(reused) == 2 * (len(role["inner"]) + 1)  # raw and encoder: each inner fit and the final fit
    for family in ("raw", "encoder"):
        for fit in [inner["fold"] for inner in role["inner"]] + ["final"]:
            path = ("fold_00", family, "seed_2718", fit, "checkpoint.pt")
            assert run.joinpath(*path).read_bytes() == source.joinpath(*path).read_bytes()
    for name in ("predictions.csv.gz", "novelty.csv.gz"):
        pd.testing.assert_frame_equal(pd.read_csv(run / "fold_00" / name), pd.read_csv(source / "fold_00" / name))

@pytest.mark.slow
def test_three_folds_with_the_boundary_panel_member(tmp_path):
    """The default member set (with cvae_boundary, restricted) over several outer folds: every cell predicted once."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset
    from rarebit.toy import make_toy_anndata

    a = make_toy_anndata(n_donors=12, cells_per_class=10, n_classes=4, n_genes=150, seed=3)
    contract = prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--device", "cpu", "--epochs", "2",
                  "--gene-budget", "100", "--batch-size", "128", "--no-stress", "--outer-folds", "3"])
    manifest = json.loads((run / "execution_manifest.json").read_text())
    assert manifest["n_completed_outer_folds"] == manifest["n_expected_outer_folds"] == 3
    assert "restricted" in manifest["family_seeds"]
    pred = pd.read_csv(run / "predictions.csv.gz")
    for method in ("global_former_raw", "global_former_restricted", "restricted"):
        calls = pred[(pred.method == method) & (pred.scenario == "clean")]
        assert calls.cell_barcode.is_unique and len(calls) == a.n_obs  # every cell, once, in its own fold
    panel = json.loads(next(run.glob("fold_00/restricted/seed_*/final/gene_panel.json")).read_text())
    assert panel["selection"] == "frozen_restricted_selector_refit_train_only"


# rarebit train's options from Python and the command line: defaults, bad values, overrides without effect, and the
# checks that run before the run folder is written.


class Stop(Exception):
    pass


def stop(*args, **kwargs):
    raise Stop


@pytest.fixture
def no_folds(monkeypatch):
    """rarebit train stops where the first fold would start: every check and the run's settings are done by then."""
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)


def test_none_leaves_an_option_at_its_default(toy_contract, tmp_path, no_folds):
    from rarebit import harness

    parser = harness.build_parser()
    none = dict(retain_rare_supervision=None, member_override=None, epochs=None, smoke=None, withheld_class=None)
    assert harness.option_arguments(parser, none, "rarebit train") == []
    with pytest.raises(InputError, match="no option 'epoch'"):
        harness.option_arguments(parser, dict(epoch=None), "rarebit train")  # an unknown name is still an error
    run = tmp_path / "run"
    with pytest.raises(Stop):
        rarebit.train(toy_contract, run, device="cpu", smoke=True, retain_rare_supervision=None, member_override=None)
    settings = json.loads((run / "run_contract.json").read_text())
    assert settings["retain_rare_supervision"] is True and settings["member_override"] == []


def test_a_bad_option_value_from_python_is_an_input_error(toy_contract, tmp_path):
    from rarebit import harness

    run = tmp_path / "run"
    for options, message in [(dict(class_balance_mode="effective-number"), "invalid choice: 'effective-number'"),
                             (dict(epochs="ten"), "invalid int value: 'ten'")]:
        with pytest.raises(InputError, match=f"rarebit train: argument --.*{message}"):
            rarebit.train(toy_contract, run, **options)
        assert not run.exists()
    # the command line keeps argparse's usage message and exit status 2
    with pytest.raises(SystemExit) as exit_:
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--epochs", "ten"])
    assert exit_.value.code == 2


def test_member_overrides_without_effect_are_refused(toy_contract, tmp_path, no_folds):
    from rarebit import harness

    for item, message in [("batch_size=8", "every member uses the run's --batch-size"),
                          ("max_epochs=1", "every member uses the run's --epochs"),
                          ("n_top_genes=200", "every member uses the run's --gene-budget"),
                          ("confidence_threshold=0.9", "has no effect"), ("margin_threshold=0.2", "has no effect"),
                          ("entropy_threshold=0.5", "has no effect"),
                          ("use_distillation=true", "distillation needs a teacher model"),
                          ("distillation_scope=ambiguous_adjacent_top2", "distillation needs a teacher model"),
                          ("distillation_weight=5", "distillation needs a teacher model"),
                          ("distillation_boundary_margin=0.3", "distillation needs a teacher model")]:
        run = tmp_path / item.partition("=")[0]
        with pytest.raises(InputError, match=re.escape(item) + ".*" + re.escape(message)):
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--member-override", item]
                         + TRAIN_ARGS)
        assert not run.exists()


def test_min_group_size_says_what_it_does_and_warns_when_it_does_nothing(toy_contract, tmp_path, no_folds):
    from rarebit import harness

    text = " ".join(next(a.help for a in harness.build_parser()._actions if a.dest == "min_group_size").split())
    assert "max(3, N // 4)" in text and "sampling floor of donor x class groups stays 12" in text
    base = ["--dataset-contract", str(toy_contract), "--device", "cpu", "--smoke"]
    for i, (extra, message) in enumerate([
            (["--min-group-size", "40"], "--min-group-size 40 has no effect: .*the members use none of them"),
            (["--min-group-size", "8", "--member-override", "factorization_mode=parent_conditional_covariance"],
             r"--min-group-size 8 has no effect: .*max\(3, 8 // 4\) = 3 cells"),
            (["--member-override", "min_group_size=12", "--member-override", "donor_generalization=group_dro"],
             r"--member-override min_group_size=12 has no effect: .*max\(3, 12 // 4\) = 3 cells")]):
        with pytest.warns(UserWarning, match=message), pytest.raises(Stop):
            harness.main(base + ["--output-dir", str(tmp_path / f"run_{i}")] + extra)
    # a value the penalty reads: no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(Stop):
            harness.main(base + ["--output-dir", str(tmp_path / "used"), "--min-group-size", "40",
                                 "--member-override", "factorization_mode=donor_class_conditional_covariance"])
    assert not [w for w in caught if "min-group-size" in str(w.message) or "min_group_size" in str(w.message)]


def test_withheld_class_is_checked_before_anything_is_written(toy_contract, tmp_path, no_folds):
    from rarebit import harness
    from rarebit.prepare import prepare_dataset
    from rarebit.toy import make_toy_anndata

    def train(contract, name, withheld):
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(tmp_path / name), "--withheld-class",
                      withheld] + TRAIN_ARGS)

    with pytest.raises(InputError, match=r"--withheld-class 'TypeZ' is not a class of the dataset contract"):
        train(toy_contract, "typo", "TypeZ")
    assert not (tmp_path / "typo").exists()
    three = make_toy_anndata(n_donors=8, cells_per_class=20, n_classes=3, n_genes=150, seed=1)  # TypeC alone in Group2
    contract = prepare_dataset(three, tmp_path / "three", label_key="cell_type", donor_key="donor",
                               parent_by_class=three.uns["toy_parents"])
    with pytest.raises(InputError, match="leaves one parent group .*needs at least two"):
        train(contract, "one_parent", "TypeC")
    two = make_toy_anndata(n_donors=8, cells_per_class=20, n_classes=2, n_genes=150, seed=1)
    contract = prepare_dataset(two, tmp_path / "two", label_key="cell_type", donor_key="donor")
    with pytest.raises(InputError, match=r"leaves the class \['TypeB'\]; training needs at least two"):
        train(contract, "one_class", "TypeA")
    assert not (tmp_path / "one_parent").exists() and not (tmp_path / "one_class").exists()
    with pytest.raises(Stop):
        train(toy_contract, "fine", "TypeD")  # two parent groups remain


def test_bad_training_options_stop_before_the_run_folder(toy_contract, tmp_path, no_folds):
    from rarebit import harness
    from rarebit.stacked_cvae.splits import grouped_roles

    for i, (extra, message) in enumerate([
            (["--gene-budget", "50"], "--gene-budget 50: must be at least 100"),
            (["--epochs", "0"], "--epochs 0: must be at least 1"),
            (["--batch-size", "0"], "--batch-size 0: must be at least 1"),
            (["--outer-folds", "0"], "--outer-folds 0: must be at least 1"),
            (["--outer-folds", "-1"], "--outer-folds -1: must be at least 1"),
            (["--member-override", "patience=0"], "the raw member's configuration is not valid: "),
            (["--member-override", "supervision_mode=bogus"], "Unknown supervision mode"),
            (["--head-lr-multiplier", "0"], "the former member's configuration is not valid: head_lr_multiplier")]):
        run = tmp_path / f"case_{i}"
        with pytest.raises(InputError, match=re.escape(message)):
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run)] + TRAIN_ARGS + extra)
        assert not run.exists(), extra  # so the corrected command can use the folder
    with pytest.raises(InputError, match="at least 1"):
        grouped_roles([f"donor_{i}" for i in range(8)], outer_folds=0)
    text = next(a.help for a in harness.build_parser()._actions if a.dest == "gene_budget")
    assert "at least 100" in text


# A finished run is read with the dataset contract it was trained with: members, novelty, library and clean refuse
# another one. --resume accepts the run folder however it is named (CPU, seconds).


COUNTS, CONTRACT = "counts or cell labels", "classes, parent groups or marker programs"
QUIET = dict(log=lambda *a: None)


@pytest.fixture(scope="module")
def other_contracts(toy_adata, toy_contract, tmp_path_factory):
    """Two contracts the smoke runs were not trained with, by what differs: the toy data with TypeA and TypeB swapped
    (another counts.h5ad), and the toy counts.h5ad itself under fewer marker programs (another contract_hash)."""
    from rarebit.prepare import prepare_dataset

    root = tmp_path_factory.mktemp("other_contracts")
    relabeled = prepare_dataset(toy_adata, root / "relabeled", label_key="cell_type", donor_key="donor",
                                rename_labels={"TypeA": "TypeB", "TypeB": "TypeA"},
                                parent_by_class=toy_adata.uns["toy_parents"],
                                marker_programs=toy_adata.uns["toy_markers"])
    contract = json.loads(toy_contract.read_text())
    contract["counts_path"] = str(toy_contract.parent / contract["counts_path"])
    contract["marker_programs"].pop("TypeD")
    markers = root / "markers.json"
    markers.write_text(json.dumps(contract))
    return {COUNTS: relabeled, CONTRACT: markers}


def test_a_run_is_read_with_its_own_contract(smoke_runs, other_contracts, tmp_path):
    from rarebit.stacked_cvae.datasets import load_run_data

    run = smoke_runs["a"]
    trained = json.loads((run / "run_contract.json").read_text())["dataset_contract"]
    for what, contract in other_contracts.items():
        with pytest.raises(MismatchError, match=re.escape(
                f"{run}: trained with another dataset contract (the {what} differ from this one's); use the contract "
                f"it was trained with ({trained}), or train new runs with this one")):
            load_run_data(contract, run)
    # a run that records neither value (older code) is not compared
    old = tmp_path / "old"
    old.mkdir()
    settings = json.loads((run / "run_contract.json").read_text())
    (old / "run_contract.json").write_text(json.dumps({k: v for k, v in settings.items()
                                                       if k not in ("source_sha256", "contract_hash")}))
    (old / "donor_roles.json").write_text((run / "donor_roles.json").read_text())
    for contract in other_contracts.values():
        load_run_data(contract, old)


def test_members_novelty_library_and_clean_refuse_another_contract(smoke_runs, other_contracts, tmp_path):
    from rarebit.library import clean_folds, select_library
    from rarebit.member_variants import train_variant
    from rarebit.mlp_members import train_members
    from rarebit.novelty import run_novelty

    run, contract = smoke_runs["a"], other_contracts[COUNTS]
    refused = pytest.raises(MismatchError, match="trained with another dataset contract .* or train new runs")
    one = dict(families=["e7"], seeds=(1,), folds=["fold_00"], device="cpu", **QUIET)
    with refused:
        train_members(contract, run, tmp_path / "members", **one)
    with refused:
        train_variant(contract, run, tmp_path / "variant", "B0", **one)
    with refused:
        run_novelty(contract, run, tmp_path / "novelty", device="cpu", **QUIET)
    with refused:
        select_library(contract, smoke_runs, tmp_path / "library", families=["former", "raw"])
    with refused:
        clean_folds(contract, smoke_runs)
    assert not [p for p in tmp_path.iterdir()]  # refused before anything is written


def test_resume_accepts_the_run_folder_under_another_name(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Stop):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path / "run")] + TRAIN_ARGS)
    for name in ("run", "./run/", str(tmp_path / "run") + "/"):
        with pytest.raises(Stop):  # past the resume check
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", name, "--resume"] + TRAIN_ARGS)
    with pytest.raises(MismatchError, match=r"Resume contract differs in \['epochs'\]"):  # other settings still count
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", "run", "--resume"] + TRAIN_ARGS
                     + ["--epochs", "3"])


# Training on one condition and testing on another: run, MLP members and library (CPU).


@pytest.fixture(scope="module")
def two_condition_run(toy_adata, tmp_path_factory):
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    a = toy_adata.copy()
    a.obs["stim"] = np.where(np.arange(a.n_obs) % 2 == 0, "A", "B")  # both conditions in every donor
    root = tmp_path_factory.mktemp("conditions")
    contract = prepare_dataset(a, root / "data", label_key="cell_type", donor_key="donor", condition_key="stim",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = root / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--training-condition", "A",
                  "--test-condition", "B"] + TRAIN_ARGS)
    return contract, run


def test_run_trains_on_one_condition_and_tests_on_the_other(two_condition_run):
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    contract, run = two_condition_run
    data = load_benchmark(contract, training_condition="A")
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    pred = pd.read_csv(run / "fold_00" / "predictions.csv.gz")
    assert set(pred.condition) == {"B"}
    opt = indices(data, role["final_optimize"])
    receipt = json.loads((run / "fold_00" / "raw" / "seed_2718" / "final" / "complete.json").read_text())
    assert receipt["optimization_cells"] == int(data["fit_eligible"][opt].sum())
    assert (data["condition"][opt][data["fit_eligible"][opt]] == "A").all()


def test_members_and_library_follow_the_run_conditions(two_condition_run, tmp_path):
    import shutil

    from rarebit.library import select_library
    from rarebit.mlp_members import train_members
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    contract, run0 = two_condition_run
    run = tmp_path / "run"
    shutil.copytree(run0, run)
    train_members(contract, run, device="cpu", seeds=(1,), families=["e7"], log=lambda *a: None)
    data = load_benchmark(contract, training_condition="A")
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    opt = indices(data, role["final_optimize"])
    done = json.loads((run / "fold_00" / "e7" / "complete" / "final.json").read_text())
    assert done["n_train"] == int(data["fit_eligible"][opt].sum())
    lib = select_library(contract, {"a": run}, tmp_path / "lib", families=["former", "raw", "e7"])
    test = indices(data, role["test"])
    condition = pd.Series(data["condition"], index=data["cells"])
    assert set(condition.loc[lib.cell_barcode]) == {"B"} and len(lib) == int((data["condition"][test] == "B").sum())


def test_one_condition_per_donor_is_refused_before_training(toy_adata, tmp_path):
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    a = toy_adata.copy()
    a.obs["stim"] = np.where(a.obs["donor"].isin(["donor_01", "donor_02", "donor_03", "donor_04"]), "A", "B")
    contract = prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor", condition_key="stim",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="one condition per donor"):
        harness.main(["--dataset-contract", str(contract), "--output-dir", str(run), "--training-condition", "A",
                      "--test-condition", "B"] + TRAIN_ARGS)
    assert not run.exists()  # nothing written, so a corrected command can reuse the folder


def test_members_library_and_export_follow_the_withheld_class(toy_contract, tmp_path):
    """A run trained with --withheld-class: the MLP members, the library and the export leave that type out too."""
    from rarebit import harness
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library
    from rarebit.mlp_members import train_members

    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--withheld-class", "TypeD"]
                 + TRAIN_ARGS)
    train_members(toy_contract, run, device="cpu", seeds=(1,), families=["e7"], log=lambda *a: None)
    z = np.load(run / "fold_00" / "e7" / "seed_1" / "final" / "predictions.npz")
    assert z["probability"].shape[1] == 3  # TypeA, TypeB, TypeC
    lib = select_library(toy_contract, {"a": run}, tmp_path / "lib", families=["former", "raw", "e7"])
    assert "p_TypeD" not in lib and "TypeD" in set(lib.reference_label) and "TypeD" not in set(lib.prediction)
    report = export_bundle(toy_contract, {"a": run}, tmp_path / "lib", tmp_path / "model", log=lambda *a: None)
    assert report["exported"] and not report["refused"]
    assert Bundle(tmp_path / "model").classes == ["TypeA", "TypeB", "TypeC"]


# Per-donor metric tables: unlabeled cells, zero sampling weights and the folds summarized.


DONOR_METRICS = ["all_group_balanced_accuracy", "all_group_log_loss", "all_group_brier", "all_group_ece",
                 "core_coverage", "core_error_mass", "strict_core_coverage", "strict_core_error_mass",
                 "review_fraction", "parent_accuracy"]


def _frame(per_donor, unlabeled=0, weight=None):
    """Three donors, each with per_donor cells of A and of B called right (p 0.9), plus unlabeled cells called A;
    weight maps (donor, label) to a sampling weight (default 1)."""
    rows = []
    for donor in ("d1", "d2", "d3"):
        for label, n in (("A", per_donor), ("B", per_donor), (EXCLUDED, unlabeled)):
            for i in range(n):
                p_a = 0.9 if label != "B" else 0.1 + 0.01 * (i % 5)
                rows.append(dict(scenario="clean", method="m", donor_id=donor, cell_barcode=f"{donor}_{label}_{i}",
                                 reference_label=label, prediction="A" if p_a >= 0.5 else "B", p_A=p_a, p_B=1 - p_a,
                                 core=True, strict_core=True, review=i % 3 == 0, review_without_marker=False,
                                 parent_correct=label != EXCLUDED,
                                 sampling_weight=(weight or {}).get((donor, label), 1.0)))
    return pd.DataFrame(rows)


def test_unlabeled_cells_are_not_counted_as_calls():
    from rarebit.stacked_cvae.evaluation import summary_tables

    tables = summary_tables(_frame(12, unlabeled=4), ["A", "B"])
    labeled = summary_tables(_frame(12), ["A", "B"])
    for name in ("class_donor_metrics", "donor_metrics", "method_comparison"):
        pd.testing.assert_frame_equal(tables[name], labeled[name])
    cls = tables["class_donor_metrics"]
    assert (cls[cls.class_name == "A"].precision == 1.0).all() and (cls.weighted_calls == 12).all()
    assert (tables["donor_metrics"].n_cells == 24).all() and tables["method_comparison"].macro_f1.iloc[0] == 1.0


def test_a_class_with_zero_weight_leaves_the_donor_metrics_finite():
    """All of d1's B cells have weight 0: d1's weighted metrics are those of its A cells, not NaN."""
    from rarebit.stacked_cvae.evaluation import summary_tables

    zero = summary_tables(_frame(12, weight={("d1", "B"): 0.0}), ["A", "B"])["donor_metrics"].set_index("donor_id")
    frame = _frame(12)
    without = summary_tables(frame[~((frame.donor_id == "d1") & (frame.reference_label == "B"))],
                             ["A", "B"])["donor_metrics"].set_index("donor_id")
    assert np.isfinite(zero.loc["d1", DONOR_METRICS].to_numpy(float)).all()
    pd.testing.assert_series_equal(zero.loc["d1", DONOR_METRICS], without.loc["d1", DONOR_METRICS])
    pd.testing.assert_frame_equal(zero.loc[["d2", "d3"]], without.loc[["d2", "d3"]])


def test_positive_weights_and_labeled_cells_give_the_tables_as_before():
    """The two rules change nothing without unlabeled cells or zero weights (values written out by hand)."""
    from rarebit.stacked_cvae.evaluation import summary_tables

    tables = summary_tables(_frame(12, weight={("d2", "A"): 2.0}), ["A", "B"])
    donors = tables["donor_metrics"].set_index("donor_id")
    p_b = np.array([0.9, 0.89, 0.88, 0.87, 0.86] * 3)[:12]
    log_loss = (-np.log(0.9) - np.log(p_b).mean()) / 2
    np.testing.assert_allclose(donors.all_group_log_loss, log_loss, rtol=1e-12)
    np.testing.assert_allclose(donors.review_fraction, 4 / 12, rtol=1e-12)
    assert (donors.n_cells == 24).all() and (donors.macro_f1 == 1.0).all()


def test_summarize_reads_the_folds_it_is_given(tmp_path):
    """The library summarizes the folds of its own call; rarebit train (no folds) every fold_* folder."""
    from rarebit.stacked_cvae.evaluation import summarize

    for fold, cells in (("fold_00", "00"), ("fold_03", "03")):
        (tmp_path / fold).mkdir()
        _frame(12).assign(cell_barcode=lambda f: f.cell_barcode + "_" + cells).to_csv(
            tmp_path / fold / "predictions.csv.gz", index=False)
    assert summarize(tmp_path, ["A", "B"]) == (144, 2)
    assert len(pd.read_csv(tmp_path / "predictions.csv.gz")) == 144
    assert summarize(tmp_path, ["A", "B"], folds=["fold_00"]) == (72, 1)
    combined = pd.read_csv(tmp_path / "predictions.csv.gz", dtype={"cell_barcode": str})
    assert combined.cell_barcode.str.endswith("_00").all()


def test_library_into_a_folder_with_an_earlier_library(toy_contract, smoke_runs, tmp_path):
    """The earlier library's combined folds are removed and not mixed into the new pooled metrics."""
    from rarebit.library import select_library

    out = tmp_path / "lib"
    stale = out / "combined" / "fold_07"
    stale.mkdir(parents=True)
    own = pd.read_csv(smoke_runs["a"] / "fold_00" / "predictions.csv.gz", dtype={"cell_barcode": str})
    own.assign(cell_barcode=own.cell_barcode + "_earlier").to_csv(stale / "predictions.csv.gz", index=False)
    lib = select_library(toy_contract, smoke_runs, out)
    fresh = select_library(toy_contract, smoke_runs, tmp_path / "fresh")
    assert not stale.exists()
    for name in ("pooled_metrics.csv", "per_class_f1.csv", "combined/method_comparison.csv",
                 "combined/donor_metrics.csv", "combined/class_donor_metrics.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(tmp_path / "fresh" / name))
    pooled = pd.read_csv(out / "pooled_metrics.csv").set_index("method")
    assert pooled.loc["rarebit_library_ensemble", "cells"] == (lib.reference_label != EXCLUDED).sum()
    assert len(pd.read_csv(out / "combined" / "predictions.csv.gz")) == len(
        pd.read_csv(out / "combined" / "fold_00" / "predictions.csv.gz"))
    pd.testing.assert_frame_equal(lib, fresh)


# Summary tables of the predictions.


def _detection_frame(labels, p_a):
    return pd.DataFrame(dict(scenario="clean", method="m", donor_id="d1", sampling_weight=1.0,
                             reference_label=labels, prediction=["A" if p >= 0.5 else "B" for p in p_a],
                             p_A=p_a, p_B=[1 - p for p in p_a], core=True, strict_core=True, review=False,
                             review_without_marker=False, parent_correct=True))


def test_unknown_detection_leaves_out_cells_without_a_label():
    from rarebit.stacked_cvae.evaluation import EXCLUDED, summary_tables

    labels = ["A"] * 6 + ["B"] * 6 + ["C"] * 3 + [EXCLUDED] * 4  # C: a withheld type; EXCLUDED: no usable label
    p_a = [0.9] * 6 + [0.1] * 6 + [0.6] * 3 + [0.55] * 4
    table = summary_tables(_detection_frame(labels, p_a), ["A", "B"])["unknown_detection"]
    assert table.n_unknown.tolist() == [3]
    # without a withheld type there is nothing to detect, even with unlabeled cells
    assert summary_tables(_detection_frame(labels[:12] + labels[15:], p_a[:12] + p_a[15:]),
                          ["A", "B"])["unknown_detection"].empty
