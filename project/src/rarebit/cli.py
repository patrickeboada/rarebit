"""The rarebit command (also python -m rarebit); rarebit --help lists the subcommands."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rarebit.devices import HELP as DEVICE_HELP, resolve_device
from rarebit.errors import InputError, MissingInputError, RarebitError
from rarebit.logs import configure_logging

USAGE = """rarebit <command> [options]

commands:
  toy       write a small synthetic AnnData (raw counts, 8 donors) for trying things out
  prepare   AnnData of raw counts + labels + donors -> training dataset (counts.h5ad + dataset_contract.json)
  train     donor-held-out training and prediction for one ensemble configuration
  library   greedy library-ensemble selection over several finished training runs
  members   train the regularized MLP members (e7, e8, gate, e8gate) into a finished run, for library
  novelty   continuous novelty score per fold of a finished run (new runs write it themselves)
  roles     write the donor folds `rarebit train` would use, without training (for `rarebit release`)
  release   release another classifier's calls: calibrate its donor-held-out probabilities as the library does
  export    one self-contained model folder per outer fold of a finished library, for predict
  predict   type new cells (an .h5ad of raw counts) with an exported model
  run       run a JSON config: (prepare,) train every library configuration, then select the library
  vote      fill calls the calibrated release withheld by a neighbor vote in an embedding
  clean     per-fold label flags (confident learning on inner out-of-fold predictions) for train --fold-exclusions
  suspects  per-cell suspect-label report from held-out predictions

run `rarebit <command> --help` for the options of a command."""

CALIBRATION_CHOICES = ["every_donor_bound", "every_donor_floor", "held_out"]  # rarebit.release.CALIBRATIONS
MEMBER_FAMILIES = "e7,e8,gate,e8gate"  # rarebit.mlp_members.MLP_FAMILIES, the default of rarebit members


def named_dirs(items, option):
    """NAME=DIR items of a repeatable option as {name: dir}; a malformed item stops with a message."""
    out = {}
    for item in items:
        name, sep, folder = item.partition("=")
        if not sep or not name or not folder:
            raise SystemExit(f"{option} {item!r}: expected NAME=DIR")
        if name in out:
            raise SystemExit(f"{option}: {name!r} is given twice")
        out[name] = folder
    return out


def csv_list(text):
    """A comma-separated option value as a list, empty items dropped."""
    return [item for item in text.split(",") if item]


def _need_file(path, option):
    """Stop with a MissingInputError when the file an option names does not exist."""
    if not Path(path).is_file():
        raise MissingInputError(f"{option} {path}: no such file")


def _need_run(run):
    """Stop with a MissingInputError when --run is not a `rarebit train` run folder (it has no donor_roles.json)."""
    if not (Path(run) / "donor_roles.json").is_file():
        raise MissingInputError(f"--run {run}: no donor_roles.json, so not a `rarebit train` run folder")


def _toy(argv):
    p = argparse.ArgumentParser(prog="rarebit toy", description="Write a synthetic AnnData of raw counts.")
    p.add_argument("--output", type=Path, required=True, help="output .h5ad")
    p.add_argument("--n-donors", type=int, default=8)
    p.add_argument("--cells-per-class", type=int, default=30, help="per donor")
    p.add_argument("--n-classes", type=int, default=4)
    p.add_argument("--n-genes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    from rarebit.toy import make_toy_anndata

    adata = make_toy_anndata(n_donors=a.n_donors, cells_per_class=a.cells_per_class, n_classes=a.n_classes,
                             n_genes=a.n_genes, seed=a.seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for key in ["toy_markers", "toy_parents"]:
        (a.output.parent / f"{a.output.stem}_{key[4:]}.json").write_text(json.dumps(adata.uns[key], indent=1))
    adata.write_h5ad(a.output)
    print(f"wrote {a.output} ({adata.n_obs} cells x {adata.n_vars} genes) and its markers/parents JSON")


def _prepare_parser():
    p = argparse.ArgumentParser(prog="rarebit prepare", description="Build a training dataset from an AnnData.")
    p.add_argument("--input", type=Path, required=True, help=".h5ad with raw counts")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label-key", required=True, help="obs column with the training labels")
    p.add_argument("--donor-key", required=True, help="obs column with the donor (animal, patient) of each cell")
    p.add_argument("--name", help="dataset name (default: the output folder's name)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--layer", help="layer holding raw counts (default: X)")
    src.add_argument("--use-raw", action="store_true", help="read raw counts from adata.raw")
    p.add_argument("--exclude-label", action="append", default=[], help="label value never fitted (repeatable)")
    p.add_argument("--min-cells-per-class", type=int, default=20,
                   help="classes with fewer labeled cells are excluded from fitting (default 20)")
    p.add_argument("--parents", type=Path, help="JSON {class: parent group}; default: each class is its own")
    p.add_argument("--markers", type=Path,
                   help="JSON {program: [genes]}; put first in the marker-first gene panel (up to a third of it)")
    p.add_argument("--drop-genes-regex", help="drop genes whose name matches anywhere (e.g. ^MT- for mitochondrial)")
    p.add_argument("--condition-key")
    p.add_argument("--sampling-weight-key")
    p.add_argument("--keep-obs", action="append", default=[], help="extra obs column to carry (repeatable)")
    p.add_argument("--species", default="unspecified")
    p.add_argument("--subset-key", help="obs column used to keep a subset of cells (e.g. compartment)")
    p.add_argument("--subset-value", action="append", default=[], help="value of --subset-key to keep (repeatable)")
    p.add_argument("--rename-labels", type=Path, help="JSON {old label: new label}, applied first")
    return p


INLINE_MAPPINGS = ("parents", "markers", "rename_labels")  # a config may give these as JSON objects instead of paths


def _prepare_args(settings):
    """The rarebit prepare options in settings (the prepare section of a rarebit run config), parsed by the
    rarebit prepare parser, so they are checked as on the command line. A key is an option with underscores; a
    list gives a repeated option, true or false a switch, null the default; parents, markers and rename_labels
    may also be mappings. A whole-number float (20.0) gives a whole-number option its integer."""
    p = _prepare_parser()

    def stop(message):
        raise SystemExit(f"config: prepare: {message}")

    p.error = stop  # name the config section, not the usage of rarebit prepare
    actions = {action.dest: action for action in p._actions if action.option_strings and action.dest != "help"}
    missing = [dest for dest, action in actions.items() if action.required and settings.get(dest) is None]
    if missing:
        stop(f"missing required keys {missing}")
    argv, inline = [], {}
    for key, value in settings.items():
        if key.startswith("_"):
            continue  # a comment
        if key not in actions:
            stop(f"unknown key {key!r}")
        action, flag = actions[key], actions[key].option_strings[0]
        repeatable = isinstance(action, argparse._AppendAction)
        if value is None:
            continue
        if key in INLINE_MAPPINGS and isinstance(value, dict):
            inline[key] = value
        elif action.nargs == 0:
            if not isinstance(value, bool):
                stop(f"{key} is a switch: give true or false, not {value!r}")
            argv += [flag] if value else []
        elif _is_value(value) or (repeatable and isinstance(value, list) and all(map(_is_value, value))):
            items = value if isinstance(value, list) else [value]
            if action.type is int:  # JSON 20.0 is the whole number 20; 2.5 is still refused
                items = [int(item) if isinstance(item, float) and item.is_integer() else item for item in items]
            argv += [f"{flag}={item}" for item in items]
        else:
            takes = ("a value or a list of values" if repeatable else
                     "a path or a mapping" if key in INLINE_MAPPINGS else "one value")
            stop(f"{key} takes {takes}, not {value!r}")
    a = p.parse_args(argv)
    vars(a).update(inline)
    return a


def _is_value(value):
    """Whether a config value can stand for one command-line value (a string, a number or a path)."""
    return isinstance(value, (str, int, float, os.PathLike)) and not isinstance(value, bool)


def _prepare(argv=None, settings=None):
    """rarebit prepare, from command-line arguments or from settings (a rarebit run config's prepare section)."""
    import anndata as ad

    from rarebit.prepare import prepare_dataset, read_mapping

    a = _prepare_parser().parse_args(argv) if settings is None else _prepare_args(settings)
    _need_file(a.input, "--input")
    parents, markers, rename = (v if isinstance(v, dict) else read_mapping(v)
                                for v in (a.parents, a.markers, a.rename_labels))
    adata = ad.read_h5ad(a.input)
    path = prepare_dataset(
        adata, a.output_dir, label_key=a.label_key, donor_key=a.donor_key, name=a.name, layer=a.layer,
        use_raw=a.use_raw, exclude_labels=a.exclude_label, min_cells_per_class=a.min_cells_per_class,
        parent_by_class=parents, marker_programs=markers, drop_genes_regex=a.drop_genes_regex,
        condition_key=a.condition_key, sampling_weight_key=a.sampling_weight_key, keep_obs=a.keep_obs,
        species=a.species, subset_key=a.subset_key, subset_values=a.subset_value, rename_labels=rename)
    c = json.loads(path.read_text())
    print(f"wrote {path}: {c['n_cells']} cells, {c['n_genes']} genes, {c['n_units']} donors, classes {c['classes']}")
    return path


def _add_release_options(p):
    """Opt-in settings of the every-donor release rules, shared by rarebit library and rarebit release."""
    g = p.add_argument_group("release settings (every-donor calibrations; optional, the defaults are unchanged)")
    g.add_argument("--release-target-error", type=float,
                   help="largest accepted error: the bound on a type's pooled error, or its worst donor's "
                        "under every_donor_floor (default 0.1)")
    g.add_argument("--release-level", type=float,
                   help="every_donor_bound: one-sided confidence level of the bound (default 0.9)")
    g.add_argument("--release-min-calls", type=int,
                   help="fewest calibration calls a threshold may rest on (default 12)")
    g.add_argument("--release-min-donors", type=int,
                   help="every_donor_bound: fewest calibration donors with calls (default 3)")
    g.add_argument("--release-support", action="store_true",
                   help="write release_support.csv: per fold and type (and parent group) the calibration cells, "
                        "donors and calls, the fitted threshold, or the requirement that blocked the release")


def _release_options(a):
    """The parsed release settings as release_options (None when none was given) and the support list."""
    options = {k: v for k, v in dict(target_error=a.release_target_error, level=a.release_level,
                                     minimum_calls=a.release_min_calls,
                                     minimum_donors=a.release_min_donors).items() if v is not None}
    support = [] if a.release_support else None
    if support is not None:
        options["support"] = support
    return (options or None), support


def _write_support(support, fold_table, output_dir):
    """release_support.csv: one row per fold and type (and parent group), folds named as in fold_table."""
    import pandas as pd

    folds = pd.read_csv(fold_table).outer.tolist()
    if len(folds) != len(support):
        raise SystemExit(f"release support: {len(support)} tables for {len(folds)} folds")
    rows = [dict(outer=outer, **rec) for outer, table in zip(folds, support) for rec in table]
    path = Path(output_dir) / "release_support.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path}")


def _library(argv):
    p = argparse.ArgumentParser(prog="rarebit library", description="Greedy library selection over training runs.")
    p.add_argument("--contract", type=Path, required=True, help="the dataset_contract.json all runs used")
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR", help="a finished run (repeatable)")
    p.add_argument("--former-runs", nargs="*", help="runs whose former member enters the library (default: all)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--noise-aware-calibration", action="store_true",
                   help="estimate label noise on the calibration donors and calibrate noise-aware above the guard; "
                        "with a model under about 88%% accurate it releases above the 10%% target "
                        "(docs/method.md)")
    p.add_argument("--fold-exclusions", type=Path,
                   help="JSON from `rarebit clean` (the runs must have been trained with the same file)")
    p.add_argument("--members", action="append", default=[], metavar="NAME=DIR",
                   help="`rarebit members` output for run NAME (repeatable); its families join the library")
    p.add_argument("--training-condition", help="default: the runs' own (rarebit train --training-condition)")
    p.add_argument("--test-condition", help="default: the runs' own (rarebit train --test-condition)")
    p.add_argument("--families", default="auto",
                   help="comma-separated member families to pool; auto (default) = former,raw,e7,e8,gate,e8gate "
                        "when every run has its `rarebit members`, otherwise former,raw,encoder")
    p.add_argument("--calibration", default=None,
                   choices=CALIBRATION_CHOICES,
                   help="every_donor_bound (default): temperature and release thresholds from the fold's calibration "
                        "donors and every development donor's inner out-of-fold predictions, each type released up "
                        "to a 90%% upper bound of 10%% pooled error; "
                        "every_donor_floor: same cells, worst donor <= 10%%; "
                        "held_out: rarebit 1.0.0 (calibration donors only, worst donor <= 10%%; the default with "
                        "--noise-aware-calibration)")
    _add_release_options(p)
    a = p.parse_args(argv)
    if a.max_steps < 1:
        p.error("--max-steps must be at least 1")
    from rarebit.library import select_library

    release_options, support = _release_options(a)
    runs = named_dirs(a.run, "--run")
    members = named_dirs(a.members, "--members")
    if set(members) - set(runs):
        raise SystemExit(f"--members names {sorted(set(members) - set(runs))} match no --run")
    select_library(a.contract, runs, a.output_dir, former_runs=a.former_runs, max_steps=a.max_steps,
                   noise_aware_calibration=a.noise_aware_calibration, fold_exclusions=a.fold_exclusions,
                   families="auto" if a.families == "auto" else csv_list(a.families),
                   members=members, training_condition=a.training_condition, test_condition=a.test_condition,
                   calibration=a.calibration, release_options=release_options)
    if support is not None:
        _write_support(support, a.output_dir / "selected_members_per_fold.csv", a.output_dir)


def _members(argv):
    p = argparse.ArgumentParser(prog="rarebit members", description="Train the regularized MLP members (e7, e8, "
                                "gate, e8gate) on a finished run's folds and gene panels, for `rarebit library`.")
    p.add_argument("--contract", type=Path, required=True, help="the dataset_contract.json the run used")
    p.add_argument("--run", type=Path, required=True, help="a finished `rarebit train` run")
    p.add_argument("--output-dir", type=Path, help="default: the run itself (then `rarebit library` finds them)")
    p.add_argument("--families", help=f"comma-separated member families (default {MEMBER_FAMILIES}; with --arm, the "
                                      "arm's own)")
    p.add_argument("--device", help=DEVICE_HELP + "; with --recover-weights, the default is the device each fit was "
                                                  "trained on")
    p.add_argument("--folds", nargs="+", help="outer folds to train (default: all)")
    p.add_argument("--training-condition", help="default: the run's own (rarebit train --training-condition)")
    p.add_argument("--weights", choices=["final", "none"],
                   help="save each final fit's weights for `rarebit export` (final, the default) or predictions only "
                        "(none)")
    p.add_argument("--recover-weights", action="store_true",
                   help="add weights to final fits that finished without them: refit each and keep the weights only "
                        "if the refit's probabilities equal the stored ones exactly (needs the GPU type and software "
                        "the members were trained with)")
    p.add_argument("--arm", help="development, opt-in: train one model-test arm (rarebit.member_variants.ARMS: B0, S1, "
                                 "M1, M2, T1, X1, K1, K2, A1, A2, O1, O2, G1, Z1 to Z8) into --output-dir (required "
                                 "with --arm)")
    p.add_argument("--seeds",
                   help="with --arm: comma-separated member seeds (an arm uses its first n_seeds; default: the "
                        "package's)")
    p.add_argument("--offset-dir", type=Path, help="with --arm B0: also write arm S2 (type-aware offset) there")
    p.add_argument("--rebalance-dirs", help="with --arm B0: R1=DIR,R2=DIR also writes arms R1 (final layer retrained "
                                            "with balanced draws) and R2 (normalized class weights) there")
    a = p.parse_args(argv)
    # without --families an arm trains its own families
    families = None if a.families is None else csv_list(a.families)
    if families == []:
        raise SystemExit("--families: name at least one family")
    if a.arm:
        from rarebit.member_variants import ARMS, train_variant
        from rarebit.mlp_members import SEEDS

        if a.arm not in ARMS:
            raise SystemExit(f"--arm {a.arm!r}: not an arm; the arms are {', '.join(ARMS)}")
        if a.recover_weights or a.weights is not None:
            raise SystemExit("--weights and --recover-weights do not apply with --arm (variant members are written "
                             "without weights)")
        if a.output_dir is None:
            raise SystemExit("--arm needs --output-dir (variant members never go into the run)")
        try:
            seeds = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else SEEDS
        except ValueError:
            raise SystemExit(f"--seeds {a.seeds!r}: give whole numbers separated by commas") from None
        rebalance = None
        if a.rebalance_dirs:
            rebalance = named_dirs(csv_list(a.rebalance_dirs), "--rebalance-dirs")
            if set(rebalance) != {"R1", "R2"} or a.arm != "B0":
                raise SystemExit("--rebalance-dirs needs --arm B0 and exactly R1=DIR,R2=DIR")
        _need_file(a.contract, "--contract")
        _need_run(a.run)
        train_variant(a.contract, a.run, a.output_dir, a.arm, families=families, device=a.device, seeds=seeds,
                      folds=a.folds, training_condition=a.training_condition, offset_dir=a.offset_dir,
                      rebalance_dirs=rebalance)
        return
    if a.seeds or a.offset_dir or a.rebalance_dirs:
        raise SystemExit("--seeds, --offset-dir and --rebalance-dirs need --arm")
    families = csv_list(MEMBER_FAMILIES) if families is None else families
    _need_file(a.contract, "--contract")
    _need_run(a.run)
    if a.recover_weights:
        from rarebit.mlp_members import recover_weights

        if a.weights is not None:
            raise SystemExit("--weights does not apply with --recover-weights, which adds the weights of final fits")
        report = recover_weights(a.contract, a.run, a.output_dir, families=families, device=a.device, folds=a.folds,
                                 training_condition=a.training_condition)
        bad = [f for f in report["fits"] if not f["equal"]]
        print(f"{len(report['fits']) - len(bad)} of {len(report['fits'])} refits equal the stored predictions")
        if bad:
            raise SystemExit(f"{len(bad)} refits differ; no weights were written for them (weights_recovery.json)")
        return
    from rarebit.mlp_members import train_members

    train_members(a.contract, a.run, a.output_dir, families=families, device=a.device, folds=a.folds,
                  training_condition=a.training_condition, weights=a.weights or "final")


def _export(argv):
    p = argparse.ArgumentParser(prog="rarebit export", description="Write one self-contained model folder per outer "
                                "fold of a finished library, for `rarebit predict`. Each fold's library step is "
                                "recomputed first; a fold that does not reproduce the stored library is refused.")
    p.add_argument("--contract", type=Path, required=True, help="the dataset_contract.json the runs used")
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR", help="as given to `rarebit library`")
    p.add_argument("--members", action="append", default=[], metavar="NAME=DIR", help="as given to `rarebit library`")
    p.add_argument("--library", type=Path, required=True, help="the `rarebit library` output folder")
    p.add_argument("--output", type=Path, required=True, help="the model folder to write")
    p.add_argument("--folds", nargs="+", help="outer folds to export (default: all)")
    p.add_argument("--families", help="libraries without library_settings.json: as given to `rarebit library`")
    p.add_argument("--former-runs", nargs="*")
    p.add_argument("--reference-run")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--calibration")
    p.add_argument("--training-condition")
    p.add_argument("--test-condition")
    p.add_argument("--fold-exclusions", type=Path)
    p.add_argument("--no-novelty", action="store_true", help="leave out the novelty score")
    a = p.parse_args(argv)
    from rarebit.bundle import export_bundle

    _need_file(a.contract, "--contract")
    report = export_bundle(a.contract, named_dirs(a.run, "--run"), a.library, a.output,
                           members=named_dirs(a.members, "--members") or None, folds=a.folds,
                           families=None if a.families is None else csv_list(a.families),
                           former_runs=a.former_runs, reference_run=a.reference_run, max_steps=a.max_steps,
                           calibration=a.calibration, training_condition=a.training_condition,
                           test_condition=a.test_condition, fold_exclusions=a.fold_exclusions,
                           novelty=not a.no_novelty)
    print(f"exported {len(report['exported'])} folds to {a.output}")
    if report["refused"]:
        raise SystemExit(f"refused (do not reproduce the stored library): {report['refused']}")


def _predict(argv):
    p = argparse.ArgumentParser(prog="rarebit predict", description="Type new cells with an `rarebit export` model "
                                "folder. Genes are matched by name; a missing panel gene is an error.")
    p.add_argument("--model", type=Path, required=True, help="an `rarebit export` folder")
    p.add_argument("--input", type=Path, required=True, help=".h5ad of raw counts")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--layer", help="read counts from this layer (default: X)")
    src.add_argument("--use-raw", action="store_true", help="read counts from adata.raw")
    p.add_argument("--donor-key", help="obs column copied into donor_id")
    p.add_argument("--fold", default="all", help="one outer fold, or all (default)")
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--no-novelty", action="store_true")
    p.add_argument("--output", type=Path, required=True, help="output .csv(.gz): one row per cell and fold")
    a = p.parse_args(argv)
    if a.output.name.lower().endswith(".json"):
        p.error("--output must be a .csv or .csv.gz file (predict writes a .json of the same name beside it)")
    from rarebit.bundle import Bundle, predict_cells, read_input, summarize_folds
    from rarebit.prepare import check_obs_columns

    _need_file(a.input, "--input")
    bundle = Bundle(a.model)
    counts, genes, cells, obs = read_input(a.input, layer=a.layer, use_raw=a.use_raw)
    if a.donor_key is not None:
        check_obs_columns(obs, [("--donor-key", a.donor_key)])
    donors = None if a.donor_key is None else obs[a.donor_key].astype(str).to_numpy()
    long, info = predict_cells(bundle, counts, genes, cells, donors, folds=a.fold, device=a.device,
                               novelty=not a.no_novelty)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(a.output, index=False)
    # the companion files are named from the output's name without its .csv or .csv.gz ending
    stem = next((a.output.name[:-len(end)] for end in (".csv.gz", ".csv") if a.output.name.lower().endswith(end)),
                a.output.name)
    summary = a.output.with_name(f"{stem}_summary.csv.gz")
    if long["fold"].nunique() > 1:
        summarize_folds(long).to_csv(summary, index=False)
        info["summary"] = str(summary)
        info["summary_note"] = "description only: no rule for combining folds has been tested"
    elif summary.exists():
        summary.unlink()  # left by an earlier output of this name with several folds
    info.update(input=str(a.input), output=str(a.output))
    a.output.with_name(f"{stem}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"{info['cells']} cells x {len(info['folds'])} folds -> {a.output}; novelty: {info['novelty']}; "
          f"cells without counts in the model's genes (sent to review): {info['cells_without_counts']}")


def _clean(argv):
    p = argparse.ArgumentParser(prog="rarebit clean", description="Per-fold label flags from inner out-of-fold "
                                "predictions (confident learning), for `rarebit train --fold-exclusions`.")
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR", help="a finished run (repeatable)")
    p.add_argument("--former-runs", nargs="*")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--guard", type=float, default=None, help="minimum estimated noise rate to clean (default 0.05)")
    p.add_argument("--output", type=Path, required=True, help="output .json")
    a = p.parse_args(argv)
    if a.max_steps < 1:
        p.error("--max-steps must be at least 1")
    from rarebit.library import clean_folds

    runs = named_dirs(a.run, "--run")
    payload = clean_folds(a.contract, runs, former_runs=a.former_runs, max_steps=a.max_steps, guard=a.guard)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=1) + "\n")
    n = sum(len(r["excluded"]) for r in payload["folds"].values())
    print(f"wrote {a.output}: {n} fold-cell exclusions over {len(payload['folds'])} folds")


def _suspects(argv):
    p = argparse.ArgumentParser(prog="rarebit suspects", description="Per-cell suspect-label report from held-out "
                                "predictions (confident learning).")
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True,
                   help="library_predictions.csv.gz, or a run's predictions.csv.gz with --method")
    p.add_argument("--method", help="method to read from a run's predictions.csv.gz (e.g. global_former_raw)")
    p.add_argument("--withheld-class", help="the class the predictions were trained without (default: the class with "
                                            "no p_<class> column, if any)")
    p.add_argument("--output", type=Path, required=True, help="output .csv(.gz); a .json summary is written beside it")
    a = p.parse_args(argv)
    _need_file(a.contract, "--contract")
    _need_file(a.predictions, "--predictions")
    from rarebit.noise import suspect_report

    table, summary = suspect_report(a.contract, a.predictions, method=a.method, withheld_class=a.withheld_class)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.output, index=False)
    stem = next((a.output.name[:-len(end)] for end in (".csv.gz", ".csv") if a.output.name.lower().endswith(end)),
                a.output.name)  # the output's name without its .csv or .csv.gz ending, as for predict
    a.output.with_name(stem + "_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"estimated noise rate {summary['estimated_noise_rate']:.3f}; {summary['flagged']} of {summary['rows']} "
          f"labels flagged; wrote {a.output}")


CONFIG_KEYS = {"prepare", "dataset_contract", "output_dir", "train", "library", "mlp_members", "former_runs",
               "max_steps", "calibration"}
TRAIN_KEYS = {"device", "epochs", "gene_budget", "batch_size", "flags"}


def _strings(value):
    """Whether a config value is a list of strings (command-line arguments)."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _whole(value):
    """A whole-number JSON float (10.0) as its integer; any other value as it is."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _train_args(train):
    """The rarebit train options a config's train section gives every run, the device aside: epochs, gene_budget
    and batch_size (a whole-number float such as 10.0 gives its integer), then flags."""
    argv = []
    for key in ["epochs", "gene_budget", "batch_size"]:
        if key in train:
            argv += ["--" + key.replace("_", "-"), str(_whole(train[key]))]
    return argv + list(train.get("flags", []))


def check_config(cfg):
    """Stop, before anything runs, on a config rarebit run cannot use as given: an unknown key (a typo; keys
    starting with "_" are comments), a missing key, a value of the wrong kind, prepare options that
    rarebit prepare would refuse, or train options (train and each library run's) that rarebit train would."""
    def stop(message):
        raise SystemExit(f"config: {message}")

    def unknown(section, known):
        return sorted(k for k in section if k not in known and not k.startswith("_"))

    if not isinstance(cfg, dict):
        stop(f"expected a JSON object, not {cfg!r}")
    for key in ("prepare", "train"):
        if key in cfg and not isinstance(cfg[key], dict):
            stop(f"{key!r} must be a JSON object, not {cfg[key]!r}")
    blank = ["--input", "-", "--output-dir", "-", "--label-key", "-", "--donor-key", "-"]
    problems = {"": unknown(cfg, CONFIG_KEYS), "train.": unknown(cfg.get("train", {}), TRAIN_KEYS),
                "prepare.": unknown(cfg.get("prepare", {}), set(vars(_prepare_parser().parse_args(blank))))}
    bad = [prefix + k for prefix, keys in problems.items() for k in keys]
    if bad:
        stop(f"unknown keys {bad} (known: {sorted(CONFIG_KEYS)}; train: {sorted(TRAIN_KEYS)})")
    for key in ("output_dir", "library"):
        if key not in cfg:
            stop(f"{key!r} is required")
    if ("prepare" in cfg) == ("dataset_contract" in cfg):
        stop("give either 'prepare' or 'dataset_contract'")
    library, example = cfg["library"], '{"base": []}'
    if not isinstance(library, dict) or not library:
        stop(f"'library' must map each run name to its extra rarebit train options, as in {example}, not {library!r}")
    for name, extra in library.items():
        if name.startswith("_"):
            stop(f"library: {name!r}: a run name cannot start with '_' (elsewhere such keys are comments)")
        if name in ("", ".", "..", "library") or "/" in name or "\\" in name:
            stop(f"library: {name!r} cannot name a run folder in output_dir (output_dir/library holds the library)")
        if not _strings(extra):
            stop(f"library: {name!r} must map to a list of rarebit train options (strings), not {extra!r}")
    if not _strings(cfg.get("train", {}).get("flags", [])):
        stop(f"train.flags must be a list of rarebit train options (strings), not {cfg['train']['flags']!r}")
    kinds = {"output_dir": (str, "a path"), "dataset_contract": (str, "a path"), "mlp_members": (bool, "true or false")}
    for key, (kind, text) in kinds.items():
        # JSON true and false are bool, which Python also counts as int
        if key in cfg and (not isinstance(cfg[key], kind) or isinstance(cfg[key], bool) != (kind is bool)
                           or cfg[key] == ""):
            stop(f"{key!r} must be {text}, not {cfg[key]!r}")
    steps = _whole(cfg.get("max_steps", 20))  # a whole-number float (20.0) counts as its integer
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        stop(f"'max_steps' must be a whole number of at least 1, not {cfg['max_steps']!r}")
    if cfg.get("calibration") not in [None, *CALIBRATION_CHOICES]:
        stop(f"'calibration' must be one of {CALIBRATION_CHOICES}, not {cfg['calibration']!r}")
    former = cfg.get("former_runs")
    if former is not None and (not _strings(former) or set(former) - set(library)):
        stop(f"'former_runs' must list runs of the library ({sorted(library)}), not {former!r}")
    if cfg.get("mlp_members") is False and len(library) == 1:
        ignored = [key for key in ["calibration", "max_steps", "former_runs"] if cfg.get(key) is not None]
        if ignored:
            stop(f"{ignored} would be ignored: one run without the MLP members (\"mlp_members\": false) makes no "
                 "library (its calls are the run's global_former_raw); remove them, or add a run")
    if "prepare" in cfg:
        _prepare_args(cfg["prepare"])
    # every run's train options as rarebit train parses and checks them, so a bad one stops before any run trains
    from rarebit import harness

    common = ["--dataset-contract", "-", "--output-dir", "-"] + _train_args(cfg.get("train", {}))
    for where, extra in [("train", []), *((f"library: {name!r}", extra) for name, extra in library.items())]:
        try:
            harness.check_options(harness.build_parser(harness.OptionParser).parse_args(common + extra))
        except InputError as error:
            stop(f"{where}: {error}")


# run_contract.json keys that record where a run trained and with which code, not what it trained
WHERE_KEYS = {"output_dir", "dataset_contract", "device", "torch_threads", "code_hash"}


def _settings_changed(run, argv):
    """How a run's settings (its run_contract.json) differ from those rarebit train would record for argv: the
    train options and the dataset contract (its contract_hash and counts_sha256), not WHERE_KEYS."""
    from rarebit import harness
    from rarebit.stacked_cvae.artifacts import digest
    from rarebit.stacked_cvae.datasets import contract_hash, run_settings

    args = harness.build_parser().parse_args(argv)
    contract = json.loads(args.dataset_contract.read_text())
    new = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    new.update(source_sha256=contract["counts_sha256"], contract_hash=contract_hash(contract))
    if args.fold_exclusions is not None and args.fold_exclusions.is_file():
        new["fold_exclusions_file_sha256"] = digest(args.fold_exclusions)
    old = run_settings(run)
    return [f"{k} {old.get(k)!r} -> {new.get(k)!r}" for k in sorted((set(old) | set(new)) - WHERE_KEYS)
            if old.get(k) != new.get(k)]


def _run(argv):
    p = argparse.ArgumentParser(prog="rarebit run", description="Train and select a library from a JSON config. "
                                "Paths in the config are relative to the working directory.")
    p.add_argument("config", type=Path)
    p.add_argument("--device", help="override the config's train.device (auto, cpu, gpu or cuda:N; the default is "
                                    "the config's, else auto)")
    p.add_argument("--smoke", action="store_true", help="one outer fold, one seed per member (engineering check)")
    a = p.parse_args(argv)
    _need_file(a.config, "config")
    from rarebit import harness
    from rarebit.library import FAMILIES, select_library
    from rarebit.mlp_members import SEEDS, train_members

    try:
        cfg = json.loads(a.config.read_text())
    except json.JSONDecodeError as error:
        raise SystemExit(f"config {a.config}: not valid JSON ({error})") from None
    check_config(cfg)
    if "prepare" in cfg:
        # parsed as rarebit prepare parses its options; mappings may be inline or JSON paths
        contract = _prepare(settings=cfg["prepare"])
    else:
        contract = Path(cfg["dataset_contract"])
        _need_file(contract, "dataset_contract")
    out = Path(cfg["output_dir"])
    train = cfg.get("train", {})
    device = resolve_device(a.device or train.get("device", "auto"))
    common = ["--dataset-contract", str(contract), "--device", device] + _train_args(train)
    if a.smoke:
        common.append("--smoke")
    runs = {name: out / name for name in cfg["library"]}
    run_args = {name: common + ["--output-dir", str(run)] + list(cfg["library"][name]) for name, run in runs.items()}
    # a finished run is skipped only when this config would train it the same way; all are checked before training
    finished = [name for name, run in runs.items() if (run / "execution_manifest.json").exists()]
    for name in finished:
        run = runs[name]
        # a smoke run trains one fold only, so it never stands in for a full run (or the reverse)
        if bool(json.loads((run / "execution_manifest.json").read_text()).get("engineering_smoke")) != a.smoke:
            kind = "a --smoke" if not a.smoke else "a full"
            raise SystemExit(f"{name}: {run} holds {kind} run; use another output_dir or remove {run}")
        changed = _settings_changed(run, run_args[name])
        if changed:
            raise SystemExit(f"{name}: {run} was trained with other settings than this config gives "
                             f"({'; '.join(changed)}); use another output_dir or remove {run}")
    for name, run in runs.items():
        if name in finished:
            print(f"{name}: already complete, skipped", flush=True)
            continue
        args = run_args[name] + (["--resume"] if run.exists() else [])
        print(f"{name}: rarebit train {' '.join(args)}", flush=True)
        harness.main(args)
    # the regularized MLP members; "mlp_members": false pools former, raw and encoder only
    members = cfg.get("mlp_members", True)
    if members:
        for name, run in runs.items():
            print(f"{name}: rarebit members --run {run}", flush=True)
            train_members(contract, run, device=device, seeds=SEEDS[:1] if a.smoke else SEEDS)
    if members or len(runs) > 1:
        select_library(contract, runs, out / "library", former_runs=cfg.get("former_runs"),
                       families="auto" if members else FAMILIES, max_steps=_whole(cfg.get("max_steps", 20)),
                       calibration=cfg.get("calibration"))
        print(f"library predictions: {out / 'library' / 'library_predictions.csv.gz'}")
    else:
        run = next(iter(runs.values()))
        print(f"single configuration: calls are method global_former_raw in {run / 'predictions.csv.gz'}")


def _novelty(argv):
    p = argparse.ArgumentParser(prog="rarebit novelty", description="Continuous novelty score (how unlike every "
                                "training type a cell is) for the folds of a finished `rarebit train` run. New runs "
                                "write it themselves; use this for runs trained before rarebit 1.1.")
    p.add_argument("--contract", type=Path, required=True, help="the dataset_contract.json the run used")
    p.add_argument("--run", type=Path, required=True, help="a finished `rarebit train` run")
    p.add_argument("--output-dir", type=Path, help="default: the run itself (then `rarebit library` finds it)")
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--folds", nargs="+", help="outer folds (default: all finished)")
    p.add_argument("--overwrite", action="store_true", help="recompute folds that already have novelty.csv.gz")
    a = p.parse_args(argv)
    from rarebit.novelty import run_novelty

    _need_file(a.contract, "--contract")
    _need_run(a.run)
    written = run_novelty(a.contract, a.run, a.output_dir, device=a.device, folds=a.folds, overwrite=a.overwrite)
    print(f"wrote {len(written)} novelty.csv.gz file(s)")


def _roles(argv):
    p = argparse.ArgumentParser(prog="rarebit roles", description="Write the donor roles (outer folds, their "
                                "temperature, threshold, development and inner folds) that `rarebit train` would use.")
    p.add_argument("--contract", type=Path, required=True, help="dataset_contract.json")
    p.add_argument("--output", type=Path, required=True, help="output donor_roles.json")
    p.add_argument("--outer-folds", type=int, help="as `rarebit train --outer-folds` (default: one per donor)")
    a = p.parse_args(argv)
    from rarebit.release import write_roles

    roles = write_roles(a.contract, a.output, outer_folds=a.outer_folds)
    print(f"wrote {len(roles['outer_folds'])} outer folds to {a.output}")


def _release(argv):
    p = argparse.ArgumentParser(
        prog="rarebit release",
        description="Release another classifier's calls under the library's calibration. Per outer fold of --roles, "
                    "DIR/<outer>/final.csv.gz holds the final model's probabilities for the fold's temperature, "
                    "threshold and test cells, and DIR/<outer>/oof.csv.gz the out-of-fold probabilities of its "
                    "development cells (each from a model that did not train on that cell's donor; not needed for "
                    "held_out). Columns: cell_barcode, then one column per class of the contract.")
    p.add_argument("--contract", type=Path, required=True, help="dataset_contract.json")
    p.add_argument("--roles", type=Path, required=True, help="donor_roles.json (`rarebit roles` or a finished run)")
    p.add_argument("--predictions", type=Path, required=True, metavar="DIR", help="per-fold probability tables")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--calibration", default="every_donor_bound",
                   choices=CALIBRATION_CHOICES,
                   help="as `rarebit library --calibration` (default every_donor_bound)")
    p.add_argument("--training-condition", help="keep only this condition's labels in calibration")
    p.add_argument("--test-condition", help="frame only this condition's test cells")
    _add_release_options(p)
    a = p.parse_args(argv)
    _need_file(a.contract, "--contract")
    _need_file(a.roles, "--roles")
    from rarebit.release import read_roles, release_frames

    release_options, support = _release_options(a)
    names = [r["outer"] for r in read_roles(a.roles)]
    final = {o: a.predictions / o / "final.csv.gz" for o in names}
    oof = None if a.calibration == "held_out" else {o: a.predictions / o / "oof.csv.gz" for o in names}
    for f in list(final.values()) + list((oof or {}).values()):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    out = release_frames(a.contract, a.roles, final, oof, calibration=a.calibration,
                         training_condition=a.training_condition, test_condition=a.test_condition,
                         output_dir=a.output_dir, release_options=release_options)
    if support is not None:
        _write_support(support, a.output_dir / "release_folds.csv", a.output_dir)
    print(f"released {out.resolution.eq('broad_identity').mean():.3f} of {len(out)} test cells; "
          f"wrote {a.output_dir / 'release_predictions.csv.gz'}")


def _vote(argv):
    p = argparse.ArgumentParser(prog="rarebit vote", description="Neighbor vote for withheld calls of one run.")
    p.add_argument("--run", type=Path, required=True, help="a finished `rarebit train` output folder")
    p.add_argument("--embedding", type=Path, required=True, help=".h5ad whose obsm holds the embedding")
    p.add_argument("--obsm", default="X_pca", help="obsm key of the embedding (default X_pca)")
    p.add_argument("--method", default="global_former_raw")
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--contract", type=Path, help="the run's dataset_contract.json (default: the one the run records; "
                                                 "give it when the dataset has moved)")
    p.add_argument("--output", type=Path, required=True, help="output .csv(.gz)")
    a = p.parse_args(argv)
    if a.n_neighbors < 1:
        p.error("--n-neighbors must be at least 1")
    _need_run(a.run)
    _need_file(a.embedding, "--embedding")
    if a.contract is not None:
        _need_file(a.contract, "--contract")
    import anndata as ad

    from rarebit.neighbors import vote_run

    emb = ad.read_h5ad(a.embedding)
    if a.obsm not in emb.obsm:
        raise InputError(f"--obsm {a.obsm!r} is not in {a.embedding}; its obsm keys: {sorted(emb.obsm.keys())}")
    res = vote_run(a.run, emb.obsm[a.obsm], emb.obs_names, method=a.method, n_neighbors=a.n_neighbors,
                   contract=a.contract)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    res.rename_axis("cell_barcode").to_csv(a.output)
    print(res["label_source"].value_counts().to_string())


def main(argv=None):
    """The rarebit command. Progress records are printed to standard output; an error a user can fix
    (rarebit.errors) stops the command with its message instead of a traceback."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return
    configure_logging()
    command, rest = argv[0], argv[1:]
    commands = {"toy": _toy, "prepare": _prepare, "library": _library, "run": _run, "vote": _vote,
                "clean": _clean, "suspects": _suspects, "members": _members, "novelty": _novelty,
                "roles": _roles, "release": _release, "export": _export, "predict": _predict}
    if command != "train" and command not in commands:
        print(USAGE)
        raise SystemExit(f"unknown command {command!r}")
    try:
        if command == "train":
            from rarebit import harness

            return harness.main(rest)
        commands[command](rest)
    except RarebitError as error:
        raise SystemExit(f"rarebit {command}: {error}") from None


if __name__ == "__main__":
    main()
