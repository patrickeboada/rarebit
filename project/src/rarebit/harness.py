"""Donor-held-out training and prediction for one ensemble configuration (rarebit train).

Per outer fold, one donor group is the test set; temperature, threshold and development donors are
disjoint from it (stacked_cvae.splits.grouped_roles). Each member family is fitted on three inner
folds of the development donors (out-of-fold predictions for the stacks) and once on all
development donors (the final model that predicts every cell). The fold's predictions.csv.gz
holds the calibrated calls for its test donors only, so every cell is predicted by models that never
saw its donor.
"""

from __future__ import annotations
import argparse
import dataclasses
import json
import shutil
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
import torch
from rarebit.count_cvae import PureCvaeError
from rarebit.devices import AUTO, HELP as DEVICE_HELP, configure_threads, device_name, resolve_device
from rarebit.errors import InputError, MismatchError, MissingInputError, RunExistsError
from rarebit.stacked_cvae.training import fit_member
from rarebit.stacked_cvae.models import configurations
from rarebit.stacked_cvae.splits import indices, role_rows
from rarebit.stacked_cvae.artifacts import write_json, digest, log
from rarebit.stacked_cvae.inference import restore_checkpoint, predict_counts
from rarebit.stacked_cvae.datasets import (
    contract_hash,
    fold_fit_eligible,
    load_benchmark,
    load_fold_exclusions,
    run_settings,
)
from rarebit.stacked_cvae.marker_targets import marker_mode_convex_fit
from rarebit.stacked_cvae.splits import grouped_roles
from rarebit.diagnostics import (
    latent_typicality_fit,
    latent_typicality_apply,
    depth_aware_novelty_fit,
    depth_aware_novelty_apply,
    marker_program_scores,
    unrepresented_marker_score,
    marker_review_fit,
)
from rarebit.provenance import audit_fit_genealogy, stable_hash, source_dependency_hashes
from rarebit.stacking import global_convex_fit, apply_cvae_stack
from rarebit.temperature import apply_temperature_scaling
from rarebit.stress import perturb_counts, donor_equal_profile

SCENARIOS = [
    "clean",
    "depth_50pct",
    "depth_20pct",
    "expression_dropout_20pct",
    "ambient_10pct",
    "synthetic_doublet_50pct",
]

# the member families rarebit train fits, with their seeds (rarebit members adds the regularized MLPs); --smoke fits
# SMOKE_SEED only, and --reduced-comparators leaves out restricted
FAMILY_SEEDS = {
    "former": (2718,),
    "raw": (2718, 16180, 31415),
    "restricted": (2718, 16180, 31415),
    "encoder": (2718,),
}
SMOKE_SEED = 2718


from rarebit.stacked_cvae.calibration import (
    calibrated_prediction_frame as calibrated_prediction_frame,
)
from rarebit.stacked_cvae.calibration import fit_calibration as fit_calibration
from rarebit.stacked_cvae.baselines import (
    replay_simple_baselines as replay_simple_baselines,
)
from rarebit.stacked_cvae.baselines import simple_baselines as simple_baselines
from rarebit.stacked_cvae.evaluation import summarize as summarize

from rarebit.stacked_cvae.options import TrainingOptions


TRUE_WORDS, FALSE_WORDS = {"1", "true", "yes"}, {"0", "false", "no"}
# config fields kept in the configuration record but read by no code in this package
INERT_FIELDS = {"gradient_strategy", "use_boundary_genes", "use_swa", "sampler_mode", "hard_boundary_weight",
                "maximum_sampling_weight_ratio", "gradient_audit_interval", "conformal_alpha",
                "confidence_threshold", "margin_threshold", "entropy_threshold"}
# distillation needs a teacher's probabilities, which no command passes (fit_member gives the loss None)
DISTILLATION_FIELDS = {"use_distillation", "distillation_scope", "distillation_weight",
                       "distillation_boundary_margin"}
# config fields that the run's own options replace in every member's fit
RUN_OPTION_FIELDS = {"batch_size": "--batch-size", "max_epochs": "--epochs", "n_top_genes": "--gene-budget"}
# the settings that read min_group_size (nb_cvae.generalized_cvae_loss): the conditional covariance penalty of these
# factorization modes and these donor penalties, each with groups of at least max(3, min_group_size // 4) cells
GROUP_FACTORIZATIONS = ("parent_conditional_covariance", "donor_class_conditional_covariance")
GROUP_DONOR_PENALTIES = ("group_dro", "fishr", "sinkhorn")


def member_overrides(items, cfg):
    """The --member-override items (FIELD=VALUE) as values of cfg's field types; a malformed item, or a field that
    would have no effect, fails loudly."""
    types = {f.name: type(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise InputError(f"--member-override {item!r}: expected FIELD=VALUE")
        if key not in types:
            raise InputError(f"unknown member field {key!r}")
        if key in RUN_OPTION_FIELDS:
            raise InputError(f"--member-override {item!r}: {key} has no effect, because every member uses the run's "
                             f"{RUN_OPTION_FIELDS[key]}; set that option instead")
        if key in INERT_FIELDS:
            raise InputError(f"--member-override {item!r}: {key} has no effect in rarebit (the field is kept only in "
                             "the configuration record)")
        if key in DISTILLATION_FIELDS:
            raise InputError(f"--member-override {item!r}: {key} has no effect in rarebit (distillation needs a "
                             "teacher model, which no command passes)")
        if key == "seed":
            raise InputError(f"--member-override {item!r}: every seed of a member would become this one, so its "
                             "seeds would be one fit repeated; the members take their seeds from the run")
        t = types[key]
        if t is bool:
            word = value.strip().lower()
            if word not in TRUE_WORDS | FALSE_WORDS:
                raise InputError(f"--member-override {item!r}: {key} takes true or false")
            overrides[key] = word in TRUE_WORDS
        else:
            try:
                overrides[key] = t(value)
            except ValueError:
                raise InputError(f"--member-override {item!r}: {key} takes a {t.__name__}") from None
    return overrides


def role_groups(data, role, eligible, *, test_condition=None):
    """The roles of one outer fold that must hold cells, as (what, donors, rows) with eligible as the fit-eligible
    cells, and the test rows."""
    rows = role_rows({**data, "fit_eligible": eligible}, role, test_condition=test_condition)
    groups = [(what, role[key], rows[key]) for what, key in (
        ("development", "development"), ("temperature", "temperature"), ("threshold", "threshold"),
        ("final optimizer", "final_optimize"), ("final checkpoint", "final_checkpoint"))]
    for inner in role["inner"]:
        for what, key in (("optimizer", "optimize"), ("checkpoint", "checkpoint")):
            names = inner[key]
            groups.append((f"{inner['fold']} {what}", names, np.flatnonzero(eligible & np.isin(data["donors"], names))))
    return groups, rows["test"]


# the temperature, threshold and checkpoint roles fit a temperature, release thresholds or a checkpoint on their
# labeled cells, so each needs at least this many
MIN_ROLE_CELLS = 12


def role_minimum(what):
    """The fewest labeled cells a role of role_groups may have."""
    return MIN_ROLE_CELLS if what in ("temperature", "threshold") or what.endswith("checkpoint") else 1


def check_roles(data, roles, *, test_condition=None):
    """Stop before any training when an outer fold would have an empty role, or a temperature, threshold or
    checkpoint role with fewer than MIN_ROLE_CELLS labeled cells; name the fold, role, donors and count.

    With --training-condition only that condition's cells are fitted and calibrated, and with --test-condition
    only that condition's cells of the test donors are predicted, so every donor needs cells of both conditions.
    Each fold is checked with its own --fold-exclusions applied, as its fits see the cells.
    """
    problems, excluded, few = [], 0, 0
    for role in roles:
        eligible = fold_fit_eligible(data, role["outer"])
        groups, test = role_groups(data, role, eligible, test_condition=test_condition)
        unexcluded = groups if eligible is data["fit_eligible"] else role_groups(
            data, role, data["fit_eligible"], test_condition=test_condition)[0]
        for (what, names, found), (_, _, before) in zip(groups, unexcluded):
            least = role_minimum(what)
            if len(found) >= least:
                continue
            cells = (f"{len(found)} labeled training cell{'' if len(found) == 1 else 's'}" if len(found)
                     else "no labeled training cells")
            under = f" (it needs at least {least})" if len(found) else ""
            if len(before) >= least:
                excluded += 1
                problems.append(f"{role['outer']}: its --fold-exclusions leave {cells} for the {what} donors "
                                f"{list(names)}{under}")
            else:
                few += bool(len(found))
                problems.append(f"{role['outer']}: {cells} for the {what} donors {list(names)}{under}")
        if not len(test):
            problems.append(f"{role['outer']}: no cells of test condition {test_condition!r} in the test donors "
                            f"{list(role['test'])}")
    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        advice = []
        if excluded:
            advice.append("Fold exclusions must leave labeled cells in every role of every fold, and at least "
                          f"{MIN_ROLE_CELLS} in its temperature, threshold and checkpoint roles.")
        if few:
            advice.append(f"The temperature, threshold and checkpoint roles need at least {MIN_ROLE_CELLS} labeled "
                          "cells each: leave donors with fewer labeled cells out of the dataset.")
        if len(problems) > excluded + few:
            advice.append("Every donor needs labeled cells of the training condition and cells of the test "
                          "condition; designs with one condition per donor are not supported.")
        raise InputError("; ".join(problems[:5]) + more + ". " + " ".join(advice))


@dataclasses.dataclass
class Fold:
    """One outer fold as its steps see it: the run's data with this fold's exclusions applied, the run's settings,
    the fold's donor roles and output folder, the classes, and the cells of each role."""

    data: dict
    args: argparse.Namespace
    role: dict
    out: Path
    classes: list
    training_options: TrainingOptions
    dev: np.ndarray  # development donors' cells that are fitted
    temp: np.ndarray  # temperature donors' cells
    threshold: np.ndarray  # threshold donors' cells
    train: np.ndarray  # the final fit's optimizer cells
    test: np.ndarray  # test donors' cells (of --test-condition)

    @property
    def name(self):
        return self.role["outer"]

    @property
    def held_out(self):
        """The donors no member fit of this fold may use: its test, temperature and threshold donors."""
        return self.role["test"] + self.role["temperature"] + self.role["threshold"]


@dataclasses.dataclass
class FoldMembers:
    """The fold's fitted members, per family: the seeds' mean inner out-of-fold probabilities on the development
    cells (oof), the final fits' mean probabilities on every cell with the seeds' latents side by side (final), and
    the final checkpoints (paths); every fit's record in fitting order (receipts) and the fits taken from another
    run (reuse)."""

    oof: dict
    final: dict
    receipts: list
    paths: dict
    reuse: list


@dataclasses.dataclass
class Diagnostics:
    """global_former_raw's atypicality diagnostics, fitted on the threshold donors: the latent typicality of each
    class (from the final fit's optimizer cells), depth-aware cuts for latent distance and reconstruction residual,
    and the cut for a stronger marker program outside the trained classes."""

    typicality: dict
    latent_cut: dict
    residual_cut: dict
    marker_cut: dict
    programs: dict
    marker_applicable: bool
    availability: dict

    def record(self, withheld_class):
        return dict(
            latent=self.latent_cut,
            residual=self.residual_cut,
            marker=self.marker_cut,
            marker_review_applicable=self.marker_applicable,
            marker_availability=self.availability,
            marker_prior_available_for_omitted_type=(
                withheld_class in self.programs if withheld_class else False
            ),
        )


def open_fold(data, args, role, training_options):
    """The fold's view of the run: exclusions applied, output folder made, every role with cells."""
    name = role["outer"]
    excluded = data.get("fold_exclude", {}).get(name)
    if excluded is not None:
        # in-fold label cleaning (``rarebit clean``): this fold's flagged development cells are never fitted
        # and never enter its stack readout; they are still predicted. With --semi-supervised they are demoted
        # to unlabeled instead, so semi-supervised members keep their expression but not their label.
        eligible = data["fit_eligible"]
        data = {**data, "fit_eligible": eligible & ~excluded}
        if data.get("semi_supervised"):
            # only fit-eligible cells: a cell of the withheld class or of another condition never enters training
            demoted = excluded & eligible
            unlabeled = data["unlabeled"] | demoted
            data.update(unlabeled=unlabeled, anchor=~unlabeled,
                        candidates=data["candidates"] | demoted[:, None])
    out = args.output_dir / name
    out.mkdir(parents=True, exist_ok=True)
    rows = role_rows(data, role, test_condition=args.test_condition)
    fold = Fold(data=data, args=args, role=role, out=out, classes=list(data["registry"].classes),
                training_options=training_options, dev=rows["development"], temp=rows["temperature"],
                threshold=rows["threshold"], train=rows["final_optimize"], test=rows["test"])
    if not all(len(x) for x in [fold.dev, fold.temp, fold.threshold, fold.train, fold.test]):
        raise ValueError("Empty protocol role.")
    return fold


def member_config(family, seed, args, training_options):
    """One member's configuration: the family's defaults for this seed with the run's options applied."""
    cfg = configurations([family], training_options, seed)[family]
    if family == "former" and args.retain_rare_supervision:
        cfg = dataclasses.replace(cfg, retain_unsupported_supervision=True)
    if family != "encoder":
        # the CVAE members' class-density head learns at this multiple of the base learning rate
        cfg = dataclasses.replace(cfg, head_lr_multiplier=float(args.head_lr_multiplier))
    if family != "former" and args.min_group_size is not None:
        # read only as GROUP_FACTORIZATIONS and GROUP_DONOR_PENALTIES say; the sampler's floor stays 12
        cfg = dataclasses.replace(cfg, min_group_size=int(args.min_group_size))
    if family != "former" and args.class_balance_mode is not None:
        # balanced-softmax or effective-number logit adjustment of the member loss, for classes with few labels
        cfg = dataclasses.replace(cfg, class_balance_mode=args.class_balance_mode)
    if family != "former" and args.member_override:
        # typed override of the member configuration's fields (--member-override FIELD=VALUE)
        cfg = dataclasses.replace(cfg, **member_overrides(args.member_override, cfg))
    return cfg


def obtain_fit(fold, reuse, family, cfg, train_names, checkpoint_names, assess_names, folder, *, final=False):
    """Fit one member, or with --reuse-nonformer-from take the identical fit (same counts, dataset contract,
    configuration, donors and cells) from that run: it is checked, copied into this run's folder and noted in reuse.
    Returns the fit and the folder that holds its checkpoint."""
    args, data = fold.args, fold.data
    if args.reuse_nonformer_from and family != "former":
        source = args.reuse_nonformer_from / folder.relative_to(args.output_dir)
        if not (source / "complete.json").is_file():
            raise MissingInputError(f"--reuse-nonformer-from: {source} holds no finished fit")
        old = json.loads((source / "started.json").read_text())
        receipt = json.loads((source / "complete.json").read_text())
        same = {
            "counts": old["source"] == args.source_sha256,
            # classes, parent groups and marker programs (counts.h5ad can be the same under another contract)
            "dataset contract": run_settings(args.reuse_nonformer_from).get("contract_hash") == args.contract_hash,
            "member configuration": old["config"] == dataclasses.asdict(cfg),
            "donors": old["train"] == sorted(train_names) and old["checkpoint"] == sorted(checkpoint_names)
            and old["evaluate"] == sorted(assess_names),
            "fit eligibility": old["fit_eligibility_policy"] == data["fit_eligibility_policy"],
            "checkpoint checksum": digest(source / "checkpoint.pt") == receipt["checkpoint_sha256"],
        }
        for key, names in [
            ("optimization", train_names),
            ("checkpoint", checkpoint_names),
        ]:
            idx = indices(data, names)
            idx = idx[data["fit_eligible"][idx]]
            same[f"{key} cells"] = (
                stable_hash(data["cells"][idx].tolist())
                == receipt["fit_record"][key + "_cell_hash"]
            )
        differ = [what for what, ok in same.items() if not ok]
        if differ:
            raise MismatchError(f"--reuse-nonformer-from: the fit in {source} differs from this run in "
                                f"{', '.join(differ)}")
        ar = np.load(source / "predictions.npz")
        # the run keeps its own copy, so its later steps (novelty, members, library, export) find every member
        shutil.copytree(source, folder, dirs_exist_ok=True)
        reuse.append(
            dict(
                source=str(source),
                checkpoint_sha256=receipt["checkpoint_sha256"],
                signature=receipt["signature"],
                source_code_hash=old["code"],
                prediction_sha256=digest(source / "predictions.npz"),
            )
        )
        return (
            dict(
                probability=ar["probability"],
                latent=ar["latent"],
                rows=ar["rows"],
                receipt=receipt,
            ),
            folder,
        )
    fit = fit_member(data, fold.training_options, fold.name, family, cfg, train_names, checkpoint_names,
                     assess_names, folder, final=final, forbidden_donors=fold.held_out)
    return fit, folder


def fit_members(fold, family_seeds):
    """Fit every family and seed on the fold's three inner folds (out-of-fold probabilities for the development
    cells) and once on all development donors (the final fit, which predicts every cell); seeds are averaged."""
    data, role, out = fold.data, fold.role, fold.out
    members = FoldMembers(oof={}, final={}, receipts=[], paths={}, reuse=[])
    for family, seeds in family_seeds.items():
        op = []
        fp = []
        lat = []
        members.paths[family] = []
        for seed in seeds:
            cfg = member_config(family, seed, fold.args, fold.training_options)
            p = np.full((len(data["y"]), len(fold.classes)), np.nan, dtype=np.float32)
            for inner in role["inner"]:
                fit, _ = obtain_fit(fold, members.reuse, family, cfg, inner["optimize"], inner["checkpoint"],
                                    inner["assess"], out / family / f"seed_{seed}" / inner["fold"])
                p[fit["rows"]] = fit["probability"]
                members.receipts.append(fit["receipt"]["fit_record"])
            if not np.isfinite(p[fold.dev]).all():
                raise ValueError("Incomplete inner OOF predictions.")
            op.append(p[fold.dev])
            fit, folder = obtain_fit(fold, members.reuse, family, cfg, role["final_optimize"],
                                     role["final_checkpoint"], sorted(set(data["donors"])),
                                     out / family / f"seed_{seed}" / "final", final=True)
            members.receipts.append(fit["receipt"]["fit_record"])
            fp.append(fit["probability"])
            lat.append(fit["latent"])
            members.paths[family].append(folder / "checkpoint.pt")
        members.oof[family] = np.mean(op, axis=0)
        members.final[family] = dict(
            probability=np.mean(fp, axis=0), latent=np.concatenate(lat, axis=1)
        )
    return members


def stack_readouts(fold, members):
    """The global_former_<family> stacks: cvae_hvg blended with raw, restricted or encoder by one weight fitted on
    the development cells' out-of-fold probabilities. Returns how each method is computed (member or stack), the
    fitted readouts, and every member's and stack's final probabilities on all cells."""
    data, dev, oof, final = fold.data, fold.dev, members.oof, members.final
    readout_eligible = data.get("readout_eligible", data["fit_eligible"])
    defs = {f: ("member", f) for f in final}
    readouts = {}
    allprob = {f: v["probability"] for f, v in final.items()}
    for family in ["raw", "restricted", "encoder"]:
        if family not in final:
            continue
        method = "global_former_" + family
        rmask = readout_eligible[dev]
        readout_fit = (
            marker_mode_convex_fit
            if data["fit_eligibility_policy"].get("readout_restricted")
            else global_convex_fit
        )
        fitted = readout_fit(
            oof["former"][rmask],
            oof[family][rmask],
            data["y"][dev][rmask],
            data["donors"][dev][rmask],
            fold.classes,
            data["cells"][dev][rmask],
        )
        defs[method] = ("global", family)
        readouts[method] = fitted
        allprob[method] = apply_cvae_stack(
            final["former"]["probability"], final[family]["probability"], fitted
        )
    return defs, readouts, allprob


def fit_baselines(fold, members, cal):
    """The logistic regression and nearest-centroid comparators, fitted on the final fit's optimizer cells over
    cvae_markers' gene panel and calibrated like the members; their calibrations are added to cal."""
    raw_payload = torch.load(members.paths["raw"][0], map_location="cpu", weights_only=False)
    baselines, record = simple_baselines(
        fold.data, fold.train, np.asarray(raw_payload["gene_positions"])
    )
    for method, p in baselines.items():
        cal[method] = fit_calibration(p, fold.data, fold.temp, fold.threshold, fold.classes)
    return baselines, record


def write_fold_records(fold, members, audit, readouts, cal, baseline_record):
    """The fold's fit records: comparators, stack readouts, calibration, fit genealogy and its audit, role cells."""
    data, out = fold.data, fold.out
    write_json(out / "simple_baseline_fit.json", baseline_record)
    write_json(out / "stack_readouts.json", readouts)
    write_json(out / "calibration.json", cal)
    write_json(out / "fit_genealogy.json", members.receipts)
    write_json(out / "upstream_audit.json", audit)
    write_json(
        out / "role_cell_audit.json",
        dict(
            development_cells=len(fold.dev),
            temperature_cells=len(fold.temp),
            threshold_cells=len(fold.threshold),
            optimizer_cells=len(fold.train),
            test_cells=len(fold.test),
            fit_eligibility=data["fit_eligibility_policy"],
            role_cell_hashes={
                k: stable_hash(data["cells"][v].tolist())
                for k, v in [
                    ("development", fold.dev),
                    ("temperature", fold.temp),
                    ("threshold", fold.threshold),
                    ("optimizer", fold.train),
                    ("test", fold.test),
                ]
            },
        ),
    )


def fit_diagnostics(fold, members, stack_probability, stack_calibration):
    """Fit global_former_raw's atypicality diagnostics on the threshold donors (see Diagnostics)."""
    data, train, threshold, args = fold.data, fold.train, fold.threshold, fold.args
    library = np.asarray(data["counts"].sum(1)).ravel()
    raw_z = members.final["raw"]["latent"]
    typ = latent_typicality_fit(
        raw_z[train], data["y"][train], data["donors"][train], n_classes=len(fold.classes)
    )
    distances = latent_typicality_apply(
        raw_z,
        apply_temperature_scaling(stack_probability, stack_calibration["temperature"]),
        typ,
    )
    latent_cut = depth_aware_novelty_fit(
        distances[threshold],
        library[threshold],
        data["y"][threshold],
        data["donors"][threshold],
    )
    programs = {
        k: v.split() if isinstance(v, str) else v
        for k, v in data["marker_programs"].items()
    }
    scores, program_names, _, availability = marker_program_scores(
        data["counts"], data["genes"], programs
    )
    # the marker review flag compares programs named after the classes with programs for other types: it needs both
    marker_applicable = bool(set(program_names) & set(fold.classes)) and bool(set(program_names) - set(fold.classes))
    marker_score = (
        unrepresented_marker_score(scores, program_names, fold.classes)[0]
        if marker_applicable
        else np.zeros(len(data["y"]))
    )
    marker_cut = marker_review_fit(
        marker_score[threshold], data["y"][threshold], data["donors"][threshold]
    )
    # reconstruction residuals from every raw seed (the call probabilities are unchanged)
    residuals = []
    for path in members.paths["raw"]:
        model, payload = restore_checkpoint(path, args.device)
        result = predict_counts(
            model,
            data["counts"][threshold][:, payload["gene_positions"]],
            device=args.device,
        )
        residuals.append(result["reconstruction_residual"])
        del model
    residual_cut = depth_aware_novelty_fit(
        np.mean(residuals, axis=0),
        library[threshold],
        data["y"][threshold],
        data["donors"][threshold],
    )
    return Diagnostics(typicality=typ, latent_cut=latent_cut, residual_cut=residual_cut, marker_cut=marker_cut,
                       programs=programs, marker_applicable=marker_applicable, availability=availability)


def replay_members(fold, members, counts, *, check_against=None):
    """Every family's mean probability over its seeds' final checkpoints on counts, and the raw seeds' latents and
    reconstruction residuals. With check_against (rows of the fold's cells), the replay must reproduce the final
    fits' probabilities on those rows."""
    device = fold.args.device
    probabilities = {}
    latents = []
    residual = []
    for family, checkpoints in members.paths.items():
        pieces = []
        for path in checkpoints:
            model, payload = restore_checkpoint(path, device)
            result = predict_counts(
                model,
                counts[:, payload["gene_positions"]],
                device=device,
                reconstruction=family == "raw",
            )
            pieces.append(result["probability"])
            if family == "raw":
                latents.append(result["latent"])
                residual.append(result["reconstruction_residual"])
            del model
        probabilities[family] = np.mean(pieces, axis=0)
        if check_against is not None and not np.allclose(
            probabilities[family], members.final[family]["probability"][check_against], atol=1e-5
        ):
            raise ValueError("Checkpoint replay drift.")
    return probabilities, latents, residual


def atypicality_flags(fold, diagnostics, probability, calibration, latents, residual, counts):
    """global_former_raw's three flags for the cells in counts: latent distance, reconstruction residual and a
    stronger marker program outside the trained classes, each against its threshold-donor cut."""
    calibrated = apply_temperature_scaling(probability, calibration["temperature"])
    distance = latent_typicality_apply(
        np.concatenate(latents, axis=1), calibrated, diagnostics.typicality
    )
    lib = np.asarray(counts.sum(1)).ravel()
    novelty = depth_aware_novelty_apply(distance, lib, diagnostics.latent_cut)
    rf = depth_aware_novelty_apply(
        np.mean(residual, axis=0), lib, diagnostics.residual_cut
    )
    ss, names, _, _ = marker_program_scores(
        counts, fold.data["genes"], diagnostics.programs
    )
    ms = (
        unrepresented_marker_score(ss, names, fold.classes)[0]
        if diagnostics.marker_applicable
        else np.zeros(len(fold.test))
    )
    mf = ms > diagnostics.marker_cut["threshold"]
    return novelty, rf, mf


def predict_scenarios(fold, members, defs, readouts, cal, baselines, baseline_record, diagnostics):
    """The test donors' calibrated calls from every member, stack and comparator, under each stress scenario (clean
    only with --no-stress). In the clean scenario the replay must reproduce the final fits."""
    data, test, train, classes = fold.data, fold.test, fold.train, fold.classes
    frames = []
    scenarios = SCENARIOS if not fold.args.no_stress else ["clean"]
    ambient = donor_equal_profile(data["counts"][train], data["donors"][train])
    for scenario in scenarios:
        if scenario == "synthetic_doublet_50pct" and len(set(data["truth"][test])) < 2:
            write_json(
                fold.out / "mixture_unavailable.json",
                dict(reason="test_units_have_only_one_reference_class"),
            )
            continue
        perturbed, partner = perturb_counts(
            data["counts"][test],
            scenario,
            seed=7021 + int(fold.name[-2:]),
            ambient_profile=ambient,
            labels=data["truth"][test],
        )
        probabilities, latents, residual = replay_members(
            fold, members, perturbed, check_against=test if scenario == "clean" else None
        )
        current = []
        for method, (kind, family) in defs.items():
            p = (
                probabilities[family]
                if kind == "member"
                else apply_cvae_stack(
                    probabilities["former"], probabilities[family], readouts[method]
                )
            )
            novelty = rf = mf = None
            if method == "global_former_raw":
                novelty, rf, mf = atypicality_flags(fold, diagnostics, p, cal[method], latents, residual, perturbed)
            current.append(
                calibrated_prediction_frame(
                    data,
                    test,
                    method,
                    scenario,
                    p,
                    cal[method],
                    classes,
                    novelty=novelty,
                    residual=rf,
                    marker_flag=mf,
                )
            )
        replayed = replay_simple_baselines(perturbed, baseline_record, len(classes))
        for method in baselines:
            if scenario == "clean" and not np.allclose(
                replayed[method], baselines[method][test], atol=1e-6
            ):
                raise ValueError("Simple baseline replay drift.")
            current.append(
                calibrated_prediction_frame(
                    data, test, method, scenario, replayed[method], cal[method], classes
                )
            )
        if partner is not None:
            for frame in current:
                frame["mixture_source_a"] = data["truth"][test]
                frame["mixture_source_b"] = data["truth"][test][partner]
        frames += current
    return pd.concat(frames, ignore_index=True)


def run_fold(data, args, role, family_seeds):
    """One outer fold, skipped when already finished. Fit the members on the development donors, then the stack
    readouts, calibration, comparators and atypicality diagnostics on the fold's own donors; predict the test donors
    under each stress scenario; write the fold's files, fold_complete.json last."""
    training_options = TrainingOptions.from_namespace(args)
    if (args.output_dir / role["outer"] / "fold_complete.json").exists():
        return
    fold = open_fold(data, args, role, training_options)
    data, out, name = fold.data, fold.out, fold.name
    log(
        "cross_dataset_outer_start",
        dataset=data["contract"]["dataset"],
        fold=name,
        test_donors=role["test"],
    )
    members = fit_members(fold, family_seeds)
    write_json(out / "frozen_member_reuse.json", members.reuse)
    audit = audit_fit_genealogy(name, members.receipts, forbidden_donors=fold.held_out)
    defs, readouts, allprob = stack_readouts(fold, members)
    # one calibration per member and stack (temperature and threshold donors)
    cal = {
        method: fit_calibration(p, data, fold.temp, fold.threshold, fold.classes)
        for method, p in allprob.items()
    }
    baselines, baseline_record = fit_baselines(fold, members, cal)
    write_fold_records(fold, members, audit, readouts, cal, baseline_record)
    diagnostics = fit_diagnostics(fold, members, allprob["global_former_raw"], cal["global_former_raw"])
    write_json(out / "diagnostics.json", diagnostics.record(args.withheld_class))
    frame = predict_scenarios(fold, members, defs, readouts, cal, baselines, baseline_record, diagnostics)
    frame.to_csv(out / "predictions.csv.gz", index=False)
    # continuous novelty score of the threshold and test cells (rarebit.novelty; read by `rarebit library`)
    from rarebit.novelty import fold_novelty

    fold_novelty(data, out, role, device=args.device, test_condition=args.test_condition).to_csv(
        out / "novelty.csv.gz", index=False)
    # marks the fold as finished
    write_json(
        out / "fold_complete.json",
        dict(
            status="complete",
            outer=name,
            role=role,
            classes=fold.classes,
            n_test=len(fold.test),
            family_seeds=family_seeds,
            prediction_sha256=digest(out / "predictions.csv.gz"),
            all_upstream_audits_passed=True,
            marker_diagnostics_scope="fixed_prior_known_calibration_only",
            independent_molecular_identity_validation=False,
        ),
    )
    log(
        "cross_dataset_outer_complete",
        dataset=data["contract"]["dataset"],
        fold=name,
        n_test=len(fold.test),
    )


def option_arguments(parser, options, command):
    """The command-line arguments for options given as keywords, named as argparse stores them (underscores for
    dashes): True or False for a switch, a list for a repeatable option, None to leave an option at its default."""
    actions = {a.dest: a for a in parser._actions if a.option_strings and a.dest != "help"}
    argv = []
    for name, value in options.items():
        action = actions.get(name)
        if action is None:
            raise InputError(f"{command} has no option {name!r}; options: {', '.join(sorted(actions))}")
        if value is None:
            continue  # the option keeps its default
        flag = next(s for s in action.option_strings if s.startswith("--"))
        if isinstance(action, argparse.BooleanOptionalAction):
            argv.append(flag if value else "--no-" + flag[2:])
        elif isinstance(action, argparse._StoreTrueAction):
            if value:
                argv.append(flag)
        elif isinstance(action, argparse._AppendAction):
            for item in [value] if isinstance(value, str) else value:
                argv += [flag, str(item)]
        else:
            argv += [flag, str(value)]
    return argv


class OptionParser(argparse.ArgumentParser):
    """An argument parser for options given from Python: a bad value is an InputError, where the command line
    prints its usage and exits with status 2."""

    def error(self, message):
        raise InputError(f"{self.prog}: {message}")


def train(dataset_contract, output_dir, **options):
    """rarebit train from Python, with the command's options as keywords (see rarebit.train); returns the run
    folder. An unknown option or a bad value is an InputError."""
    argv = ["--dataset-contract", str(dataset_contract), "--output-dir", str(output_dir)]
    argv += option_arguments(build_parser(), options, "rarebit train")
    train_with(build_parser(OptionParser).parse_args(argv))
    return Path(output_dir)


def build_parser(parser_class=argparse.ArgumentParser):
    p = parser_class(prog="rarebit train", description=__doc__.splitlines()[0])
    p.add_argument("--dataset-contract", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    # batch 512, up to 60 epochs, rare groups kept, head learning rate x20: with batch 2048 and 25 epochs the CVAE
    # class heads stayed untrained at the epoch cap
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--gene-budget", type=int, default=1000,
                   help="genes in each member's gene panel (default 1000; at least 100, which cvae_hvg needs)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--outer-folds", type=int)
    p.add_argument("--withheld-class")
    p.add_argument("--training-condition",
                   help="fit and calibrate on this condition's cells only (every donor needs labeled cells of it)")
    p.add_argument("--test-condition",
                   help="predict only this condition's cells of each test donor (every donor needs cells of it)")
    p.add_argument("--device", default=AUTO, help=DEVICE_HELP)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-stress", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reduced-comparators", action="store_true")
    p.add_argument("--retain-rare-supervision", action=argparse.BooleanOptionalAction, default=True,
                   help="keep donor x class groups under the group-size floor in the former member's "
                        "classification loss (default on; --no-retain-rare-supervision drops them, as before)")
    p.add_argument("--min-group-size", type=int, default=None, metavar="N",
                   help="N sets the smallest cell group, max(3, N // 4) cells, of the cvae_markers and cvae_boundary "
                        "members' conditional covariance penalty (factorization_mode parent_conditional_covariance or "
                        "donor_class_conditional_covariance) and group_dro, fishr and sinkhorn donor penalties, which "
                        "only --member-override turns on; values under 16 change nothing (default 12). The sampling "
                        "floor of donor x class groups stays 12")
    p.add_argument("--class-balance-mode", choices=["none", "balanced_softmax", "effective_number"], default=None,
                   help="override the class-balance mode of cvae_markers and cvae_boundary; default none")
    p.add_argument("--member-override", action="append", default=[], metavar="FIELD=VALUE",
                   help="typed override of a config field of the members this command fits, except cvae_hvg (former) "
                        "(repeatable), e.g. "
                        "supervised_weight=3 rare_focal_gamma=2")
    p.add_argument("--reuse-nonformer-from", type=Path,
                   help="a finished run of the same dataset and settings: copy its fits of every member except "
                        "former (cvae_hvg) instead of refitting them; each is checked against this run first")
    p.add_argument("--noise-aware-calibration", action="store_true",
                   help="estimate label noise on the calibration donors and, when it reaches the guard (5%%), "
                        "fit temperature and release thresholds noise-aware (rarebit.noise); with a model under "
                        "about 88%% accurate it releases above the 10%% target (docs/method.md)")
    p.add_argument("--fold-exclusions", type=Path,
                   help="JSON from `rarebit clean`: per outer fold, development cells excluded from fitting")
    p.add_argument("--head-lr-multiplier", type=float, default=20.0,
                   help="learning-rate multiplier for the class-density head of the CVAE members (prototypes, "
                        "scales, mixture weights, temperature); default 20; 1 = one learning rate, as before")
    p.add_argument("--semi-supervised", action="store_true",
                   help="members set to supervision_mode=partial_elbo (with --member-override) also "
                        "optimize on unlabeled cells (obs.anchor False) of their optimizer donors; with "
                        "--fold-exclusions, excluded cells are demoted to unlabeled instead of dropped")
    return p


def check_options(args):
    """Stop on option values no member fit can use, before anything is written."""
    for flag, value, least in (("--epochs", args.epochs, 1), ("--batch-size", args.batch_size, 1),
                               ("--gene-budget", args.gene_budget, 100), ("--outer-folds", args.outer_folds, 1)):
        if value is not None and value < least:
            why = " (the cvae_hvg member's gene panel needs 100 genes)" if flag == "--gene-budget" else ""
            raise InputError(f"{flag} {value}: must be at least {least}{why}")


def check_withheld_class(contract, name):
    """Stop when --withheld-class is not a class of the dataset contract, or leaves fewer than two classes or two
    parent groups to train on."""
    classes = [str(c) for c in contract["classes"]]
    if name not in classes:
        raise InputError(f"--withheld-class {name!r} is not a class of the dataset contract; its classes are "
                         f"{classes}")
    kept = [c for c in classes if c != name]
    parents = sorted({str(contract["parent_by_class"][c]) for c in kept})
    if len(kept) < 2:
        raise InputError(f"--withheld-class {name!r} leaves the class {kept}; training needs at least two")
    if len(parents) < 2:
        raise InputError(f"--withheld-class {name!r} leaves one parent group ({parents[0]!r}); the hierarchical "
                         "release needs at least two")


def run_families(args):
    """The member families the run fits, with their seeds: FAMILY_SEEDS, without restricted under
    --reduced-comparators, and SMOKE_SEED only under --smoke."""
    families = {family: list(seeds) for family, seeds in FAMILY_SEEDS.items()}
    if args.reduced_comparators:
        families.pop("restricted")
    if args.smoke:
        families = {f: [SMOKE_SEED] for f in families}
    return families


def check_member_configs(args, training_options, families):
    """Build every member's configuration as fit_members does and validate it as the member models do, so that a
    value the members cannot use stops before the run folder is written; warn when --min-group-size changes nothing."""
    for family, seeds in families.items():
        for seed in seeds:
            cfg = member_config(family, seed, args, training_options)
            if family == "encoder":
                continue  # its model validates nothing; it reads the seed, optimizer settings and patience only
            try:
                cfg.validate()
            except PureCvaeError as error:
                given = "".join(f" --member-override {item}" for item in args.member_override)
                raise InputError(f"the {family} member's configuration is not valid: {error}"
                                 + (f" (given:{given})" if given else "")) from None
    warn_min_group_size(args, member_config("raw", SMOKE_SEED, args, training_options))


def warn_min_group_size(args, cfg):
    """Warn when a min_group_size given with --min-group-size or --member-override can change nothing: no penalty
    of cfg reads it, or its group floor max(3, N // 4) is 3, as with the default 12."""
    overridden = [item for item in args.member_override if item.partition("=")[0] == "min_group_size"]
    if args.min_group_size is None and not overridden:
        return
    n = cfg.min_group_size
    given = f"--member-override {overridden[-1]}" if overridden else f"--min-group-size {n}"
    if cfg.factorization_mode not in GROUP_FACTORIZATIONS and cfg.donor_generalization not in GROUP_DONOR_PENALTIES:
        penalties = ", ".join(GROUP_DONOR_PENALTIES[:-1]) + " and " + GROUP_DONOR_PENALTIES[-1]
        reason = (f"it sets the smallest cell group of the conditional covariance penalty (factorization_mode "
                  f"{' or '.join(GROUP_FACTORIZATIONS)}) and of the {penalties} donor penalties, and the members "
                  f"use none of them (factorization_mode={cfg.factorization_mode}, donor_generalization="
                  f"{cfg.donor_generalization}; set them with --member-override)")
    elif max(3, n // 4) == 3:
        reason = f"those penalties use groups of at least max(3, {n} // 4) = 3 cells, as with the default 12"
    else:
        return
    warnings.warn(f"{given} has no effect: {reason}. The sampling floor of donor x class groups stays 12.",
                  stacklevel=2)


def main(argv=None):
    """rarebit train: parse the command line (a bad option prints the usage and exits with status 2) and train."""
    train_with(build_parser().parse_args(argv))


def train_with(args):
    """rarebit train with parsed arguments. Every check runs before the run folder is written."""
    # run_contract.json is read by other commands (library, novelty, export, vote), possibly from another
    # working directory, so the input paths it records are absolute
    for key in ("dataset_contract", "fold_exclusions"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
            if not getattr(args, key).is_file():
                raise MissingInputError(f"--{key.replace('_', '-')} {getattr(args, key)}: no such file")
    if args.reuse_nonformer_from is not None:
        args.reuse_nonformer_from = args.reuse_nonformer_from.resolve()
        if not args.reuse_nonformer_from.is_dir():
            raise MissingInputError(f"--reuse-nonformer-from {args.reuse_nonformer_from}: no such run folder")
        if args.reuse_nonformer_from == args.output_dir.resolve():
            raise InputError("--reuse-nonformer-from must name another run's folder, not --output-dir")
    check_options(args)
    # the device actually used goes into run_contract.json, so a resume cannot switch between GPU and CPU; so does
    # the CPU thread count (RAREBIT_TORCH_THREADS), which CPU results depend on
    args.device = resolve_device(args.device)
    args.torch_threads = configure_threads()
    source = source_dependency_hashes(ROOT, [Path(__file__)])
    args.code_hash = stable_hash(source)
    contract = json.loads(args.dataset_contract.read_text())
    args.source_sha256 = contract["counts_sha256"]
    # classes, parent groups and marker programs live in the contract, not in counts.h5ad: a resume must not mix
    # fits made before and after they changed
    args.contract_hash = contract_hash(contract)
    if args.withheld_class is not None:
        check_withheld_class(contract, args.withheld_class)
    if args.fold_exclusions is not None:
        # the commands that read the run later (members, novelty, library, export) check the file is still this one
        args.fold_exclusions_file_sha256 = digest(args.fold_exclusions)
    settings = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "resume"
    }
    if args.output_dir.exists() and not args.resume:
        raise RunExistsError(f"{args.output_dir} exists: pass --resume to continue that run, or choose a new "
                              "--output-dir.")
    families = run_families(args)
    check_member_configs(args, TrainingOptions.from_namespace(args), families)
    data = load_benchmark(
        args.dataset_contract,
        withheld_class=args.withheld_class,
        training_condition=args.training_condition,
    )
    data["noise_calibration"] = bool(args.noise_aware_calibration)
    roles = grouped_roles(data["donors"], outer_folds=args.outer_folds)
    if args.fold_exclusions:
        # the file must list every fold the run trains (the first one under --smoke)
        data["fold_exclude"] = load_fold_exclusions(
            args.fold_exclusions, data, roles=roles["outer_folds"],
            trained=roles["outer_folds"][:1] if args.smoke else roles["outer_folds"])
        exclusion_record = json.loads(args.fold_exclusions.read_text())
        data["fit_eligibility_policy"] = dict(
            data["fit_eligibility_policy"],
            fold_exclusions_sha256=exclusion_record.get("excluded_sha256"),
            fold_exclusions_cells={k: int(v.sum()) for k, v in data["fold_exclude"].items()},
        )
    if args.semi_supervised:
        if "supervision_mode=partial_elbo" not in args.member_override:
            raise InputError("--semi-supervised needs --member-override supervision_mode=partial_elbo.")
        if not data["unlabeled"].any() and not args.fold_exclusions:
            raise InputError("--semi-supervised needs unlabeled cells (obs.anchor False) or --fold-exclusions.")
        data["semi_supervised"] = True
        data["fit_eligibility_policy"] = dict(data["fit_eligibility_policy"], semi_supervised=True)
    check_roles(data, roles["outer_folds"][:1] if args.smoke else roles["outer_folds"],
                test_condition=args.test_condition)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previous = args.output_dir / "run_contract.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if "device" in old:
            # another name of the same device (cuda, gpu, cuda:00 for cuda:0) is the same device
            old["device"] = device_name(old["device"]) or old["device"]
        # output_dir is the folder run_contract.json was just read from, however it is named (relative or absolute)
        changed = sorted(k for k in set(old) | set(settings) if k != "output_dir" and old.get(k) != settings.get(k))
        if changed:
            raise MismatchError(f"Resume contract differs in {changed}: resume with the original settings and "
                             "dataset, or use a new --output-dir.")
    write_json(args.output_dir / "run_contract.json", settings)
    write_json(args.output_dir / "source_hashes.json", source)
    write_json(args.output_dir / "donor_roles.json", roles)
    if args.smoke:
        roles["outer_folds"] = roles["outer_folds"][:1]
    for role in roles["outer_folds"]:
        run_fold(data, args, role, families)
    count, folds = summarize(args.output_dir, list(data["registry"].classes))
    write_json(
        args.output_dir / "execution_manifest.json",
        dict(
            status="complete",
            dataset=contract["dataset"],
            protocol=settings,
            n_completed_outer_folds=folds,
            n_expected_outer_folds=len(roles["outer_folds"]),
            prediction_rows=count,
            family_seeds=families,
            engineering_smoke=args.smoke,
            all_upstream_audits_passed=True,
            scientific_promotion=False,
            canonical_labels_mutated=False,
            source_sha256=args.source_sha256,
            code_hash=args.code_hash,
        ),
    )
    log("cross_dataset_complete", dataset=contract["dataset"], folds=folds)


if __name__ == "__main__":
    from rarebit.logs import configure_logging

    configure_logging()
    main()
