"""Library ensemble: greedy selection over the members of several rarebit train runs (rarebit library).

Runs on the same dataset share donor folds; their members, each averaged over its seeds, form the library. Per outer
fold, greedy selection with replacement (Caruana et al. 2004) on the development donors' inner out-of-fold
predictions sets the member weights. The weighted blend of the final models is then calibrated and released for the
test donors by rarebit.release.release_fold. Every cell is predicted once, in the fold where its donor is held
out.

Writes library_predictions.csv.gz (every cell's call), selected_members_per_fold.csv and combined/ (the
reference run's predictions with the library's, and summary tables).
"""

from __future__ import annotations

import json
import numbers
import shutil
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from rarebit.errors import InputError, MismatchError, MissingInputError
from rarebit.logs import LOGGER
from rarebit.prepare import EXCLUDED
from rarebit.temperature import donor_class_weights, clip_normalize
from rarebit.release import CALIBRATIONS, DEFAULT_CALIBRATION, check_fold_rows, release_fold
from rarebit.novelty import COLUMNS as NOVELTY_COLUMNS, COMPONENTS, WITHIN_TYPE_COLUMNS, within_type_score
from rarebit.stacked_cvae.calibration import check_release_options
from rarebit.stacked_cvae.datasets import (check_run_contract, full_rows, load_benchmark,  # noqa: F401
                                           load_fold_exclusions, run_settings)
from rarebit.stacked_cvae.evaluation import read_predictions, read_text_columns, summarize
from rarebit.stacked_cvae.splits import role_rows

FLOOR = 1e-8
FAMILIES = ("former", "raw", "encoder")
MLP_FAMILIES = ("e7", "e8", "gate", "e8gate")
# the families rarebit train fits (harness.FAMILY_SEEDS); every seed_* folder of theirs is a seed of the member
RUN_FAMILIES = ("former", "raw", "restricted", "encoder")
DEFAULT_POOL = ("former", "raw") + MLP_FAMILIES  # the default once the MLP members exist (rarebit members)
METHOD = "rarebit_library_ensemble"


def norm(p):
    return clip_normalize(p, FLOOR)


def blend(probabilities, counts):
    """The library blend: the count-weighted mean of the selected members' probabilities, floored and renormalized.

    probabilities maps each selected member to its seed-averaged probabilities on the same rows; counts gives how
    many times each member was chosen, and the sum follows its order.
    """
    return norm(sum(probabilities[k] * c for k, c in counts.items()) / sum(counts.values()))


def seed_mean(per_seed):
    """A member's probabilities averaged over its seeds (a list in sorted seed-folder order), as the library does."""
    return np.mean([np.asarray(p, dtype=np.float64) for p in per_seed], axis=0)


def wll(p, y, w):
    return float(np.sum(w * -np.log(np.clip(p[np.arange(len(y)), y], FLOOR, 1))))


def fit_names(role):
    """The fits of one outer fold's members: its inner fits, then final."""
    return [inner["fold"] for inner in role["inner"]] + ["final"]


def member_seeds(root, role, family):
    """The seed folders of one member family in one outer fold, in the sorted order the library averages them.

    rarebit train's families (RUN_FAMILIES) use every seed_* folder. The MLP members (rarebit members) use the seeds
    their fit records list (complete/<fit>.json of each inner fit and final), so seed folders left by an earlier
    training are not averaged in. Records that list different seeds, or a listed seed without its folder, are a
    MismatchError; a missing record is a MissingInputError."""
    folder = Path(root) / role["outer"] / family
    if family in RUN_FAMILIES:
        return sorted(folder.glob("seed_*"))
    listed = {}
    for fit in fit_names(role):
        record = folder / "complete" / f"{fit}.json"
        if not record.exists():
            raise MissingInputError(f"{folder}: the {fit} fit is not finished (no complete/{fit}.json)")
        listed[fit] = sorted(int(s) for s in json.loads(record.read_text()).get("seeds") or [])
    if len({tuple(s) for s in listed.values()}) > 1:
        raise MismatchError(f"{folder}: the fit records list different seeds: {listed}")
    seeds = sorted(folder / f"seed_{s}" for s in listed["final"])
    if not seeds:
        raise MismatchError(f"{folder}: the fit records list no seeds")
    missing = [sd.name for sd in seeds if not sd.is_dir()]
    if missing:
        raise MismatchError(f"{folder}: {missing} are listed in the fit records but missing")
    return seeds


def member_oof(run, role, family, n):
    """A member's inner out-of-fold probabilities for one outer fold, averaged over seeds (member_seeds)."""
    ps = []
    for sd in member_seeds(run, role, family):
        p = None
        for inner in role["inner"]:
            z = np.load(sd / inner["fold"] / "predictions.npz")
            if p is None:
                p = np.full((n, z["probability"].shape[1]), np.nan)
            p[z["rows"]] = z["probability"]
        ps.append(p)
    return np.mean(ps, axis=0)


def member_final(run, role, family, n):
    """A member's final-model probabilities (all cells) for one outer fold, averaged over seeds (member_seeds)."""
    ps = []
    for sd in member_seeds(run, role, family):
        z = np.load(sd / "final" / "predictions.npz")
        ps.append(full_rows(z["probability"], z["rows"], n))
    return np.mean(ps, axis=0)


def greedy(L, y, d, max_steps=20):
    """Caruana ensemble selection with replacement on donor-class-weighted log loss.

    L maps each member name to its probabilities on the development cells. Returns how many times each member was
    chosen; the blend is the count-weighted mean of the chosen members.
    """
    w = donor_class_weights(y, d)
    chosen, total, best = [], None, np.inf
    for _ in range(max_steps):
        cand = [(wll(norm((L[k] if total is None else total + L[k]) / (len(chosen) + 1)), y, w), k) for k in L]
        score, k = min(cand)
        if score >= best - 1e-6:
            break
        best, chosen = score, chosen + [k]
        total = L[k].copy() if total is None else total + L[k]
    return pd.Series(chosen).value_counts().to_dict()


def run_conditions(run):
    """The (training_condition, test_condition) a run was trained with (rarebit train --training-condition /
    --test-condition), from its run_contract.json; (None, None) when absent."""
    settings = run_settings(run)
    return settings.get("training_condition"), settings.get("test_condition")


def _same_run_settings(runs, reference_run):
    """Every run must share the reference run's conditions and withheld class; return the withheld class."""
    reference = run_conditions(runs[reference_run])
    withheld = run_settings(runs[reference_run]).get("withheld_class")
    for name, run in runs.items():
        if run_conditions(run) != reference:
            raise MismatchError(f"{name}: trained with different conditions than {reference_run}")
        if run_settings(run).get("withheld_class") != withheld:
            raise MismatchError(f"{name}: trained with a different --withheld-class than {reference_run}")
    return withheld


def _run_roles(runs, reference_run):
    """The reference run's outer folds; every run must have the same donor roles."""
    roles = json.loads((runs[reference_run] / "donor_roles.json").read_text())["outer_folds"]
    for name, run in runs.items():
        if json.loads((run / "donor_roles.json").read_text())["outer_folds"] != roles:
            raise MismatchError(f"{name}: donor roles differ from {reference_run}; runs must share one dataset.")
    return roles


def complete_roles(runs, roles):
    """The folds of roles finished in every run (all of them after full runs; the first one after --smoke runs)."""
    return [r for r in roles if all((Path(run) / r["outer"] / "fold_complete.json").exists() for run in runs.values())]


def _check_runs(runs, reference_run):
    roles = complete_roles(runs, _run_roles(runs, reference_run))
    if not roles:
        raise MismatchError("No outer fold is complete in every run.")
    return roles


def _check_former_runs(former_runs, runs):
    """A name in former_runs that matches no run would silently leave every former member out of the pool."""
    unknown = [name for name in former_runs if name not in runs]
    if unknown:
        raise InputError(f"former_runs (--former-runs) {unknown} match no run; the runs are {list(runs)}")


def _check_run_folders(runs):
    """MissingInputError naming the first run that is not a rarebit train run folder (it has no donor_roles.json)."""
    for name, run in runs.items():
        if not (Path(run) / "donor_roles.json").is_file():
            why = "no donor_roles.json, so not a `rarebit train` run folder" if Path(run).is_dir() else "no such folder"
            raise MissingInputError(f"run {name} ({run}): {why}")


def _check_run_contracts(data, runs):
    """Every run must have been trained with data's dataset contract (check_run_contract)."""
    for run in runs.values():
        check_run_contract(data["contract"], run)


def check_max_steps(max_steps):
    """Refuse a max_steps that is not a whole number of at least 1: with no step, no member is selected."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, numbers.Integral) or max_steps < 1:
        raise InputError(f"max_steps (--max-steps) must be a whole number of at least 1, not {max_steps!r}")


def _family_folder(run, overlay, roles, family):
    """Where a run's family is read: its members folder (rarebit library --members) when that holds the family in any
    fold of roles, else the run itself."""
    if overlay is not None and any((Path(overlay) / role["outer"] / family).exists() for role in roles):
        return Path(overlay)
    return Path(run)


def _incomplete(folder, role, family):
    """Why folder does not hold family for one outer fold (None when it does). The family's fold folder must exist
    and, for the MLP members, hold the record of every fit (complete/<fit>.json of each inner fit and final), which
    rarebit members writes once a fit has finished."""
    path = Path(folder) / role["outer"] / family
    if not path.is_dir():
        return f"no {path}"
    if family not in RUN_FAMILIES:
        unfinished = [fit for fit in fit_names(role) if not (path / "complete" / f"{fit}.json").exists()]
        if unfinished:
            return f"{path}: fits {unfinished} not finished (no complete/<fit>.json)"
    return None


def member_folders(runs, roles, families, *, former_runs, members=None, recorded=None, log=LOGGER.info):
    """The folder each pooled member ("run:family") is read from, checked for every fold of roles.

    A run's members folder (members, from rarebit library --members) is read for each family it holds, also when the
    run holds that family (then logged); the run itself for every other family. recorded (a library's member_folders)
    gives the folders instead. A folder that lacks a fold, or one of its MLP fits, is a MissingInputError naming the
    member and fold.
    """
    members = members or {}
    folders = {}
    for rn, run in runs.items():
        for fam in families:
            if fam == "former" and rn not in former_runs:
                continue
            key = f"{rn}:{fam}"
            if recorded is not None:
                if key not in recorded:
                    raise MismatchError(f"{key}: not in the library's member_folders {sorted(recorded)}")
                folder = Path(recorded[key])
            else:
                folder = _family_folder(run, members.get(rn), roles, fam)
                if (folder.resolve() != Path(run).resolve()
                        and any((Path(run) / role["outer"] / fam).exists() for role in roles)):
                    log(f"{key}: reading {folder} (--members); the run's own {fam} members are not used")
            for role in roles:
                why = _incomplete(folder, role, fam)
                if why:
                    raise MissingInputError(f"{key} {role['outer']}: {why}")
            folders[key] = folder
    return folders


def resolve_families(runs, roles, members=None, log=LOGGER.info):
    """The default pool: DEFAULT_POOL when every run holds every MLP family (in the run or its members folder) for
    every fold, each fit finished; otherwise the runs' own FAMILIES, logging the first family and fold missing."""
    members = members or {}
    for name, run in runs.items():
        for fam in MLP_FAMILIES:
            folder = _family_folder(run, members.get(name), roles, fam)
            for role in roles:
                why = _incomplete(folder, role, fam)
                if why:
                    log(f"library pool: {name}:{fam} is not complete for {role['outer']} ({why}); pooling "
                        f"{', '.join(FAMILIES)}")
                    return FAMILIES
    return DEFAULT_POOL


def member_oofs(runs, role, *, former_runs, families, members, rows, n, folders=None):
    """Each pooled member's inner out-of-fold probabilities (seed-averaged, floored) on rows, by "run:family".

    folders (member_folders) says where each member is read; by default it is resolved for this fold."""
    if folders is None:
        folders = member_folders(runs, [role], families, former_runs=former_runs, members=members)
    out = {}
    for k, folder in folders.items():
        fam = k.split(":", 1)[1]
        out[k] = norm(member_oof(folder, role, fam, n)[rows])
        if not np.isfinite(out[k]).all():
            raise ValueError(f"{k} {role['outer']}: missing rows")
    return out


def fold_library(data, runs, role, *, former_runs, families=FAMILIES, max_steps=20, exclude=None, need=None,
                 members=None, folders=None):
    """One outer fold's greedy selection on the development donors' inner out-of-fold predictions.

    Returns the development rows, the selection counts, the members' out-of-fold probabilities on those rows and
    (when need rows are given) their final-model probabilities. members maps a run name to a
    rarebit members output folder holding extra families (e7, e8, gate, e8gate); folders (member_folders), when
    given, says where each member is read.
    """
    members = members or {}
    if folders is None:
        folders = member_folders(runs, [role], families, former_runs=former_runs, members=members)
    n = len(data["y"])
    dev = role_rows(data, role)["development"]
    if exclude is not None:
        dev = dev[~exclude[dev]]
    y, d = data["y"][dev], data["donors"][dev].astype(str)
    oof = member_oofs(runs, role, former_runs=former_runs, families=families, members=members, rows=dev, n=n,
                      folders=folders)
    fin = {}
    if need is not None:
        for k in oof:
            fam = k.split(":", 1)[1]
            f = member_final(folders[k], role, fam, n)
            if not np.isfinite(f[need]).all():
                raise ValueError(f"{k} {role['outer']}: missing rows")
            fin[k] = f
    counts = greedy(oof, y, d, max_steps=max_steps)
    return dev, counts, oof, fin


def threshold_calls(data, res):
    """The library's call (calibrated argmax, as in its frame) for each threshold cell of one fold_release result, by
    cell barcode: the reference types of the within-type novelty."""
    from rarebit.temperature import apply_temperature_scaling

    rows = res["threshold"]
    calls = apply_temperature_scaling(res["probability"][rows], res["cal"]["temperature"]).argmax(1)
    return pd.Series(calls, index=pd.Index(data["cells"][rows].astype(str)))


def fold_release(data, runs, role, *, former_runs, families, max_steps=20, exclude=None, members=None,
                 calibration=DEFAULT_CALIBRATION, test_condition=None, release_options=None, folders=None):
    """One outer fold of select_library: rows, greedy selection, blend, calibration and the framed test cells.

    The library and export commands both call this, so an exported fold is the library's own fold. Returns
    a dict with the frame (before novelty columns), the selection counts, the fitted calibration and the rows used.
    folders (member_folders) says where each member is read; by default it is resolved for this fold.
    """
    n = len(data["y"])
    classes = list(data["registry"].classes)
    if folders is None:
        folders = member_folders(runs, [role], families, former_runs=former_runs, members=members)
    rows = role_rows(data, role, test_condition=test_condition)
    temp, thr, test = rows["temperature"], rows["threshold"], rows["test"]
    need = np.concatenate([temp, thr, test])
    dev, counts, oof, fin = fold_library(data, runs, role, former_runs=former_runs, families=families,
                                         max_steps=max_steps, exclude=exclude, need=need, members=members,
                                         folders=folders)
    p = np.full((n, len(classes)), 1.0 / len(classes))
    p[need] = blend({k: fin[k][need] for k in counts}, counts)
    # the release step any classifier goes through (rarebit.release); the blend of the members' inner
    # out-of-fold predictions stands in for the development cells under the every-donor rules
    dp, calibration_dev = None, dev
    if calibration != "held_out":
        if exclude is None:
            dp = blend(oof, counts)
        else:
            # fold exclusions (rarebit clean) keep flagged cells out of training and selection only: dropping them
            # from calibration as well would remove exactly the cells the model disagrees with
            calibration_dev = rows["development"]
            dp = blend(member_oofs(runs, role, former_runs=former_runs, families=families, members=members or {},
                                   rows=calibration_dev, n=n, folders=folders), counts)
    frame, cal, cal_temp, cal_thr = release_fold(
        data, dict(temperature=temp, threshold=thr, test=test, development=calibration_dev), p, dp, classes,
        calibration=calibration, method=METHOD, release_options=release_options)
    return dict(frame=frame, cal=cal, cal_temp=cal_temp, cal_thr=cal_thr, counts=counts, development=dev,
                calibration_development=calibration_dev, temperature=temp, threshold=thr, test=test, need=need,
                probability=p, final=fin, oof=oof)


def clean_folds(contract, runs: Mapping[str, Path], *, former_runs=None, families: Sequence[str] = FAMILIES,
                max_steps: int = 20, guard: float | None = None):
    """Per-fold label flags for rarebit train --fold-exclusions (rarebit clean).

    In each outer fold, confident learning runs on the library blend of the development donors' inner out-of-fold
    predictions; when the estimated noise rate reaches the guard, the flagged cells are listed for exclusion. Test,
    temperature and threshold donors are never used. The runs must be rarebit train runs of this dataset contract.
    """
    from rarebit.noise import GUARD, noise_model, stable_digest

    guard = GUARD if guard is None else guard
    check_max_steps(max_steps)
    runs = {k: Path(v) for k, v in runs.items()}
    _check_run_folders(runs)
    former_runs = list(runs) if former_runs is None else list(former_runs)
    _check_former_runs(former_runs, runs)
    reference = next(iter(runs))
    withheld = _same_run_settings(runs, reference)
    data = load_benchmark(contract, withheld_class=withheld, training_condition=run_conditions(runs[reference])[0])
    _check_run_contracts(data, runs)
    k = len(data["registry"].classes)
    folds = {}
    for role in _check_runs(runs, next(iter(runs))):
        dev, counts, oof, _ = fold_library(data, runs, role, former_runs=former_runs, families=families,
                                           max_steps=max_steps)
        blend = norm(sum(oof[m] * c for m, c in counts.items()) / sum(counts.values()))
        model = noise_model(blend, data["y"][dev], k)
        active = model["rate"] >= guard
        excluded = data["cells"][dev[model["flags"]]].tolist() if active else []
        rec = dict(test=role["test"], development_cells=int(len(dev)), estimated_noise_rate=round(model["rate"], 5),
                   flagged=int(model["flags"].sum()), guard=guard, cleaning_applied=bool(active),
                   selected=counts, excluded=excluded)
        if "truth" in data and (data["truth"][dev] != np.asarray(data["registry"].classes)[data["y"][dev]]).any():
            wrong = data["truth"][dev] != np.asarray(data["registry"].classes)[data["y"][dev]]
            rec["true_noise_rate"] = round(float(wrong.mean()), 5)
            rec["flag_precision"] = round(float(wrong[model["flags"]].mean()), 5) if model["flags"].any() else None
            rec["flag_recall"] = round(float(model["flags"][wrong].mean()), 5)
        folds[role["outer"]] = rec
        LOGGER.info(f"{role['outer']} test={role['test']} noise={model['rate']:.3f} flagged={rec['flagged']} "
                    f"cleaning={'on' if active else 'off (guard)'}")
    payload = dict(schema="rarebit.fold_exclusions.v1", contract=str(contract),
                   runs={k: str(v) for k, v in runs.items()}, guard=guard,
                   method="confident_learning_on_inner_oof_library_blend", folds=folds)
    payload["excluded_sha256"] = stable_digest(f"{o}:{c}" for o, r in folds.items() for c in r["excluded"])
    return payload


SETTINGS = "library_settings.json"


def write_settings(out, contract, runs, *, reference_run, former_runs, families, members, max_steps, calibration,
                   noise_aware_calibration, fold_exclusions, training_condition, test_condition, withheld_class=None,
                   release_options=None, member_folders=None):
    """library_settings.json: everything rarebit export needs to recompute this library's folds.

    Paths are stored absolute, so export works from any working directory. member_folders records the folder each
    pooled member ("run:family") was read from, which export reads again."""
    from rarebit.provenance import provenance, sha256

    contract = Path(contract).resolve()
    settings = dict(
        schema="rarebit.library_settings.v1",
        contract=str(contract), counts_sha256=json.loads(contract.read_text()).get("counts_sha256"),
        runs={k: str(Path(v).resolve()) for k, v in runs.items()}, reference_run=reference_run,
        former_runs=list(former_runs), families=list(families),
        members={k: str(Path(v).resolve()) for k, v in (members or {}).items()},
        member_folders={k: str(Path(v).resolve()) for k, v in (member_folders or {}).items()}, max_steps=int(max_steps),
        calibration=calibration, noise_aware_calibration=bool(noise_aware_calibration),
        fold_exclusions=None if fold_exclusions is None else str(Path(fold_exclusions).resolve()),
        fold_exclusions_sha256=None if fold_exclusions is None else sha256(fold_exclusions),
        training_condition=training_condition, test_condition=test_condition, withheld_class=withheld_class,
        release_options=release_options or None, provenance=provenance())
    (Path(out) / SETTINGS).write_text(json.dumps(settings, indent=1) + "\n")
    return settings


def select_library(
    contract,
    runs: Mapping[str, Path],
    output_dir,
    *,
    former_runs: Sequence[str] | None = None,
    families: Sequence[str] | str = "auto",
    max_steps: int = 20,
    reference_run: str | None = None,
    noise_aware_calibration: bool = False,
    fold_exclusions=None,
    members: Mapping[str, Path] | None = None,
    training_condition: str | None = None,
    test_condition: str | None = None,
    calibration: str | None = None,
    release_options: Mapping | None = None,
):
    """Select and release the library; return the per-cell library predictions as a DataFrame.

    calibration picks the cells behind the temperature and release thresholds. every_donor_bound (default) and
    every_donor_floor add every development donor, through its inner out-of-fold blend, to the temperature and
    threshold donors. held_out (required with noise_aware_calibration) uses the temperature
    and threshold donors only. Calls do not change, only temperature and release.

    families: the member families taken from every run (former only from former_runs); "auto" pools
    DEFAULT_POOL when the MLP members exist, else FAMILIES. members maps run names to rarebit members
    folders; a family such a folder holds is read from it, also when the run holds it too. training_condition and
    test_condition default to the reference run's own. release_options (None changes nothing) holds opt-in settings
    of the every-donor release rules (rarebit.stacked_cvae.calibration.RELEASE_OPTIONS); a "support" list receives
    one support table per fold.

    Settings, runs (rarebit train runs of this dataset contract), members and folds are checked before anything is
    written. A folder that holds an earlier library is overwritten: its combined/fold_* folders of folds this library
    does not have are removed.
    """
    if calibration is None:
        calibration = "held_out" if noise_aware_calibration else DEFAULT_CALIBRATION
    if calibration not in CALIBRATIONS:
        raise InputError(f"calibration must be one of {sorted(CALIBRATIONS)}")
    if calibration != "held_out" and noise_aware_calibration:
        raise InputError("every-donor calibration does not combine with noise-aware calibration")
    check_release_options(release_options, CALIBRATIONS[calibration])
    check_max_steps(max_steps)
    runs = {k: Path(v) for k, v in runs.items()}
    _check_run_folders(runs)
    former_runs = list(runs) if former_runs is None else list(former_runs)
    _check_former_runs(former_runs, runs)
    reference_run = reference_run or next(iter(runs))
    run_training, run_test = run_conditions(runs[reference_run])
    training_condition = run_training if training_condition is None else training_condition
    test_condition = run_test if test_condition is None else test_condition
    # the class a run left out (rarebit train --withheld-class) is not one of its classes here either
    withheld = _same_run_settings(runs, reference_run)
    data = load_benchmark(contract, withheld_class=withheld, training_condition=training_condition)
    _check_run_contracts(data, runs)
    data["noise_calibration"] = bool(noise_aware_calibration)
    exclusions = load_fold_exclusions(fold_exclusions, data)
    classes = list(data["registry"].classes)
    n = len(data["y"])
    roles = _check_runs(runs, reference_run)
    if isinstance(families, str):
        if families != "auto":
            raise InputError("families must be a list of family names or 'auto'")
        families = resolve_families(runs, roles, members)
    families = list(families)
    folders = member_folders(runs, roles, families, former_runs=former_runs, members=members)
    check_fold_rows(data, roles, calibration=calibration, test_condition=test_condition,
                    training_condition=training_condition)
    out = Path(output_dir)
    comb = out / "combined"
    comb.mkdir(parents=True, exist_ok=True)
    (out / "library_pool.json").write_text(json.dumps(dict(families=families), indent=1) + "\n")
    write_settings(out, contract, runs, reference_run=reference_run, former_runs=former_runs, families=families,
                   members=members, max_steps=max_steps, calibration=calibration,
                   noise_aware_calibration=noise_aware_calibration, fold_exclusions=fold_exclusions,
                   training_condition=training_condition, test_condition=test_condition, withheld_class=withheld,
                   release_options={k: v for k, v in (release_options or {}).items() if k != "support"},
                   member_folders=folders)
    LOGGER.info(f"library pool: {', '.join(families)}")
    selections, lib_frames = [], []
    for role in roles:
        res = fold_release(data, runs, role, former_runs=former_runs, families=families, max_steps=max_steps,
                           exclude=exclusions.get(role["outer"]), members=members, calibration=calibration,
                           test_condition=test_condition, release_options=release_options, folders=folders)
        frame, cal, cal_temp, cal_thr = res["frame"], res["cal"], res["cal_temp"], res["cal_thr"]
        counts, dev = res["counts"], res["development"]
        noise = cal.get("noise", {})
        selections.append({"outer": role["outer"], "test": "|".join(role["test"]), "members": json.dumps(counts),
                           "development_cells": int(len(dev)), "calibration": calibration,
                           "temperature_cells": int(len(cal_temp)), "threshold_cells": int(len(cal_thr)),
                           "threshold_donors": int(len(set(data["donors"][cal_thr]))),
                           "calibration_noise_rate": noise.get("estimated_noise_rate"),
                           "noise_aware_calibration": noise.get("noise_aware"),
                           "temperature": cal["temperature"]["temperature"]})
        novelty = runs[reference_run] / role["outer"] / "novelty.csv.gz"
        if novelty.exists():  # rarebit.novelty: written by `rarebit train` (1.1+) or `rarebit novelty`
            nf = read_text_columns(novelty, {"cell_barcode"})
            tf = nf[nf.role == "test"].set_index("cell_barcode").reindex(frame.cell_barcode.astype(str))
            for col in NOVELTY_COLUMNS:  # copied from the reference run's novelty.csv.gz
                frame[col] = tf[col].to_numpy()
            # the same three parts among the threshold cells the library calls the same type as each test cell
            reference = nf[nf.role == "threshold"]
            calls = threshold_calls(data, res)
            frame["novelty_within_type"], frame["novelty_within_type_cells"] = within_type_score(
                {k: reference[k].to_numpy(float) for k in COMPONENTS},
                calls.reindex(reference.cell_barcode.astype(str)).fillna(-1).astype(int).to_numpy(),
                {k: tf[k].to_numpy(float) for k in COMPONENTS},
                pd.Index(classes).get_indexer(frame.prediction.astype(str)))
        lib_frames.append(frame)
        # names as written (a cell "0001" is not a number, a class "NA" not a missing value)
        own = read_predictions(runs[reference_run] / role["outer"] / "predictions.csv.gz")
        (comb / role["outer"]).mkdir(exist_ok=True)
        # reindex: the run's own table can have columns the library frame lacks (mixture_source_* of the doublet
        # stress scenario); they stay empty for the library's rows
        pd.concat([own, frame.reindex(columns=own.columns)], ignore_index=True).to_csv(
            comb / role["outer"] / "predictions.csv.gz", index=False)
        LOGGER.info(f"{role['outer']} test={role['test']} selected={counts}")

    pd.DataFrame(selections).to_csv(out / "selected_members_per_fold.csv", index=False)
    # combined/fold_* of other folds belong to an earlier library written into this folder
    folds = [role["outer"] for role in roles]
    for stale in sorted(comb.glob("fold_*")):
        if stale.is_dir() and stale.name not in folds:
            shutil.rmtree(stale)
            LOGGER.info(f"removed {stale}: a fold of an earlier library in {out}")
    summarize(comb, classes, folds=folds)
    allp = read_predictions(comb / "predictions.csv.gz", usecols=["cell_barcode", "reference_label", "method",
                                                                  "scenario", "prediction", "resolution"])
    allp = allp[(allp.scenario == "clean") & (allp.reference_label != EXCLUDED)]
    rows, pcs = [], []
    for m, g in allp.groupby("method"):
        yv, yh = g.reference_label.astype(str), g.prediction.astype(str)
        labs = [c for c in classes if (yv == c).any()]
        rel = g.resolution.eq("broad_identity")
        rows.append({"method": m, "cells": len(g), "accuracy": (yv == yh).mean(),
                     "macro_f1": f1_score(yv, yh, labels=labs, average="macro"),
                     "released_pct": 100 * rel.mean(), "accuracy_of_released": (yv[rel] == yh[rel]).mean()})
        _, _, f, _ = precision_recall_fscore_support(yv, yh, labels=labs, average=None, zero_division=0)
        pcs.append(pd.Series(f, index=labs, name=m))
    pd.DataFrame(rows).round(4).to_csv(out / "pooled_metrics.csv", index=False)
    pd.concat(pcs, axis=1).round(3).to_csv(out / "per_class_f1.csv")
    lib = pd.concat(lib_frames, ignore_index=True)
    keep = ["cell_barcode", "donor_id", "reference_label", "prediction", "core", "strict_core", "review", "resolution",
            "released_label", "parent_candidate"] + [c for c in lib.columns if c.startswith("p_")]
    keep += [c for c in NOVELTY_COLUMNS + WITHIN_TYPE_COLUMNS if c in lib.columns]
    lib = lib[keep]
    lib.to_csv(out / "library_predictions.csv.gz", index=False)
    if not lib["cell_barcode"].is_unique:
        raise AssertionError("every cell must be predicted exactly once")
    return lib
