"""Saved models: rarebit export writes one folder per outer fold, rarebit predict types new cells with them.

Export recomputes each fold's library step from the run's stored member predictions (library.fold_release) and
refuses a fold that does not reproduce the stored library. It copies only the selected members' files, plus the CVAE
checkpoints the novelty score needs, saves the calibration as exact JSON, and lists every file with its SHA-256 in
MANIFEST.sha256.

Predict checks every file against the manifest, matches genes by name (a missing panel gene is an error), runs the
members, blends them with the stored selection and applies the fold's stored calibration. New cells have no labels,
so the label-based columns are dropped.

Each fold's model was trained without that fold's test, temperature, threshold and checkpoint donors. With --fold
all, predict types every cell with every fold and adds a descriptive summary (no rule for combining folds has been
tested). CVAE and encoder checkpoints are pickled Python objects: load bundles only from a trusted source.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from rarebit.devices import AUTO, resolve_device
from rarebit.errors import InputError, MismatchError, MissingInputError
from rarebit.logs import LOGGER
from rarebit.prepare import EXCLUDED as PLACEHOLDER  # the reference label of cells without one
from rarebit.provenance import dumps, loads, provenance, same, sha256

SCHEMA = "rarebit.bundle.v1"
MANIFEST = "MANIFEST.sha256"
LIBRARY_COLUMNS = ["cell_barcode", "donor_id", "reference_label", "prediction", "core", "strict_core", "review",
                   "resolution", "released_label", "parent_candidate"]
CHECK_COLUMNS = ["prediction", "core", "strict_core", "review", "resolution", "released_label", "parent_candidate"]
OUTPUT_COLUMNS = ["cell_barcode", "donor_id"] + CHECK_COLUMNS
NOVELTY_FILE, REFERENCE_FILE, CALIBRATION_FILE, FOLD_FILE = "novelty.json", "novelty_reference.npz", \
    "calibration.json", "fold.json"
RELEASED = "broad_identity"


# ----------------------------------------------------------------------------------------------------- helpers
def as_written(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as rarebit library writes it to CSV and as it reads back: every column as text, no NA parsing."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype=str, keep_default_na=False)


def compare_frames(new: pd.DataFrame, stored: pd.DataFrame, classes, *, columns=CHECK_COLUMNS) -> dict:
    """Cell-by-cell comparison of two written frames (as_written text) on columns and the p_* columns."""
    new = new.set_index("cell_barcode")
    stored = stored.set_index("cell_barcode")
    missing = sorted(set(new.index) - set(stored.index))
    if missing:
        raise MismatchError(f"{len(missing)} cells are not in the stored frame, e.g. {missing[:3]}")
    stored = stored.loc[new.index]
    pcols = [f"p_{c}" for c in classes]
    out = dict(cells=int(len(new)))
    differ = np.zeros(len(new), bool)
    for c in columns:
        d = new[c].to_numpy() != stored[c].to_numpy()
        out[f"differ_{c}"] = int(d.sum())
        differ |= d
    a = new[pcols].to_numpy(dtype=float)
    b = stored[pcols].to_numpy(dtype=float)
    out["max_abs_probability_difference"] = float(np.abs(a - b).max()) if len(a) else 0.0
    out["cells_differing"] = int(differ.sum())
    out["differing_cells"] = new.index[differ].tolist()
    return out


def write_manifest(folder: Path, files: Sequence[Path]):
    lines = [f"{sha256(folder / f)}  {Path(f).as_posix()}" for f in sorted(map(str, files))]
    (folder / MANIFEST).write_text("\n".join(lines) + "\n")


def check_manifest(folder: Path):
    """Every file the manifest lists must exist and match its SHA-256; files not listed are not loaded."""
    folder = Path(folder)
    if not (folder / MANIFEST).exists():
        raise MissingInputError(f"{folder}: no {MANIFEST}")
    bad = []
    for line in (folder / MANIFEST).read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = folder / name
        if not path.exists() or sha256(path) != digest:
            bad.append(name)
    if bad:
        raise MismatchError(f"{folder}: files missing or changed since export: {bad[:10]}")


COUNT_CHUNK = 1 << 24  # stored values checked at a time


def check_counts(counts):
    """Refuse values that are not raw counts (InputError): every stored value of the sparse matrix must be a finite,
    non-negative whole number (within 1e-5, as rarebit prepare and read_input accept). Only the stored values are
    read, a block at a time."""
    data = np.asarray(counts.data)
    bad, examples = 0, []
    for s in range(0, len(data), COUNT_CHUNK):
        block = data[s:s + COUNT_CHUNK]
        if block.dtype.kind in "biu":  # whole numbers already
            wrong = block < 0
        else:
            wrong = ~np.isfinite(block) | (block < 0) | ~np.isclose(block, np.rint(block), rtol=0, atol=1e-5)
        if wrong.any():
            bad += int(wrong.sum())
            examples += block[wrong][:5 - len(examples)].tolist()
    if bad:
        raise InputError(f"counts must be raw counts (finite, non-negative whole numbers), not normalized or log "
                         f"values: {bad} values are not, e.g. {examples}")


def gene_positions(genes: pd.Index, wanted: Sequence[str], what: str) -> np.ndarray:
    """Positions of wanted genes (by name) in the input; a missing gene is an error naming it."""
    where = pd.Index(genes).get_indexer(list(wanted))
    if (where < 0).any():
        missing = [g for g, w in zip(wanted, where) if w < 0]
        raise InputError(f"{what}: {len(missing)} panel genes are not in the input, e.g. {missing[:20]}")
    return where


def _copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


# ------------------------------------------------------------------------------------------------------ export
def _paths_resolved(key, value):
    """A setting with its paths made absolute, so the same folder given two ways compares equal."""
    if value is None:
        return None
    if key == "members":
        return {k: str(Path(v).resolve()) for k, v in value.items()}
    if key == "fold_exclusions":
        return str(Path(value).resolve())
    return value


def resolve_settings(library_dir, runs, *, members=None, families=None, former_runs=None, reference_run=None,
                     max_steps=None, calibration=None, training_condition=None, test_condition=None,
                     fold_exclusions=None, contract=None):
    """The library's settings: its library_settings.json when present (arguments must agree with it), else the
    arguments, cross-checked against library_pool.json and the calibration column of
    selected_members_per_fold.csv."""
    from rarebit.library import SETTINGS, run_conditions
    from rarebit.release import DEFAULT_CALIBRATION

    library_dir = Path(library_dir)
    runs = {k: str(Path(v)) for k, v in runs.items()}
    given = dict(members={k: str(Path(v)) for k, v in (members or {}).items()} or None, families=families,
                 former_runs=former_runs, reference_run=reference_run, max_steps=max_steps, calibration=calibration,
                 training_condition=training_condition, test_condition=test_condition,
                 fold_exclusions=None if fold_exclusions is None else str(fold_exclusions))
    path = library_dir / SETTINGS
    if path.exists():
        s = json.loads(path.read_text())
        # the folders and files export reads, recorded as absolute paths: they are gone once moved
        recorded = [*s["runs"].values(), *(s.get("members") or {}).values(), *(s.get("member_folders") or {}).values()]
        recorded += [s["fold_exclusions"]] if s.get("fold_exclusions") else []
        gone = [p for p in recorded if not Path(p).exists()]
        if gone:
            raise MissingInputError(f"{gone[0]}, recorded in {path}, does not exist: if the runs, library or dataset "
                                    "were moved, run `rarebit library` again from the new location")
        if {k: str(Path(v).resolve()) for k, v in s["runs"].items()} != {k: str(Path(v).resolve())
                                                                           for k, v in runs.items()}:
            raise MismatchError(f"--run {runs} differs from the library's runs {s['runs']}")
        for k, v in given.items():
            if v is not None and _paths_resolved(k, v) != _paths_resolved(k, s[k]):
                raise MismatchError(f"{k}={v!r} differs from the library's {s[k]!r} ({path})")
        if contract is not None and s.get("counts_sha256") is not None:
            have = json.loads(Path(contract).read_text()).get("counts_sha256")
            if have != s["counts_sha256"]:
                raise MismatchError("the contract's counts differ from the ones the library used")
        return s
    s = dict(runs=runs, members=given["members"] or {}, former_runs=former_runs or list(runs),
             reference_run=reference_run or next(iter(runs)), max_steps=20 if max_steps is None else int(max_steps),
             calibration=calibration or DEFAULT_CALIBRATION, noise_aware_calibration=False,
             fold_exclusions=given["fold_exclusions"])
    run_training, run_test = run_conditions(Path(runs[s["reference_run"]]))
    s["training_condition"] = run_training if training_condition is None else training_condition
    s["test_condition"] = run_test if test_condition is None else test_condition
    pool = json.loads((library_dir / "library_pool.json").read_text())["families"]
    if families is not None and list(families) != pool:
        raise MismatchError(f"--families {families} differs from the library's pool {pool}")
    s["families"] = pool
    recorded = set(pd.read_csv(library_dir / "selected_members_per_fold.csv")["calibration"].astype(str))
    if recorded != {s["calibration"]}:
        raise MismatchError(f"calibration {s['calibration']!r} differs from the library's {sorted(recorded)}")
    return s


# files of a training run's folder or a library's, which an export would overwrite or mix with its own
RUN_OR_LIBRARY_FILES = ("donor_roles.json", "run_contract.json", "library_settings.json", "library_pool.json")


def check_output(output, folders):
    """InputError when the export folder output is one of folders (the runs, members folders and library given) or
    holds a training run or a library (one of RUN_OR_LIBRARY_FILES)."""
    output = Path(output)
    if output.resolve() in {Path(f).resolve() for f in folders}:
        raise InputError(f"output {output} is one of the runs, members folders or the library given; export into a "
                         "folder of its own")
    held = [name for name in RUN_OR_LIBRARY_FILES if (output / name).exists()]
    if held:
        raise InputError(f"output {output} holds a training run or a library ({held[0]}); export into a folder of "
                         "its own")


def export_folds(runs, reference_run, library_folds, folds=None):
    """The roles of the folds to export: the library's folds (library_folds, in its order), or those of them named in
    folds. A named fold that is not in the library is an InputError; a fold to export that is not complete in every
    run now is a MissingInputError."""
    from rarebit.library import _run_roles, complete_roles

    roles = _run_roles(runs, reference_run)
    by_name = {r["outer"]: r for r in roles}
    if folds is not None:
        unknown = [f for f in folds if f not in library_folds]
        if unknown:
            raise InputError(f"folds {unknown} are not folds of the library (its folds: {library_folds})")
    wanted = [o for o in library_folds if folds is None or o in set(folds)]
    complete = {r["outer"] for r in complete_roles(runs, [by_name[o] for o in wanted if o in by_name])}
    missing = [o for o in wanted if o not in complete]
    if missing:
        raise MissingInputError(f"folds {missing} of the library are not complete in every run")
    return [by_name[o] for o in wanted]


def export_bundle(contract, runs: Mapping[str, Path], library_dir, output, *, members=None, folds=None,
                  families=None, former_runs=None, reference_run=None, max_steps=None, calibration=None,
                  training_condition=None, test_condition=None, fold_exclusions=None, novelty=True, log=LOGGER.info):
    """Write output/<outer>/ for every fold of the library (or of folds) that reproduces it; return the export report.

    Members are read from the folders the library recorded (member_folders of its library_settings.json). When output
    already holds an export of the same library, its bundle.json keeps the earlier exported folds whose folders
    exist, so folds can be exported in several calls. An output that is or holds a run or a library is refused
    (check_output)."""
    from rarebit.library import METHOD, fold_release, load_fold_exclusions, member_folders, member_seeds, \
        threshold_calls
    from rarebit.mlp_members import MLP_FAMILIES, WEIGHTS, WEIGHTS_META, has_weights
    from rarebit.release import CALIBRATIONS
    from rarebit.stacked_cvae.calibration import calibrated_prediction_frame, check_release_options
    from rarebit.stacked_cvae.datasets import load_benchmark, load_run_data, run_settings

    library_dir, output = Path(library_dir), Path(output)
    check_output(output, [*runs.values(), *(members or {}).values(), library_dir])
    s = resolve_settings(library_dir, runs, members=members, families=families, former_runs=former_runs,
                         reference_run=reference_run, max_steps=max_steps, calibration=calibration,
                         training_condition=training_condition, test_condition=test_condition,
                         fold_exclusions=fold_exclusions, contract=contract)
    if s["calibration"] not in CALIBRATIONS:
        raise InputError(f"calibration must be one of {sorted(CALIBRATIONS)}, got {s['calibration']!r}")
    check_release_options(s.get("release_options"), CALIBRATIONS[s["calibration"]])
    runs = {k: Path(v) for k, v in s["runs"].items()}
    member_dirs = {k: Path(v) for k, v in (s["members"] or {}).items()}
    # the class the runs left out (rarebit train --withheld-class); libraries written before 1.2 do not record it
    withheld = s["withheld_class"] if "withheld_class" in s else run_settings(runs[s["reference_run"]]).get(
        "withheld_class")
    stored = pd.read_csv(library_dir / "library_predictions.csv.gz", dtype=str, keep_default_na=False)
    selected = pd.read_csv(library_dir / "selected_members_per_fold.csv", float_precision="round_trip",
                           dtype={"outer": str}).set_index("outer")
    library_folds = list(selected.index)
    roles = export_folds(runs, s["reference_run"], library_folds, folds)
    # the folders the library read each member from (libraries written before member_folders: resolved again)
    member_roots = member_folders(runs, roles, s["families"], former_runs=s["former_runs"], members=member_dirs,
                                  recorded=s.get("member_folders") or None, log=log)
    # every seed of the library's selected MLP members needs its weights: checked before anything is written
    lacking = []
    for role in roles:
        for key in json.loads(selected.loc[role["outer"], "members"]):
            fam = key.split(":", 1)[1]
            if fam in MLP_FAMILIES and key in member_roots:
                lacking += [f"{key} {role['outer']} {sd.name}" for sd in member_seeds(member_roots[key], role, fam)
                            if not has_weights(sd / "final")]
    if lacking:
        raise MissingInputError(f"{len(lacking)} selected MLP member fits have no weights, e.g. {lacking[:5]}; add "
                                "them with rarebit members --recover-weights")
    data = load_benchmark(contract, withheld_class=withheld, training_condition=s["training_condition"])
    data["noise_calibration"] = bool(s["noise_aware_calibration"])
    exclusions = load_fold_exclusions(s["fold_exclusions"], data)
    classes = list(data["registry"].classes)
    parent_by_class = data["contract"]["parent_by_class"]
    ref_run = runs[s["reference_run"]]
    nov_data = load_run_data(contract, ref_run) if novelty else None  # the data as the reference run saw it
    output.mkdir(parents=True, exist_ok=True)
    report = dict(schema="rarebit.export_report.v1", library=str(library_dir), settings=s, folds={},
                  provenance=provenance())
    written = []
    for role in roles:
        outer = role["outer"]
        res = fold_release(data, runs, role, former_runs=s["former_runs"], families=s["families"],
                           max_steps=s["max_steps"], exclude=exclusions.get(outer), members=member_dirs,
                           calibration=s["calibration"], test_condition=s["test_condition"],
                           release_options=s.get("release_options"), folders=member_roots)
        counts, cal, frame = res["counts"], res["cal"], res["frame"]
        rec = dict(test=role["test"], selection=[[k, int(c)] for k, c in counts.items()])
        stored_counts = json.loads(selected.loc[outer, "members"])
        rec["same_selection"] = counts == stored_counts and list(counts) == list(stored_counts)
        rec["temperature"] = float(cal["temperature"]["temperature"])
        rec["temperature_difference"] = abs(rec["temperature"] - float(selected.loc[outer, "temperature"]))
        new = as_written(frame[[c for c in LIBRARY_COLUMNS if c in frame] +
                               [c for c in frame.columns if c.startswith("p_")]])
        rec["library"] = compare_frames(new, stored, classes)
        # the calibration as it will be read back from the bundle
        cal_text = dumps(cal)
        back = loads(cal_text)
        rec["calibration_round_trip_exact"] = same(cal, back)
        again = calibrated_prediction_frame(data, res["test"], METHOD, "clean", res["probability"][res["test"]],
                                            back, classes)
        rec["bundle_frame_equal"] = bool(as_written(again).equals(as_written(frame)))
        lib = rec["library"]
        ok = (rec["same_selection"] and rec["temperature_difference"] <= 1e-12 and lib["cells_differing"] == 0
              and lib["max_abs_probability_difference"] <= 1e-12 and rec["calibration_round_trip_exact"]
              and rec["bundle_frame_equal"])
        rec["reproduces_library"] = bool(ok)
        report["folds"][outer] = rec
        log(json.dumps({"outer": outer, **{k: v for k, v in rec.items() if k != "library"},
                        "library": {k: v for k, v in lib.items() if k != "differing_cells"}}))
        if not ok:
            continue
        fold_dir = output / outer
        files, member_records = [], []
        for key, c in counts.items():
            rn, fam = key.split(":", 1)
            seeds = member_seeds(member_roots[key], role, fam)  # the seeds the library averaged
            m = dict(key=key, run=rn, family=fam, count=int(c), seeds=[sd.name for sd in seeds],
                     kind="mlp" if fam in MLP_FAMILIES else "checkpoint")
            if m["kind"] == "checkpoint":
                m["batch_size"] = int(json.loads((runs[rn] / "run_contract.json").read_text())["batch_size"])
            for sd in seeds:
                rel = Path("members") / rn / fam / sd.name
                if m["kind"] == "mlp":
                    meta = json.loads((sd / "final" / WEIGHTS_META).read_text())
                    if meta["weights_sha256"] != sha256(sd / "final" / WEIGHTS):
                        raise MismatchError(f"{sd}: weights.pt does not match weights.json")
                    if meta["predictions_sha256"] != sha256(sd / "final" / "predictions.npz"):
                        raise MismatchError(f"{sd}: the weights belong to other predictions than the library read")
                    if meta["classes"] != classes:
                        raise MismatchError(f"{sd}: class order differs")
                    for name in (WEIGHTS, WEIGHTS_META):
                        _copy(sd / "final" / name, fold_dir / rel / name)
                        files.append(rel / name)
                else:
                    _copy_checkpoint(sd / "final", fold_dir / rel, classes)
                    files.append(rel / "checkpoint.pt")
            member_records.append(m)
        files = list(dict.fromkeys(files))
        (fold_dir / CALIBRATION_FILE).write_text(cal_text + "\n")
        files.append(Path(CALIBRATION_FILE))
        nov = None
        if novelty and (ref_run / outer / "novelty.csv.gz").exists():
            nov, more = _export_novelty(nov_data, ref_run, role, fold_dir, s["reference_run"], classes,
                                        threshold_calls(data, res))
            files += [f for f in more if f not in files]
        fold = dict(schema=SCHEMA, outer=outer, roles=role, selection=rec["selection"], members=member_records,
                    calibration=CALIBRATION_FILE, calibration_rule=s["calibration"], novelty=nov,
                    checks={k: v for k, v in rec.items() if k != "library"}, provenance=report["provenance"])
        (fold_dir / FOLD_FILE).write_text(json.dumps(fold, indent=1) + "\n")
        files.append(Path(FOLD_FILE))
        write_manifest(fold_dir, files)
        written.append(outer)
    counts_sha256 = json.loads(Path(contract).read_text()).get("counts_sha256")
    # folds exported into output earlier from the same library stay listed (not those this call recomputed)
    earlier = _earlier_folds(output, s, classes, counts_sha256, done=[r["outer"] for r in roles], log=log)
    listed = [o for o in library_folds if o in written or o in earlier]
    test_donors = {o: report["folds"][o]["test"] if o in written else earlier[o] for o in listed}
    index = dict(schema=SCHEMA, method=METHOD, classes=classes, parent_by_class=parent_by_class, folds=listed,
                 test_donors=test_donors, settings=s, counts_sha256=counts_sha256, provenance=report["provenance"])
    (output / "bundle.json").write_text(json.dumps(index, indent=1) + "\n")
    (output / "genes.txt").write_text("\n".join(map(str, data["genes"])) + "\n")
    write_manifest(output, [Path("bundle.json"), Path("genes.txt")])
    report["exported"] = written
    report["refused"] = [o for o, r in report["folds"].items() if not r["reproduces_library"]]
    (output / "export_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _earlier_folds(output, settings, classes, counts_sha256, *, done, log=LOGGER.info):
    """{fold: test donors} of the folds an earlier export of the same library (same settings, classes and counts)
    listed in output/bundle.json whose folders still hold their fold.json, leaving out done (the folds this export
    recomputed)."""
    path = Path(output) / "bundle.json"
    if not path.exists():
        return {}
    try:
        old = json.loads(path.read_text())
    except ValueError:
        old = {}
    if not (old.get("schema") == SCHEMA and old.get("settings") == json.loads(json.dumps(settings))
            and old.get("classes") == list(classes) and old.get("counts_sha256") == counts_sha256):
        if old.get("folds"):
            log(f"{path} lists folds {old['folds']} of another library or other settings; they are no longer listed")
        return {}
    test_donors = old.get("test_donors") or {}
    return {o: test_donors.get(o) for o in old.get("folds", [])
            if o not in done and (Path(output) / o / FOLD_FILE).exists()}


def _copy_checkpoint(final_dir: Path, dst: Path, classes) -> bool:
    receipt = json.loads((final_dir / "complete.json").read_text())
    if receipt["checkpoint_sha256"] != sha256(final_dir / "checkpoint.pt"):
        raise MismatchError(f"{final_dir}: checkpoint.pt does not match its complete.json")
    payload = torch.load(final_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    if list(payload["registry"]["classes"]) != list(classes):
        raise MismatchError(f"{final_dir}: class order differs")
    # copy unless the same checkpoint is already there (a member selected and used by the novelty score, or an
    # earlier export of this library into the same folder); a different file is replaced
    target = dst / "checkpoint.pt"
    if not target.exists() or sha256(target) != receipt["checkpoint_sha256"]:
        _copy(final_dir / "checkpoint.pt", target)
    return True


def _export_novelty(data, run, role, fold_dir, run_name, classes, calls):
    """What fold_novelty uses, for new cells: checkpoints, stack, typicality fit and threshold-donor reference."""
    from rarebit.novelty import FLAG_QUANTILE, _family_final
    from rarebit.diagnostics import latent_typicality_fit
    from rarebit.stacked_cvae.datasets import fold_fit_eligible
    from rarebit.stacked_cvae.splits import role_rows

    outer = role["outer"]
    fold = run / outer
    d = {**data, "fit_eligible": fold_fit_eligible(data, outer)}
    train = role_rows(d, role)["final_optimize"]
    _, z_raw, _ = _family_final(fold, "raw", len(d["y"]))
    typ = latent_typicality_fit(z_raw[train], d["y"][train], d["donors"][train], n_classes=len(d["registry"].classes))
    files, seeds = [], {}
    for fam in ("former", "raw"):
        seeds[fam] = [sd.name for sd in sorted((fold / fam).glob("seed_*"))]
        for name in seeds[fam]:
            rel = Path("members") / run_name / fam / name
            _copy_checkpoint(fold / fam / name / "final", fold_dir / rel, classes)
            files.append(rel / "checkpoint.pt")
    from rarebit.stacked_cvae.evaluation import read_text_columns

    ref = read_text_columns(fold / "novelty.csv.gz", {"cell_barcode"}, float_precision="round_trip")
    thr = ref[ref.role == "threshold"]
    # the library's call for each threshold cell: the reference types of the within-type novelty of new cells
    np.savez(fold_dir / REFERENCE_FILE, pmax_stack=thr.pmax_stack.to_numpy(np.float64),
             latent=thr.latent.to_numpy(np.float64), residual=thr.residual.to_numpy(np.float64).astype(np.float32),
             library_size=thr.library_size.to_numpy(np.float64).astype(np.float32),
             novelty_score=thr.novelty_score.to_numpy(np.float64),
             library_call=calls.reindex(thr.cell_barcode.astype(str)).fillna(-1).astype(int).to_numpy())
    nov = dict(reference_run=run_name, seeds=seeds,
               batch_size=int(json.loads((run / "run_contract.json").read_text())["batch_size"]),
               readout=json.loads((fold / "stack_readouts.json").read_text())["global_former_raw"],
               temperature=json.loads((fold / "calibration.json").read_text())["global_former_raw"]["temperature"],
               typicality=json.loads(dumps(typ)), cut=float(np.quantile(thr.novelty_score.to_numpy(np.float64),
                                                                        FLAG_QUANTILE)),
               flag_quantile=FLAG_QUANTILE, reference_cells=int(len(thr)), reference=REFERENCE_FILE)
    return nov, files + [Path(REFERENCE_FILE)]


# ----------------------------------------------------------------------------------------------------- predict
class Bundle:
    """An exported model folder; every file is checked against its manifest before use."""

    def __init__(self, path):
        self.path = Path(path)
        check_manifest(self.path)
        self.index = json.loads((self.path / "bundle.json").read_text())
        self.classes = list(self.index["classes"])
        self.parent_by_class = self.index["parent_by_class"]
        self.genes = (self.path / "genes.txt").read_text().split("\n")[:-1]
        self.folds = list(self.index["folds"])
        self._fold = {}

    def fold(self, outer):
        if outer not in self.folds:
            raise InputError(f"{outer}: not in the bundle (folds: {self.folds})")
        if outer not in self._fold:
            check_manifest(self.path / outer)
            f = json.loads((self.path / outer / FOLD_FILE).read_text())
            f["dir"] = self.path / outer
            f["counts"] = {k: c for k, c in f["selection"]}
            f["cal"] = loads((self.path / outer / CALIBRATION_FILE).read_text())
            self._fold[outer] = f
        return self._fold[outer]


def read_input(path, *, layer=None, use_raw=False):
    """Counts (cells x genes, int32 CSR), gene names and cell names, read as rarebit prepare reads them."""
    import anndata as ad

    from rarebit.prepare import _counts_matrix

    a = ad.read_h5ad(path)
    if a.X is None and layer is None and not use_raw:
        raise InputError(f"{path}: X holds no values; read the counts from a layer (--layer) or from raw "
                         "(--use-raw)")
    x, genes = _counts_matrix(a, layer=layer, use_raw=use_raw)
    if not genes.is_unique:
        dup = sorted(set(genes[genes.duplicated()]))
        raise InputError(f"gene names must be unique; duplicated: {dup[:20]}")
    return x, genes, pd.Index(a.obs_names.astype(str)), a.obs


def _run_mlp(folder, counts, genes, device):
    from rarebit.mlp_members import PREDICT_BATCH, load_weights, predict

    model, meta = load_weights(folder, device)
    idx = gene_positions(genes, meta["genes"], str(folder))
    # one batch of cells at a time on the device, the same batches as predicting all cells at once
    prob = np.concatenate([
        predict(model, torch.as_tensor(counts[s:s + PREDICT_BATCH][:, idx].toarray(), device=device,
                                       dtype=torch.float32), np.arange(min(PREDICT_BATCH, counts.shape[0] - s)))
        for s in range(0, counts.shape[0], PREDICT_BATCH)]).astype(np.float32)
    del model
    return dict(probability=prob, genes=idx)


def _run_checkpoint(path, counts, genes, device, batch_size, residual=False):
    from rarebit.mlp_members import PREDICT_BATCH
    from rarebit.stacked_cvae.inference import predict, predict_counts, restore_checkpoint

    model, payload = restore_checkpoint(path, device)
    idx = gene_positions(genes, payload["genes"], str(path))
    sub = counts[:, idx]
    # blocks of whole batches on the device, the same batches as predicting all cells at once
    block = batch_size * max(1, PREDICT_BATCH // batch_size)
    pieces = [predict(model, torch.as_tensor(sub[s:s + block].toarray().astype(np.float32), device=device),
                      np.arange(min(block, sub.shape[0] - s)), batch_size) for s in range(0, sub.shape[0], block)]
    out = dict(probability=np.vstack([p for p, _ in pieces]), latent=np.vstack([z for _, z in pieces]), genes=idx)
    if residual:
        out["residual"] = predict_counts(model, sub, device=device)["reconstruction_residual"]
    del model
    return out


def frame_from_members(bundle: Bundle, fold, per_seed: Mapping[str, Sequence[np.ndarray]], cells, donors,
                       to_review=None):
    """The library frame of one fold from its selected members' per-seed probabilities (sorted seed order). Cells
    marked in to_review (for example cells without counts in the genes the members read) are sent to review."""
    from rarebit.library import METHOD, blend, seed_mean
    from rarebit.stacked_cvae.calibration import calibrated_prediction_frame

    n = len(cells)
    p = blend({k: seed_mean(per_seed[k]) for k in fold["counts"]}, fold["counts"])
    data = dict(contract=dict(parent_by_class=bundle.parent_by_class), truth=np.full(n, PLACEHOLDER, dtype=object),
                cells=np.asarray(cells, dtype=object), donors=np.asarray(donors, dtype=object),
                condition=np.full(n, "", dtype=object), sampling_weight=np.ones(n))
    # a flag the release reads like the novelty flags: a flagged cell is never released
    frame = calibrated_prediction_frame(data, np.arange(n), METHOD, "clean", p, fold["cal"], bundle.classes,
                                        marker_flag=to_review)
    return frame[OUTPUT_COLUMNS + [f"p_{c}" for c in bundle.classes]]


def novelty_from_members(fold, former, raw, residual, library, calls=None):
    """fold_novelty's score for new cells, from recomputed former and raw member outputs (sorted seed order).

    calls (class indices of the library's call for each cell) gives the within-type score; without it, or with a model
    folder exported before rarebit 1.2, that score is missing."""
    from rarebit.stacking import apply_cvae_stack
    from rarebit.library import seed_mean
    from rarebit.novelty import COMPONENTS, depth_percentile, within_type_score
    from rarebit.diagnostics import latent_typicality_apply
    from rarebit.temperature import apply_temperature_scaling

    nov = fold["novelty"]
    ref = np.load(fold["dir"] / nov["reference"])
    p_former = seed_mean(former)
    p_raw = seed_mean([r["probability"] for r in raw])
    z = np.concatenate([np.asarray(r["latent"], dtype=np.float64) for r in raw], axis=1)
    stack = apply_temperature_scaling(apply_cvae_stack(p_former, p_raw, nov["readout"]), nov["temperature"])
    components = dict(pmax_stack=1 - stack.max(1), latent=latent_typicality_apply(z, stack, loads(json.dumps(
        nov["typicality"]))), residual=np.mean(residual, axis=0))
    pct = {k: depth_percentile(ref[k], ref["library_size"], v, library) for k, v in components.items()}
    score = np.mean([pct[k] for k in COMPONENTS], axis=0)
    if calls is not None and "library_call" in ref.files:
        within, within_cells = within_type_score({k: ref[k] for k in COMPONENTS}, ref["library_call"], components,
                                                 np.asarray(calls))
    else:
        within, within_cells = np.full(len(score), np.nan), np.zeros(len(score), int)
    out = dict(**components, **{f"pct_{k}": v for k, v in pct.items()}, novelty_score=score,
               novelty_within_type=within, novelty_within_type_cells=within_cells,
               novelty_flag_5pct=score > nov["cut"])
    top2 = np.sort(stack, axis=1)[:, -2:]
    out["stack_top_two_gap"] = top2[:, 1] - top2[:, 0]
    return out


def predict_cells(bundle, counts, genes, cells, donors=None, *, folds="all", device=AUTO, novelty=True,
                  keep_components=False, members_out=None, log=LOGGER.info):
    """Type cells with a bundle. Returns (long frame: one row per cell and fold, info dict).

    counts (cells x genes) must hold raw counts: finite, non-negative whole numbers (check_counts). A cell with no
    counts in the genes a fold's selected members read is sent to review in that fold; info["cells_without_counts"]
    counts such cells. donors, when given, holds one value per cell. members_out, when a dict, receives
    {outer: {member: [per-seed probabilities]}} (for checks)."""
    from scipy import sparse

    bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
    device = torch.device(resolve_device(device))
    counts = sparse.csr_matrix(counts)
    genes = pd.Index(map(str, genes))
    if not genes.is_unique:
        raise InputError("gene names must be unique")
    cells = pd.Index(map(str, cells))
    if not cells.is_unique:
        dup = sorted(set(cells[cells.duplicated()]))
        raise InputError(f"cell names must be unique (see AnnData.obs_names_make_unique); duplicated: {dup[:20]}")
    if not len(cells) or not counts.shape[0]:
        raise InputError("the input holds no cells")
    if counts.shape != (len(cells), len(genes)):
        raise InputError(f"counts are {counts.shape[0]} cells x {counts.shape[1]} genes, but {len(cells)} cell names "
                         f"and {len(genes)} gene names were given")
    check_counts(counts)
    donors = np.full(len(cells), "unknown", dtype=object) if donors is None else np.asarray(donors, dtype=object)
    if donors.shape != (len(cells),):
        raise InputError(f"donors must hold one value per cell: {donors.size} values for {len(cells)} cells")
    wanted = bundle.folds if folds in ("all", None) else ([folds] if isinstance(folds, str) else list(folds))
    info = dict(cells=int(len(cells)), folds=wanted, novelty=None, provenance=provenance(),
                bundle=str(bundle.path))
    library, why = None, None
    if novelty:
        where = genes.get_indexer(bundle.genes)
        if (where < 0).any():
            why = f"{int((where < 0).sum())} of the model's {len(bundle.genes)} genes are not in the input"
        else:
            library = np.asarray(sparse.csr_matrix(counts[:, where], dtype=np.float32).sum(1)).ravel()
    frames, without_counts = [], np.zeros(len(cells), bool)
    for outer in wanted:
        fold = bundle.fold(outer)
        per_seed, cache, read = {}, {}, set()
        for m in fold["members"]:
            outs = []
            for sd in m["seeds"]:
                folder = fold["dir"] / "members" / m["run"] / m["family"] / sd
                if m["kind"] == "mlp":
                    outs.append(_run_mlp(folder, counts, genes, device))
                else:
                    cache[(m["run"], m["family"], sd)] = _run_checkpoint(
                        folder / "checkpoint.pt", counts, genes, device, m["batch_size"],
                        residual=m["family"] == "raw" and library is not None)
                    outs.append(cache[(m["run"], m["family"], sd)])
            per_seed[m["key"]] = [o["probability"] for o in outs]
            read.update(i for o in outs for i in o["genes"].tolist())
        if members_out is not None:
            members_out[outer] = per_seed
        # a cell with no counts in the genes the fold's members read is never released: it goes to review
        empty = np.asarray(counts[:, sorted(read)].sum(1)).ravel() == 0
        without_counts |= empty
        frame = frame_from_members(bundle, fold, per_seed, cells, donors, to_review=empty)
        if novelty and fold.get("novelty") and library is not None:
            nov = fold["novelty"]
            got = {}
            for fam in ("former", "raw"):
                got[fam] = []
                for sd in nov["seeds"][fam]:
                    key = (nov["reference_run"], fam, sd)
                    if key not in cache or (fam == "raw" and "residual" not in cache[key]):
                        cache[key] = _run_checkpoint(fold["dir"] / "members" / nov["reference_run"] / fam / sd /
                                                     "checkpoint.pt", counts, genes, device, nov["batch_size"],
                                                     residual=fam == "raw")
                    got[fam].append(cache[key])
            n = novelty_from_members(fold, [g["probability"] for g in got["former"]], got["raw"],
                                     [g["residual"] for g in got["raw"]], library,
                                     calls=pd.Index(bundle.classes).get_indexer(frame["prediction"].astype(str)))
            frame["novelty_score"] = n["novelty_score"]
            frame["novelty_flag_5pct"] = n["novelty_flag_5pct"]
            frame["novelty_within_type"] = n["novelty_within_type"]
            frame["novelty_within_type_cells"] = n["novelty_within_type_cells"]
            if keep_components:
                for k in ("pmax_stack", "latent", "residual", "stack_top_two_gap"):
                    frame[k] = n[k]
        elif novelty:
            frame["novelty_score"] = np.nan
            frame["novelty_flag_5pct"] = pd.NA
            frame["novelty_within_type"] = np.nan
            frame["novelty_within_type_cells"] = 0
        frame.insert(0, "fold", outer)
        frames.append(frame)
        log(json.dumps(dict(fold=outer, cells=int(len(frame)))))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if novelty:
        # a fold exported with --no-novelty (or from a run without novelty tables) has no novelty reference
        lacking = [o for o in wanted if not bundle.fold(o).get("novelty")]
        if library is None:
            info["novelty"] = f"not computed: {why}"
        elif len(lacking) == len(wanted):
            info["novelty"] = ("not computed: the model has no novelty reference (exported with --no-novelty, or "
                               "from a run without novelty tables)")
        elif lacking:
            info["novelty"] = f"computed, except for folds {lacking}, which have no novelty reference"
        else:
            info["novelty"] = "computed"
    # cells with no counts in the genes the members of a fold read, sent to review in that fold
    info["cells_without_counts"] = int(without_counts.sum())
    return pd.concat(frames, ignore_index=True), info


def _parents(p, classes, parent_by_class):
    from rarebit.thresholds import parent_probabilities

    return parent_probabilities(p, classes, parent_by_class)


def near_ties(p, classes, parent_by_class, cal, margin=1e-4):
    """Cells whose calibrated probabilities p sit within margin of a decision: the top two classes or the
    top two parents differ by less than margin, or a probability the release compares with a fitted threshold
    (core, strict_core for the top class; parent_core for the top parent) is within margin of it."""
    p = np.asarray(p, float)
    parent, _ = _parents(p, classes, parent_by_class)
    tie = np.zeros(len(p), bool)
    for q in (p, parent):
        if q.shape[1] > 1:
            top2 = np.sort(q, axis=1)[:, -2:]
            tie |= (top2[:, 1] - top2[:, 0]) < margin
    for q, fits in ((p, cal["core"]), (p, cal["strict_core"]), (parent, cal["parent_core"])):
        pred, conf = q.argmax(1), q.max(1)
        thr = np.array([np.nan if r is None else float(r["threshold"]) for r in fits["class_fits"]])
        t = thr[pred]
        tie |= np.isfinite(t) & (np.abs(conf - t) < margin)
    return tie


def check_against_stored(new: pd.DataFrame, stored: pd.DataFrame, classes, parent_by_class, cal, *,
                         probability_tolerance=5e-5, margin=1e-4):
    """Compare predict's frame (new) with the library's written frame (stored, text) for one fold.

    Every cell that is not a near tie must match on every check column, and class and parent probabilities must
    agree within probability_tolerance. Returns the counts."""
    a = as_written(new).set_index("cell_barcode")
    b = stored.set_index("cell_barcode").loc[a.index]
    pcols = [f"p_{c}" for c in classes]
    pa, pb = a[pcols].to_numpy(dtype=float), b[pcols].to_numpy(dtype=float)
    dp = np.abs(pa - pb).max(1)
    dparent = np.abs(_parents(pa, classes, parent_by_class)[0] - _parents(pb, classes, parent_by_class)[0]).max(1)
    differ = np.zeros(len(a), bool)
    per_column = {}
    for c in CHECK_COLUMNS:
        d = a[c].to_numpy() != b[c].to_numpy()
        per_column[c] = int(d.sum())
        differ |= d
    tie = near_ties(pb, classes, parent_by_class, cal, margin)
    return dict(cells=int(len(a)), max_abs_probability_difference=float(max(dp.max(), dparent.max())) if len(a)
                else 0.0, near_ties=int(tie.sum()), differing=int(differ.sum()),
                differing_not_near_tie=int((differ & ~tie).sum()), differing_near_tie=int((differ & tie).sum()),
                differ_by_column=per_column, differing_cells=a.index[differ].tolist())


def summarize_folds(long: pd.DataFrame) -> pd.DataFrame:
    """Per cell: each fold's call, the most common call, how many folds gave it and how many release it.

    A description: no rule for combining folds has been tested."""
    calls = long.pivot(index="cell_barcode", columns="fold", values="prediction")
    calls.columns = [f"call_{c}" for c in calls.columns]
    g = long.groupby(["cell_barcode", "prediction"], sort=True)
    tally = g.size().rename("folds").reset_index()
    tally["released"] = g["resolution"].apply(lambda r: int((r == RELEASED).sum())).to_numpy()
    tally = tally.sort_values(["cell_barcode", "folds", "prediction"], ascending=[True, False, True])
    top = tally.drop_duplicates("cell_barcode").set_index("cell_barcode")
    out = pd.DataFrame(dict(most_common_call=top["prediction"], folds_giving_it=top["folds"],
                            folds_releasing_it=top["released"], folds=long.groupby("cell_barcode").size()))
    order = pd.unique(long["cell_barcode"])
    return out.join(calls).loc[order].reset_index().rename(columns={"index": "cell_barcode"})
