"""Calibrated release for any classifier's donor-held-out probabilities (rarebit roles, rarebit release).

The library command and this module call the same function, release_fold, so another classifier's calls are released
exactly as Rarebit's own. Per outer fold it needs the final model's probabilities for the temperature, threshold and
test cells and, for the every-donor rules, out-of-fold probabilities for the development cells.

- release_fold: one fold's temperature, thresholds and per-cell frame.
- release_frames: every fold, from per-fold probability tables.
- certify: fits a user's fit_predict on Rarebit's donor folds and releases its calls.
- write_roles: the donor roles rarebit train would write, without training.

The 90% bound is nominal, bounds each type's pooled error rather than each donor's, and counts errors against the
calibration labels. Out-of-fold rows must come from models that never saw that donor: certify ensures it,
hand-made tables must.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from rarebit.errors import InputError
from rarebit.stacked_cvae.calibration import calibrated_prediction_frame, check_release_options, fit_calibration
from rarebit.stacked_cvae.datasets import load_benchmark
from rarebit.stacked_cvae.evaluation import read_text_columns
from rarebit.stacked_cvae.splits import grouped_roles, indices, role_rows

# release calibration -> release rule for the strict and parent thresholds (rarebit.stacked_cvae.calibration)
CALIBRATIONS = {"held_out": "worst_donor", "every_donor_floor": "donor_floor", "every_donor_bound": "cluster_bound"}
DEFAULT_CALIBRATION = "every_donor_bound"
EXTERNAL_METHOD = "external_classifier"
SUM_TOLERANCE = 1e-6
FRAME_COLUMNS = ["cell_barcode", "donor_id", "reference_label", "prediction", "core", "strict_core", "review",
                 "resolution", "released_label", "parent_candidate"]
FINAL_FITS = ("development", "final_optimize")


def release_fold(data, rows, probability, development_probability=None, classes=None, *,
                 calibration=DEFAULT_CALIBRATION, method=EXTERNAL_METHOD, release_options=None):
    """Calibrate one outer fold and frame its test cells.

    rows holds row indices: temperature and threshold (readout-eligible cells of those donors),
    test and, for the every-donor rules, development. probability is an (n cells x k classes) array whose
    temperature, threshold and test rows hold the final model's probabilities; development_probability holds the
    out-of-fold probabilities of the development rows, in that order. Returns the frame, the calibration and the
    temperature and threshold cells used. release_options (every-donor rules only; None changes nothing) goes to
    rarebit.stacked_cvae.calibration.fit_calibration.
    """
    if calibration not in CALIBRATIONS:
        raise InputError(f"calibration must be one of {sorted(CALIBRATIONS)}")
    classes = list(data["registry"].classes) if classes is None else classes
    temp, thr, test = rows["temperature"], rows["threshold"], rows["test"]
    if calibration == "held_out":
        cal = fit_calibration(probability, data, temp, thr, classes, release_options=release_options)
        cal_temp, cal_thr = temp, thr
    else:
        if development_probability is None:
            raise InputError(f"{calibration} needs out-of-fold probabilities for the development cells")
        dev = rows["development"]
        pc = probability.copy()
        pc[dev] = development_probability
        extra = dev[data["readout_eligible"][dev]]
        cal_temp, cal_thr = np.concatenate([temp, extra]), np.concatenate([thr, extra])
        cal = fit_calibration(pc, data, cal_temp, cal_thr, classes, release_rule=CALIBRATIONS[calibration],
                              release_options=release_options)
    frame = calibrated_prediction_frame(data, test, method, "clean", probability[test], cal, classes)
    return frame, cal, cal_temp, cal_thr


def fold_rows(data, role, *, test_condition=None):
    """Row indices of one outer fold: readout-eligible temperature and threshold cells, every test cell (of
    test_condition when given) and the readout-eligible development cells (the ones calibration reads)."""
    rows = role_rows(data, role, test_condition=test_condition)
    dev = rows["development"]
    return dict(temperature=rows["temperature"], threshold=rows["threshold"], test=rows["test"],
                development=dev[data["readout_eligible"][dev]])


def check_fold_rows(data, roles, *, calibration=DEFAULT_CALIBRATION, test_condition=None, training_condition=None):
    """Refuse, before any work, a fold with no test cells (of test_condition) or no cells to fit its temperature or
    thresholds on (InputError naming the fold). Those cells are the readout-eligible cells of the temperature or
    threshold donors (of training_condition, when data was loaded with one), plus those of the development donors
    under the every-donor rules."""
    for role in roles:
        rows = fold_rows(data, role, test_condition=test_condition)
        if not len(rows["test"]):
            what = f" of test condition {test_condition!r}" if test_condition else ""
            raise InputError(f"{role['outer']}: no test cells{what} (test donors {role['test']})")
        extra = rows["development"] if calibration != "held_out" else []
        for name in ("temperature", "threshold"):
            if not len(rows[name]) + len(extra):
                what = f" of training condition {training_condition!r}" if training_condition else ""
                donors = f"{name} donors {role[name]}" + (" or development donors" if calibration != "held_out"
                                                           else "")
                raise InputError(f"{role['outer']}: no labeled cells{what} to fit the {name} on ({donors})")


def check_probabilities(p, classes, *, cells=None, what="probabilities"):
    """Validate a probability array (a row per cell, a column per class): finite, non-negative, rows summing to 1
    within SUM_TOLERANCE (then renormalized). cells names rows in error messages. The array is made row-major
    first, so a table (column-major through pandas) and an array with the same values give the same row sums to the
    last bit."""
    p = np.ascontiguousarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(classes):
        raise InputError(f"{what}: expected {len(classes)} class columns, got shape {p.shape}")
    name = (lambda i: str(cells[i])) if cells is not None else str
    bad = np.flatnonzero(~np.isfinite(p).all(1))
    if len(bad):
        raise InputError(f"{what}: non-finite probabilities for {len(bad)} cells, e.g. {[name(i) for i in bad[:5]]}")
    bad = np.flatnonzero((p < 0).any(1))
    if len(bad):
        raise InputError(f"{what}: negative probabilities for {len(bad)} cells, e.g. {[name(i) for i in bad[:5]]}")
    s = p.sum(1)
    bad = np.flatnonzero(np.abs(s - 1) > SUM_TOLERANCE)
    if len(bad):
        raise InputError(f"{what}: rows summing outside 1 +- {SUM_TOLERANCE} for {len(bad)} cells, e.g. "
                         f"{[(name(i), float(s[i])) for i in bad[:5]]}")
    return p / s[:, None]


def table_to_rows(table, data, classes, needed, *, what):
    """A probability table (cell_barcode and one column per class; a DataFrame or a .csv or .csv.gz file) as an array
    with a row per contract cell; every needed row must be present. Rows for cells outside the contract are an
    error; rows not needed are ignored."""
    t = read_text_columns(table, {"cell_barcode"}) if not isinstance(table, pd.DataFrame) else table.copy()
    if "cell_barcode" not in t:
        raise InputError(f"{what}: no cell_barcode column")
    t["cell_barcode"] = t["cell_barcode"].astype(str)
    cols = [c for c in t.columns if c != "cell_barcode"]
    missing, extra = [c for c in classes if c not in cols], [c for c in cols if c not in classes]
    if missing or extra:
        raise InputError(f"{what}: class columns must equal the contract's classes; missing {missing}, extra {extra}")
    if not t.cell_barcode.is_unique:
        dup = t.cell_barcode[t.cell_barcode.duplicated()].unique()[:5].tolist()
        raise InputError(f"{what}: duplicated cells, e.g. {dup}")
    pos = pd.Series(np.arange(len(data["cells"])), index=pd.Index(data["cells"].astype(str)))
    unknown = ~t.cell_barcode.isin(pos.index)
    if unknown.any():
        raise InputError(f"{what}: {int(unknown.sum())} cells not in the contract, e.g. "
                         f"{t.cell_barcode[unknown].head(5).tolist()}")
    rows = pos.loc[t.cell_barcode].to_numpy()
    have = np.zeros(len(data["cells"]), bool)
    have[rows] = True
    lack = needed[~have[needed]]
    if len(lack):
        raise InputError(f"{what}: {len(lack)} needed cells have no row, e.g. {data['cells'][lack[:5]].tolist()}")
    out = np.full((len(data["cells"]), len(classes)), np.nan)
    out[rows] = check_probabilities(t[classes].to_numpy(), classes, cells=t.cell_barcode.to_numpy(), what=what)
    return out


def read_roles(roles):
    """Outer folds of a donor_roles.json path, its content, or a list of folds."""
    if isinstance(roles, (str, Path)):
        roles = json.loads(Path(roles).read_text())
    return roles["outer_folds"] if isinstance(roles, Mapping) else list(roles)


def _load(contract, training_condition=None):
    data = load_benchmark(contract, training_condition=training_condition)
    data["noise_calibration"] = False
    return data


def _release_all(data, roles, get_final, get_development, *, calibration, method, test_condition, output_dir,
                 release_options=None):
    classes = list(data["registry"].classes)
    frames, records = [], []
    for role in roles:
        rows = fold_rows(data, role, test_condition=test_condition)
        need = np.concatenate([rows["temperature"], rows["threshold"], rows["test"]])
        p = np.full((len(data["cells"]), len(classes)), 1.0 / len(classes))
        p[need] = get_final(role, rows, need)[need]
        dp = None
        if calibration != "held_out":
            dp = get_development(role, rows)[rows["development"]]
        frame, cal, cal_temp, cal_thr = release_fold(data, rows, p, dp, classes, calibration=calibration,
                                                     method=method, release_options=release_options)
        frames.append(frame)
        records.append({"outer": role["outer"], "test": "|".join(role["test"]), "calibration": calibration,
                        "development_cells": int(len(rows["development"])) if dp is not None else 0,
                        "temperature_cells": int(len(cal_temp)), "threshold_cells": int(len(cal_thr)),
                        "threshold_donors": int(len(set(data["donors"][cal_thr]))),
                        "temperature": cal["temperature"]["temperature"]})
    out = pd.concat(frames, ignore_index=True)
    out = out[FRAME_COLUMNS + [c for c in out.columns if c.startswith("p_")]]
    if not out["cell_barcode"].is_unique:
        raise AssertionError("every cell must be released exactly once")
    if output_dir is not None:
        o = Path(output_dir)
        o.mkdir(parents=True, exist_ok=True)
        out.to_csv(o / "release_predictions.csv.gz", index=False)
        pd.DataFrame(records).to_csv(o / "release_folds.csv", index=False)
    return out


def release_frames(contract, roles, final: Mapping, development: Mapping | None = None, *,
                   calibration=DEFAULT_CALIBRATION, method=EXTERNAL_METHOD, training_condition=None,
                   test_condition=None, output_dir=None, release_options=None):
    """Release a classifier's calls on every outer fold of roles (a donor_roles.json path or its content).

    final and development map each outer fold name to a probability table (DataFrame or .csv[.gz] path with
    cell_barcode and one column per class of the contract): final must cover the fold's readout-eligible
    temperature and threshold cells and all its test cells; development (every-donor rules only) must cover its
    readout-eligible development cells, each predicted by a model that did not train on that cell's donor. Returns
    the per-cell frame (columns as library_predictions.csv.gz) and, with output_dir, writes
    release_predictions.csv.gz and release_folds.csv.
    """
    if calibration not in CALIBRATIONS:
        raise InputError(f"calibration must be one of {sorted(CALIBRATIONS)}")
    check_release_options(release_options, CALIBRATIONS[calibration])
    data = _load(contract, training_condition)
    classes = list(data["registry"].classes)
    roles = read_roles(roles)
    for role in roles:
        if role["outer"] not in final:
            raise InputError(f"no final probabilities for {role['outer']}")
        if calibration != "held_out" and (development is None or role["outer"] not in development):
            raise InputError(f"{calibration}: no development (out-of-fold) probabilities for {role['outer']}")
    check_fold_rows(data, roles, calibration=calibration, test_condition=test_condition,
                    training_condition=training_condition)

    def get_final(role, rows, need):
        return table_to_rows(final[role["outer"]], data, classes, need, what=f"{role['outer']} final")

    def get_development(role, rows):
        return table_to_rows(development[role["outer"]], data, classes, rows["development"],
                             what=f"{role['outer']} development")

    return _release_all(data, roles, get_final, get_development, calibration=calibration, method=method,
                        test_condition=test_condition, output_dir=output_dir, release_options=release_options)


def certify(contract, fit_predict: Callable, output_dir=None, *, calibration=DEFAULT_CALIBRATION, roles=None,
            outer_folds=None, final_fit="development", method=EXTERNAL_METHOD, training_condition=None,
            test_condition=None, release_options=None):
    """Fit fit_predict on Rarebit's donor folds and release its calls.

    fit_predict(data, fit_rows, query_rows, classes, fold) trains on fit_rows of data (the loaded contract) and
    returns probabilities for query_rows (a row per query cell, a column per class); fold names the outer fold and,
    for an inner fit, the inner fold (otherwise None). Per outer fold it is fitted once for the final model and, under
    the every-donor calibrations, once per inner fold, so every development cell's out-of-fold probability comes from a
    model that never saw its donor.
    final_fit picks the final model's donors ("development" or "final_optimize"). roles defaults to those rarebit
    train would use. With output_dir, the probabilities are also written per fold (readable by rarebit release).
    """
    if final_fit not in FINAL_FITS:
        raise InputError(f"final_fit must be one of {FINAL_FITS}")
    if calibration not in CALIBRATIONS:
        raise InputError(f"calibration must be one of {sorted(CALIBRATIONS)}")
    check_release_options(release_options, CALIBRATIONS[calibration])
    data = _load(contract, training_condition)
    classes = list(data["registry"].classes)
    roles = read_roles(roles if roles is not None else grouped_roles(data["donors"], outer_folds=outer_folds))
    check_fold_rows(data, roles, calibration=calibration, test_condition=test_condition,
                    training_condition=training_condition)
    eligible = data["fit_eligible"]

    def fit_rows(names):
        r = indices(data, names)
        return r[eligible[r]]

    def run(fit, query, fold):
        p = np.full((len(data["cells"]), len(classes)), np.nan)
        if len(query):
            p[query] = check_probabilities(fit_predict(data, fit, query, classes, fold), classes,
                                           cells=data["cells"][query], what=f"fit_predict {fold}")
        return p

    def write(role, p, rows, name):
        if output_dir is not None:
            o = Path(output_dir) / role["outer"]
            o.mkdir(parents=True, exist_ok=True)
            t = pd.DataFrame(p[rows], columns=classes)
            t.insert(0, "cell_barcode", data["cells"][rows].astype(str))
            t.to_csv(o / name, index=False)

    def get_final(role, rows, need):
        names = role["development"] if final_fit == "development" else role["final_optimize"]
        p = run(fit_rows(names), need, {"outer": role["outer"], "inner": None})
        write(role, p, need, "final.csv.gz")
        return p

    def get_development(role, rows):
        dev = rows["development"]
        p = np.full((len(data["cells"]), len(classes)), np.nan)
        for inn in role["inner"]:
            names = inn["optimize"] + inn["checkpoint"] if final_fit == "development" else inn["optimize"]
            query = dev[np.isin(data["donors"][dev], inn["assess"])]
            p[query] = run(fit_rows(names), query, {"outer": role["outer"], "inner": inn["fold"]})[query]
        if not np.isfinite(p[dev]).all():
            raise RuntimeError(f"{role['outer']}: development cells without an out-of-fold prediction")
        write(role, p, dev, "oof.csv.gz")
        return p

    return _release_all(data, roles, get_final, get_development, calibration=calibration, method=method,
                        test_condition=test_condition, output_dir=output_dir, release_options=release_options)


def write_roles(contract, output, *, outer_folds=None):
    """Write the donor roles rarebit train would write for contract (same seed and fold count)."""
    from rarebit.stacked_cvae.artifacts import write_json

    data = load_benchmark(contract)
    roles = grouped_roles(data["donors"], outer_folds=outer_folds)
    write_json(output, roles)  # the same writer and layout as `rarebit train`'s donor_roles.json
    return roles
