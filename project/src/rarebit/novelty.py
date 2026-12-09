"""Continuous novelty score: how unlike the training cell types a cell is (rarebit novelty).

Per outer fold, the score averages three percentiles, each among the fold's threshold-donor cells of similar
sequencing depth (log-library tertile):

- pmax_stack: one minus the top probability of the temperature-scaled cvae_hvg and cvae_markers stack;
- latent: cvae_markers' latent typicality distance;
- residual: cvae_markers' mean count reconstruction residual.

novelty_flag_5pct marks cells above the threshold donors' 95th percentile. Neither column changes the release; a
high score is a reason to look, not a call.

In the library table and in rarebit predict output, novelty_within_type measures the same three parts only against
the threshold donors' cells that the library calls the same type as the cell (no value when there are fewer than 10,
or when the run's novelty table has no row for the cell, as when the library frames another test condition).
Cells of small rare types score high on the pooled score because the model knows them less well; within their type
they are compared with cells like them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rarebit.devices import AUTO, resolve_device
from rarebit.errors import MissingInputError
from rarebit.logs import LOGGER
from rarebit.stacked_cvae.datasets import full_rows

COMPONENTS = ("pmax_stack", "latent", "residual")
FLAG_QUANTILE = 0.95
COLUMNS = ("novelty_score", "novelty_flag_5pct")
# within-type columns (module docstring); a type with fewer reference cells than this gets no value
WITHIN_TYPE_COLUMNS = ("novelty_within_type", "novelty_within_type_cells")
WITHIN_TYPE_MIN_CELLS = 10


def depth_percentile(reference, reference_library, x, library):
    """Percentile of x among reference values in the same log-library tertile (tertiles of the reference)."""
    edges = np.quantile(np.log1p(reference_library), [1 / 3, 2 / 3])
    rb = np.searchsorted(edges, np.log1p(reference_library), side="right")
    xb = np.searchsorted(edges, np.log1p(library), side="right")
    out = np.empty(len(x))
    for k in range(3):
        r = np.sort(reference[rb == k])
        m = xb == k
        out[m] = np.searchsorted(r, x[m], side="right") / max(len(r), 1)
    return out


def within_type_score(reference, reference_type, values, value_type, minimum_cells=WITHIN_TYPE_MIN_CELLS):
    """Each cell's novelty among reference cells called the same type: the mean over COMPONENTS of its percentile
    among those cells (the same percentile as depth_percentile, without depth strata).

    reference and values map each component to an array; reference_type and value_type are the called types (class
    indices; a negative index matches nothing). Returns the score and the number of reference cells of each cell's
    type. The score is NaN where the type has fewer than minimum_cells reference cells, and where any of the cell's
    parts is missing or not finite (a test cell with no row in the run's novelty table); such a cell still gets its
    type's reference count."""
    reference_type, value_type = np.asarray(reference_type), np.asarray(value_type)
    score = np.full(len(value_type), np.nan)
    cells = np.zeros(len(value_type), int)
    for t in np.unique(value_type):
        if t < 0:  # no call to compare with
            continue
        here, ref = value_type == t, reference_type == t
        cells[here] = int(ref.sum())
        if ref.sum() < minimum_cells:
            continue
        pct = [np.searchsorted(np.sort(np.asarray(reference[k])[ref]), np.asarray(values[k])[here], side="right")
               / ref.sum() for k in COMPONENTS]
        score[here] = np.mean(pct, axis=0)
    # a missing part would rank above every reference cell (searchsorted puts NaN last), reading as most novel
    known = np.ones(len(value_type), bool)
    for k in COMPONENTS:
        known &= np.isfinite(np.asarray(values[k], dtype=float))
    score[~known] = np.nan
    return score, cells


def _family_final(fold, family, n):
    probs, latents, checkpoints = [], [], []
    for seed_dir in sorted((fold / family).glob("seed_*")):
        z = np.load(seed_dir / "final" / "predictions.npz")
        probs.append(full_rows(z["probability"], z["rows"], n))
        latents.append(full_rows(z["latent"], z["rows"], n))
        checkpoints.append(seed_dir / "final" / "checkpoint.pt")
    if not probs:
        raise MissingInputError(f"{fold / family}: no seeds")
    return np.mean(probs, axis=0), np.concatenate(latents, axis=1), checkpoints


def fold_novelty(data, fold, role, *, device=AUTO, test_condition=None):
    """The novelty frame of one finished outer fold: its threshold-donor and test cells (column role)."""
    from rarebit.stacking import apply_cvae_stack
    from rarebit.diagnostics import latent_typicality_apply, latent_typicality_fit
    from rarebit.stacked_cvae.inference import predict_counts, restore_checkpoint
    from rarebit.stacked_cvae.splits import role_rows

    device = resolve_device(device)
    from rarebit.temperature import apply_temperature_scaling

    fold = Path(fold)
    n = len(data["y"])
    fold_rows = role_rows(data, role, test_condition=test_condition)
    thr, train, test = fold_rows["threshold"], fold_rows["final_optimize"], fold_rows["test"]
    cal = json.loads((fold / "calibration.json").read_text())
    readouts = json.loads((fold / "stack_readouts.json").read_text())
    p_former, _, _ = _family_final(fold, "former", n)
    p_raw, z_raw, checkpoints = _family_final(fold, "raw", n)
    stack = apply_temperature_scaling(apply_cvae_stack(p_former, p_raw, readouts["global_former_raw"]),
                                      cal["global_former_raw"]["temperature"])
    rows = np.concatenate([thr, test])
    typ = latent_typicality_fit(z_raw[train], data["y"][train], data["donors"][train],
                                n_classes=len(data["registry"].classes))
    latent = latent_typicality_apply(z_raw[rows], stack[rows], typ)
    residual = []
    for path in checkpoints:
        model, payload = restore_checkpoint(path, device)
        residual.append(predict_counts(model, data["counts"][rows][:, payload["gene_positions"]],
                                       device=device)["reconstruction_residual"])
        del model
    components = dict(pmax_stack=1 - stack[rows].max(1), latent=latent, residual=np.mean(residual, axis=0))
    library = np.asarray(data["counts"][rows].sum(1)).ravel()
    nt = len(thr)
    pct = {k: depth_percentile(v[:nt], library[:nt], v, library) for k, v in components.items()}
    score = np.mean([pct[k] for k in COMPONENTS], axis=0)
    cut = float(np.quantile(score[:nt], FLAG_QUANTILE))
    return pd.DataFrame(dict(cell_barcode=data["cells"][rows], donor_id=data["donors"][rows],
                             role=np.r_[np.repeat("threshold", nt), np.repeat("test", len(test))],
                             library_size=library, **components, **{f"pct_{k}": v for k, v in pct.items()},
                             novelty_score=score, novelty_flag_5pct=score > cut))


def run_novelty(contract, run, output_dir=None, *, device=AUTO, folds=None, overwrite=False, log=LOGGER.info):
    """Write <output_dir>/<outer>/novelty.csv.gz for every finished fold of a rarebit train run.

    The data are loaded as the run loaded them (withheld class, training and test condition, fold exclusions, all
    read from its run_contract.json). output_dir defaults to the run itself. folds (default: every finished fold)
    must name folds of the run.
    """
    from rarebit.stacked_cvae.datasets import check_fold_names, fold_fit_eligible, load_run_data, run_settings

    run = Path(run)
    out = run if output_dir is None else Path(output_dir)
    settings = run_settings(run)
    roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
    check_fold_names(folds, roles, run)
    data = load_run_data(contract, run)
    written = []
    for role in roles:
        fold = run / role["outer"]
        if folds and role["outer"] not in folds or not (fold / "fold_complete.json").exists():
            continue
        target = out / role["outer"] / "novelty.csv.gz"
        if target.exists() and not overwrite:
            continue
        d = {**data, "fit_eligible": fold_fit_eligible(data, role["outer"])}
        frame = fold_novelty(d, fold, role, device=device, test_condition=settings.get("test_condition"))
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)
        written.append(target)
        test = frame[frame.role == "test"]
        log(f"{role['outer']}: {len(test)} test cells, {int(test.novelty_flag_5pct.sum())} flagged at 5%")
    return written
