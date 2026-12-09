"""The project's deliverables: the data sample, the two trained Rarebit models, and what they predict.

The sample is all 5,126 cells of one held-out donor (P1) of the CITE-seq blood set of Experiment 1A (Hao et al.
2021), as raw RNA counts; for the three rare types (HSPC, pDC, plasmablasts) the truth is the authors' label
confirmed by surface protein. The two models are Rarebit's for that donor's fold, one trained with clean labels and
one with 20% of training labels set to a random wrong type. Each is the mean of five gated MLPs (the member the
library chose for this fold), with the run's temperature and release thresholds (`data/release_<run>.json`).

    sample = load_sample()
    model = load_model("clean")
    probabilities = predict(model, sample)
    frame = release(model, sample, probabilities)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import f1_score

from rarebit.library import norm
from rarebit.mlp_members import GatedMLP
from rarebit.mlp_members import predict as predict_network
from rarebit.stacked_cvae.calibration import calibrated_prediction_frame

FOLDER = Path(__file__).resolve().parents[1]
DATA, MODELS = FOLDER / "data", FOLDER / "models"
RARE = ("HSPC", "pDC", "Plasmablast")
RUNS = {"clean": "clean labels", "noisy": "20% wrong labels"}
TOOLS = {"scANVI": "scanvi", "CellTypist": "celltypist"}   # the published tools' stored calls in the sample


@dataclass
class Sample:
    """One held-out donor's cells: raw counts (cells x genes), the genes, and per cell the truth and stored calls."""
    counts: sparse.csr_matrix
    genes: list
    cells: pd.DataFrame

    @property
    def truth(self) -> np.ndarray:
        return self.cells.true_label.to_numpy()


@dataclass
class Model:
    """One trained model: the five networks of its member, and the fold's settings (classes, genes, parent groups,
    selected members, temperature and release thresholds)."""
    run: str
    settings: dict
    networks: list
    seeds: list

    @property
    def classes(self) -> list:
        return self.settings["classes"]


def load_sample() -> Sample:
    """Donor P1's cells from `data/`."""
    counts = sparse.load_npz(DATA / "p1_counts.npz").tocsr()
    genes = pd.read_csv(DATA / "genes.csv")["gene"].tolist()
    return Sample(counts, genes, pd.read_csv(DATA / "p1_cells.csv.gz"))


def describe_sample(sample: Sample) -> pd.Series:
    """Size and composition of the sample."""
    composition = sample.cells.true_label.value_counts()
    others = composition.drop(list(RARE))
    return pd.Series({"donor": sample.cells.donor_id.iat[0], "cells": sample.counts.shape[0],
                      "genes": sample.counts.shape[1], "cell types": len(composition),
                      **{f"{t} cells": int(composition[t]) for t in RARE},
                      "rare types' share": f"{composition[list(RARE)].sum() / len(sample.cells):.1%}",
                      "other types' cells": f"{others.min()} to {others.max()} each"})


def load_model(run: str) -> Model:
    """The model trained with clean labels (run "clean") or with 20% wrong labels ("noisy"), from `models/`."""
    if run not in RUNS:
        raise ValueError(f"run must be one of {list(RUNS)}")
    settings = json.loads((DATA / f"release_{run}.json").read_text())
    networks, seeds = [], []
    for path in sorted(MODELS.glob(f"rarebit_{run}_*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = GatedMLP(saved["n_genes"], len(saved["classes"]), saved["recipe"]["dropout"], saved["recipe"]["gate"])
        net.load_state_dict(saved["state_dict"])
        net.eval()
        if saved["classes"] != settings["classes"] or saved["n_genes"] != len(settings["genes"]):
            raise ValueError(f"{path.name} does not match data/release_{run}.json")
        networks.append(net)
        seeds.append(saved["seed"])
    return Model(run, settings, networks, seeds)


def describe_model(model: Model) -> pd.Series:
    """What the model is: its member, networks, size, genes, classes and calibration."""
    calibration = model.settings["calibration"]
    return pd.Series({
        "member chosen by the library": ", ".join(k.split(":")[1] for k in model.settings["selected_members"]),
        "networks (seeds)": f"{len(model.networks)} ({', '.join(map(str, model.seeds))})",
        "parameters per network": f"{sum(p.numel() for p in model.networks[0].parameters()):,}",
        "genes read": len(model.settings["genes"]), "cell types": len(model.classes),
        "parent groups": len(set(model.settings["parent_by_class"].values())),
        "temperature": round(model.settings["temperature"], 3),
        "types with a release threshold": sum(f is not None for f in calibration["strict_core"]["class_fits"]),
        "parent groups with a release threshold": sum(f is not None for f in calibration["parent_core"]["class_fits"]),
    })


def predict(model: Model, sample: Sample) -> np.ndarray:
    """Calibration-free probabilities (cells x classes): the mean of the five networks' probabilities, renormalized;
    all five read the model's 1,000 genes from the sample by name."""
    index = {g: i for i, g in enumerate(sample.genes)}
    columns = [index[g] for g in model.settings["genes"]]
    x = torch.as_tensor(sample.counts[:, columns].toarray(), dtype=torch.float32)
    rows = np.arange(x.shape[0])
    return norm(np.mean([predict_network(net, x, rows).astype(np.float64) for net in model.networks], axis=0))


def calls(model: Model, probabilities: np.ndarray) -> np.ndarray:
    """The most probable type of each cell."""
    return np.asarray(model.classes)[probabilities.argmax(1)]


def release(model: Model, sample: Sample, probabilities: np.ndarray) -> pd.DataFrame:
    """Rarebit's release step: temperature-scaled probabilities, then each call released as its type, as its parent
    group, or left for review, by the thresholds fitted on other donors (one row per cell)."""
    s = model.settings
    data = dict(contract=dict(parent_by_class=s["parent_by_class"]), truth=sample.truth,
                cells=sample.cells.cell_barcode.to_numpy(), donors=sample.cells.donor_id.to_numpy(),
                condition=sample.cells.condition.to_numpy(), sampling_weight=sample.cells.sampling_weight.to_numpy())
    rows = np.arange(len(sample.cells))
    # scenario "clean": the cells as measured (no stress perturbation), whichever labels the model was trained on
    return calibrated_prediction_frame(data, rows, method="Rarebit", scenario="clean", p=probabilities,
                                       cal=s["calibration"], classes=model.classes)


def matches_scored_run(model: Model, sample: Sample, frame: pd.DataFrame) -> pd.Series:
    """How many cells get the scored run's call and release decision (stored in the sample)."""
    c = sample.cells
    same_call = frame.prediction.to_numpy() == c[f"{model.run}_rarebit_prediction"].to_numpy()
    same_release = ((frame.released_label.to_numpy() == c[f"{model.run}_rarebit_released_label"].to_numpy())
                    & (frame.resolution.to_numpy() == c[f"{model.run}_rarebit_resolution"].to_numpy()))
    return pd.Series({"cells": len(c), "same call": int(same_call.sum()),
                      "same release decision": int(same_release.sum())})


# the release step's resolution codes, in words
RELEASE_WORDS = {"broad_identity": "type", "parent_only": "parent group", "review_required": "review"}


def release_outcomes(frame: pd.DataFrame) -> pd.Series:
    """How the release step treated the cells, and how often the calls it released as types are correct."""
    typed = frame.resolution.eq("broad_identity")
    correct = float(np.mean(frame.prediction[typed] == frame.reference_label[typed])) if typed.any() else np.nan
    counts = frame.resolution.value_counts()
    return pd.Series({"released as their type": int(counts.get("broad_identity", 0)),
                      "released as their parent group": int(counts.get("parent_only", 0)),
                      "left for review": int(counts.get("review_required", 0)),
                      "share released as their type": f"{typed.mean():.1%}",
                      "correct among them": "none released" if np.isnan(correct) else f"{correct:.1%}"})


def all_calls(model: Model, sample: Sample, probabilities: np.ndarray) -> dict:
    """Rarebit's calls and the published tools' stored calls for the same run (same folds, same training labels)."""
    out = {"Rarebit": calls(model, probabilities)}
    for tool, key in TOOLS.items():
        out[tool] = sample.cells[f"{model.run}_{key}_prediction"].to_numpy().astype(str)
    return out


def rare_type_scores(sample: Sample, calls_by_method: dict) -> pd.DataFrame:
    """Recall, precision and F1 of each rare type for each method (precision within this capped sample)."""
    truth, rows = sample.truth, []
    for method, pred in calls_by_method.items():
        for t in RARE:
            n_true, n_called = int((truth == t).sum()), int((pred == t).sum())
            hit = int(((pred == t) & (truth == t)).sum())
            recall, precision = hit / n_true, (hit / n_called if n_called else np.nan)
            rows.append(dict(method=method, type=t, recall=recall, precision=precision,
                             f1=2 * recall * precision / (recall + precision) if hit else 0.0))
    return pd.DataFrame(rows)


def rare_type_table(scores_by_labels: dict) -> pd.DataFrame:
    """rare_type_scores of several runs ({labels: scores}) side by side: rows (labels, type), columns (measure,
    method)."""
    table = pd.concat(scores_by_labels, names=["labels", None]).reset_index(level=0)
    wide = table.pivot_table(index=["labels", "type"], columns="method", values=["recall", "precision", "f1"],
                             sort=False)
    methods = list(dict.fromkeys(table.method))
    return wide[[(v, m) for v in ("recall", "precision", "f1") for m in methods]]


def macro_f1(sample: Sample, calls_by_method: dict) -> pd.Series:
    """Macro-F1 over every type present in the sample, per method."""
    present = sorted(set(sample.truth))
    return pd.Series({m: f1_score(sample.truth, pred, labels=present, average="macro", zero_division=0)
                      for m, pred in calls_by_method.items()}, name="macro-F1")


def ranked_calls(model: Model, sample: Sample, frame: pd.DataFrame) -> pd.DataFrame:
    """Per cell: the truth, the call and the runner-up with their calibrated probabilities, the release, and the scored
    run's stored novelty score and 5% flag (stored values: the score comes from the run's two CVAE members, which the
    saved networks do not include)."""
    p = frame[[f"p_{c}" for c in model.classes]].to_numpy()
    order = np.argsort(-p, axis=1)
    r = np.arange(len(p))
    classes = np.asarray(model.classes)
    return pd.DataFrame(dict(cell=sample.cells.cell_barcode, true=sample.truth, call=classes[order[:, 0]],
                             p_call=p[r, order[:, 0]].round(3), runner_up=classes[order[:, 1]],
                             p_runner_up=p[r, order[:, 1]].round(3),
                             released_as=frame.resolution.map(lambda code: RELEASE_WORDS.get(code, code)).to_numpy(),
                             released_label=frame.released_label.to_numpy(),
                             stored_novelty=sample.cells[f"{model.run}_rarebit_novelty_score"].round(3).to_numpy(),
                             stored_novelty_flag=sample.cells[f"{model.run}_rarebit_novelty_flag_5pct"].to_numpy()))


def confident_rare_calls(ranked: pd.DataFrame, per_type: int = 2) -> pd.DataFrame:
    """Where the model works: its most confident correct calls of each rare type."""
    good = ranked[ranked.true.isin(RARE) & (ranked.call == ranked.true)]
    return good.sort_values("p_call", ascending=False).groupby("true", sort=False).head(per_type).reset_index(drop=True)


def rare_type_errors(ranked: pd.DataFrame) -> pd.DataFrame:
    """Where the model fails: rare cells called something else (missed) and other cells called a rare type."""
    missed = ranked[ranked.true.isin(RARE) & (ranked.call != ranked.true)].assign(error="missed")
    false = ranked[ranked.call.isin(RARE) & (ranked.call != ranked.true)].assign(error="false call")
    return pd.concat([missed, false]).reset_index(drop=True)


def changed_calls(sample: Sample, clean: np.ndarray, noisy: np.ndarray, top: int = 4) -> pd.Series:
    """What changes when 20% of the training labels are wrong: how many calls, and the most frequent changes."""
    changed = clean != noisy
    rare = np.isin(sample.truth, RARE)
    counts = pd.Series(list(zip(clean[changed], noisy[changed]))).value_counts()
    # equal counts in alphabetical order, so the list does not depend on the pandas version
    moves = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]
    return pd.Series({"cells whose call changes": f"{changed.sum():,} of {len(changed):,} ({changed.mean():.1%})",
                      "rare-type cells whose call changes": f"{int((changed & rare).sum())} of {int(rare.sum())}",
                      "most frequent changes": "; ".join(f"{a} -> {b} ({n})" for (a, b), n in moves)})
