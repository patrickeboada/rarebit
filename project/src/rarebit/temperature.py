"""Probability checks, donor-class weights, and temperature scaling: one temperature per fold and method,
chosen on a grid by donor-class-weighted log loss."""

from __future__ import annotations
from typing import Any, Mapping, Sequence

from rarebit.provenance import stable_hash


SCHEMA_VERSION = "rarebit.stacked_cvae_v2.v1"


class StackedCvaeV2Error(ValueError):
    """Raised on invalid probabilities or misaligned inputs."""


def normalize_probabilities(values: Any, *, name: str = "probabilities") -> Any:
    import numpy as np

    probability = np.asarray(values, dtype=float)
    if probability.ndim != 2 or not len(probability) or probability.shape[1] < 2:
        raise StackedCvaeV2Error(f"{name} must be a nonempty cells-by-class matrix.")
    if not np.isfinite(probability).all() or (probability < 0.0).any():
        raise StackedCvaeV2Error(f"{name} contains invalid probability values.")
    totals = probability.sum(axis=1)
    if (totals <= 0.0).any():
        raise StackedCvaeV2Error(f"{name} contains a zero-mass row.")
    return probability / totals[:, None]


def clip_normalize(values: Any, floor: float) -> Any:
    """Probabilities raised to at least floor, then each row rescaled to sum to 1."""
    import numpy as np

    p = np.clip(np.asarray(values, float), floor, None)
    return p / p.sum(1, keepdims=True)


def donor_class_weights(
    truth: Sequence[int],
    donors: Sequence[str],
    *,
    eligible_groups: set[tuple[str, int]] | None = None,
) -> Any:
    """Equalize donors, then represented classes, then cells within each group."""

    import numpy as np

    labels = np.asarray(truth, dtype=int)
    donor = np.asarray(list(map(str, donors)), dtype=object)
    if len(labels) != len(donor) or not len(labels):
        raise StackedCvaeV2Error("Truth and donor arrays are unaligned.")
    result = np.zeros(len(labels), dtype=float)
    donor_names = sorted(set(donor.tolist()))
    for donor_name in donor_names:
        donor_mask = donor == donor_name
        represented = sorted(set(labels[donor_mask].tolist()))
        if eligible_groups is not None:
            represented = [
                label for label in represented if (donor_name, int(label)) in eligible_groups
            ]
        if not represented:
            continue
        for label in represented:
            mask = donor_mask & (labels == label)
            result[mask] = 1.0 / (
                len(donor_names) * len(represented) * max(int(mask.sum()), 1)
            )
    total = float(result.sum())
    if total <= 0.0:
        raise StackedCvaeV2Error("No donor-class group passed the support contract.")
    return result / total


def fit_temperature_scaling(
    probabilities: Any,
    truth: Sequence[int],
    donors: Sequence[str],
    *,
    minimum_temperature: float = 0.25,
    maximum_temperature: float = 4.0,
    grid_size: int = 121,
) -> dict[str, Any]:
    """One temperature (grid search) minimizing donor-class-weighted log loss on the calibration cells."""

    import numpy as np

    probability = normalize_probabilities(probabilities)
    labels = np.asarray(truth, dtype=int)
    donor = np.asarray(list(map(str, donors)), dtype=object)
    if probability.shape[0] != len(labels) or len(donor) != len(labels):
        raise StackedCvaeV2Error("Temperature calibration arrays are unaligned.")
    if not 0.0 < minimum_temperature < maximum_temperature or grid_size < 3:
        raise StackedCvaeV2Error("Temperature search controls are invalid.")
    weights = donor_class_weights(labels, donor)
    logits = np.log(np.clip(probability, 1.0e-12, 1.0))
    rows = []
    for temperature in np.exp(
        np.linspace(np.log(minimum_temperature), np.log(maximum_temperature), grid_size)
    ):
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        normalized = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        loss = float(
            np.sum(weights * -normalized[np.arange(len(labels)), labels])
        )
        rows.append({"temperature": float(temperature), "balanced_log_loss": loss})
    selected = min(rows, key=lambda row: (row["balanced_log_loss"], row["temperature"]))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "method": "donor_class_balanced_scalar_temperature",
        "temperature": selected["temperature"],
        "balanced_log_loss": selected["balanced_log_loss"],
        "calibration_donors": sorted(set(donor.tolist())),
        "outer_test_labels_used": False,
        "search": rows,
    }
    payload["fit_hash"] = stable_hash(payload)
    return payload


def apply_temperature_scaling(probabilities: Any, fitted: Mapping[str, Any]) -> Any:
    import numpy as np

    probability = normalize_probabilities(probabilities)
    temperature = float(fitted["temperature"])
    if temperature <= 0.0:
        raise StackedCvaeV2Error("Frozen temperature is invalid.")
    logits = np.log(np.clip(probability, 1.0e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)
