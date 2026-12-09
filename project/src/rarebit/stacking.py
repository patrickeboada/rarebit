"""The two-member stack: one weight blending cvae_hvg (former) with another member, chosen by donor-and-class-
weighted log loss, and its application per class."""

from __future__ import annotations
import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from rarebit.provenance import stable_hash
from rarebit.temperature import donor_class_weights, normalize_probabilities


def global_convex_fit(former, new, labels, donors, classes, cell_ids, *, equal_donors=True):
    """One stack weight (on new), chosen on a grid by donor-and-class-weighted log loss."""
    a = normalize_probabilities(former)
    b = normalize_probabilities(new)
    y = np.asarray(labels, int)
    d = np.asarray(donors, str)
    if a.shape != b.shape or a.shape != (len(y), len(classes)):
        raise ValueError('Global stack arrays are unaligned.')
    if equal_donors:
        w = donor_class_weights(y, d)
    else:
        _, codes = np.unique(np.asarray([f'{dn}:{c}' for dn, c in zip(d, y)]), return_inverse=True)
        w = 1 / np.bincount(codes)[codes]
        w /= w.sum()
    row = np.arange(len(y))
    grid = np.linspace(0, 1, 41)
    loss = [float(np.sum(w * -np.log(np.clip(alpha * b[row, y] + (1 - alpha) * a[row, y], 1e-8, 1))))
            for alpha in grid]
    chosen = min(range(len(grid)), key=lambda i: (loss[i], abs(grid[i] - .5)))
    alpha = float(grid[chosen])
    return dict(classes=list(classes), global_alpha_new=alpha, class_alpha_new={c: alpha for c in classes},
                class_support={c: int((y == i).sum()) for i, c in enumerate(classes)},
                calibration_donors=sorted(set(d)),
                calibration_index_hash=hashlib.sha256('\n'.join(cell_ids).encode()).hexdigest(),
                config=dict(probability_floor=1e-8), fit_hash=stable_hash(dict(grid=grid.tolist(), loss=loss)),
                realized_pooling_scope='global_convex_probability_stack',
                score_contract='equal_donor_then_class' if equal_donors else 'equal_represented_donor_class_groups',
                grid=[dict(alpha=float(a), loss=float(v)) for a, v in zip(grid, loss)])


SCHEMA_VERSION = "rarebit.calibrated_cvae_stack.v2"


class CvaeStackError(ValueError):
    """Raised on invalid stack inputs or weights."""


@dataclass(frozen=True)
class CvaeStackConfig:
    alpha_grid_size: int = 41
    shrinkage_strength: float = 0.25
    minimum_class_support: int = 12
    coordinate_rounds: int = 3
    probability_floor: float = 1.0e-8

    def validate(self) -> None:
        if self.alpha_grid_size < 3 or self.coordinate_rounds < 1:
            raise CvaeStackError("Stack grid and coordinate rounds are invalid.")
        if self.minimum_class_support < 1 or self.shrinkage_strength < 0.0:
            raise CvaeStackError("Stack support and shrinkage settings are invalid.")
        if not 0.0 < self.probability_floor < 0.01:
            raise CvaeStackError("Stack probability floor is invalid.")


@dataclass(frozen=True)
class FittedCvaeStack:
    classes: tuple[str, ...]
    global_alpha_new: float
    class_alpha_new: tuple[float, ...]
    class_support: tuple[int, ...]
    calibration_donors: tuple[str, ...]
    calibration_index_hash: str
    config: CvaeStackConfig

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "classes": list(self.classes),
            "global_alpha_new": self.global_alpha_new,
            "class_alpha_new": dict(zip(self.classes, self.class_alpha_new)),
            "class_support": dict(zip(self.classes, self.class_support)),
            "calibration_donors": list(self.calibration_donors),
            "calibration_index_hash": self.calibration_index_hash,
            "config": asdict(self.config),
        }


def _validate_probabilities(probability: Any, *, name: str) -> Any:
    import numpy as np

    values = np.asarray(probability, dtype=float)
    if values.ndim != 2 or not len(values) or values.shape[1] < 2:
        raise CvaeStackError(f"{name} must be a nonempty cells-by-class matrix.")
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise CvaeStackError(f"{name} contains invalid probabilities.")
    row_sum = values.sum(axis=1)
    if (row_sum <= 0.0).any():
        raise CvaeStackError(f"{name} contains a zero-probability row.")
    return values / row_sum[:, None]


def apply_cvae_stack(
    former_probability: Any,
    new_probability: Any,
    fitted: FittedCvaeStack | Mapping[str, Any],
) -> Any:
    """Blend two members per class: the class weight times the new member plus the rest times former, floored and
    renormalized."""

    import numpy as np

    former = _validate_probabilities(former_probability, name="former_probability")
    new = _validate_probabilities(new_probability, name="new_probability")
    if former.shape != new.shape:
        raise CvaeStackError("CVAE member probability shapes differ.")
    if isinstance(fitted, FittedCvaeStack):
        alpha = np.asarray(fitted.class_alpha_new, dtype=float)
        floor = fitted.config.probability_floor
    else:
        raw = fitted.get("class_alpha_new")
        frozen_classes = tuple(map(str, fitted.get("classes", ())))
        if isinstance(raw, Mapping):
            if not frozen_classes:
                raise CvaeStackError(
                    "Mapping-valued class weights require an explicit frozen class registry."
                )
            missing = set(frozen_classes) - set(map(str, raw))
            extra = set(map(str, raw)) - set(frozen_classes)
            if missing or extra:
                raise CvaeStackError(
                    f"Frozen class weights and registry differ: missing={sorted(missing)}, "
                    f"extra={sorted(extra)}."
                )
            alpha = np.asarray([raw[label] for label in frozen_classes], dtype=float)
        else:
            alpha = np.asarray(raw, dtype=float)
        floor = float(fitted.get("config", {}).get("probability_floor", 1.0e-8))
    if alpha.shape != (former.shape[1],) or ((alpha < 0.0) | (alpha > 1.0)).any():
        raise CvaeStackError("Frozen class stack weights are invalid.")
    probability = alpha[None] * new + (1.0 - alpha[None]) * former
    probability = np.clip(probability, floor, None)
    return probability / probability.sum(axis=1, keepdims=True)
