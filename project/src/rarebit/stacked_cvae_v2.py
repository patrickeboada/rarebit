"""Kept so that old imports and saved models keep working: the code is now in rarebit.temperature
(stable_hash: rarebit.provenance)."""

from rarebit.provenance import (  # noqa: F401
    stable_hash,
)
from rarebit.temperature import (  # noqa: F401
    SCHEMA_VERSION,
    StackedCvaeV2Error,
    apply_temperature_scaling,
    clip_normalize,
    donor_class_weights,
    fit_temperature_scaling,
    normalize_probabilities,
)
