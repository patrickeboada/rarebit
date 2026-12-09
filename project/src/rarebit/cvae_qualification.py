"""Kept so that old imports and saved models keep working: the code is now in rarebit.thresholds,
rarebit.diagnostics, rarebit.stress and rarebit.provenance."""

from rarebit.diagnostics import (  # noqa: F401
    depth_aware_novelty_apply,
    depth_aware_novelty_fit,
    marker_program_scores,
    marker_review_fit,
    unrepresented_marker_score,
)
from rarebit.provenance import (  # noqa: F401
    source_dependency_hashes,
)
from rarebit.stress import (  # noqa: F401
    donor_equal_profile,
    perturb_counts,
)
from rarebit.temperature import (  # noqa: F401
    donor_class_weights,
    normalize_probabilities,
)
from rarebit.thresholds import (  # noqa: F401
    hierarchical_release,
    parent_probabilities,
    weighted_quantile,
)
