"""Kept so that old imports and saved models keep working: the code is now in rarebit.thresholds,
rarebit.diagnostics, rarebit.stacking, rarebit.genes and rarebit.provenance."""

from rarebit.diagnostics import (  # noqa: F401
    latent_typicality_apply,
    latent_typicality_fit,
)
from rarebit.genes import (  # noqa: F401
    select_gene_panel,
)
from rarebit.provenance import (  # noqa: F401
    audit_fit_genealogy,
    fit_record,
    stable_hash,
)
from rarebit.stacking import (  # noqa: F401
    global_convex_fit,
)
from rarebit.temperature import (  # noqa: F401
    donor_class_weights,
    normalize_probabilities,
)
from rarebit.thresholds import (  # noqa: F401
    SCHEMA,
    THRESHOLD_GRID,
    empirical_core_apply,
    empirical_core_fit,
    empirical_screen_apply,
    empirical_screen_fit,
    threshold_donor_counts,
    weighted_quantile,
)
