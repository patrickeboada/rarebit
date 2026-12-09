"""Kept so that old imports keep working: the code is now in rarebit.count_cvae (the count-native CVAE of cvae_hvg)."""

from rarebit.count_cvae import (  # noqa: F401
    BatchRows,
    GroupDroWeights,
    MultiPrototypeEnergyHead,
    PureCvaeConfig,
    PureCvaeError,
    PureCvaeIdentityModel,
    cross_covariance_penalty,
    gaussian_kl,
    group_positions,
    hierarchical_supervised_contrastive_loss,
    mixture_prior_nll,
    negative_binomial_nll,
    perturb_counts,
    prototype_separation_penalty,
    pure_batch_rows,
    pure_cvae_loss,
    select_train_only_genes,
    set_deterministic_seed,
    stable_json_hash,
    symmetric_kl,
)
