"""Member configurations and the supervised encoder comparator."""

from __future__ import annotations
import dataclasses
import torch
from rarebit.nb_cvae import GeneralizedCvaeConfig
from rarebit.count_cvae import PureCvaeConfig


def configurations(families, args, seed):
    """Each family's configuration from the run's options and one seed."""
    base = GeneralizedCvaeConfig(
        seed=seed,
        n_top_genes=args.gene_budget,
        hidden_dim=256,
        identity_dim=16,
        state_dim=8,
        n_layers=2,
        n_prototypes=3,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=7,
        supervision_mode="pseudo",
        prior_distribution="lowrank_gaussian",
        use_shrinkage=True,
        shrinkage_strength=0.1,
        identity_kl_weight=0.05,
        state_kl_weight=0.02,
        use_top_checkpoint_average=True,
        nonanchor_prior_objective="legacy_expected_log_density",
    )
    result = {f: base for f in families}
    if "former" in result:
        result["former"] = PureCvaeConfig(
            seed=seed,
            n_top_genes=args.gene_budget,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
        )
    if "corrected" in result:
        result["corrected"] = dataclasses.replace(
            base,
            nonanchor_prior_objective="joint_variational",
            decoder_class_coupling="stop_gradient",
            factorization_mode="parent_conditional_covariance",
        )
    if "partial" in result:
        result["partial"] = dataclasses.replace(
            base,
            supervision_mode="partial_elbo",
            nonanchor_prior_objective="joint_variational",
            decoder_class_coupling="stop_gradient",
            factorization_mode="parent_conditional_covariance",
        )
    if "prior_only" in result:
        result["prior_only"] = dataclasses.replace(
            base, nonanchor_prior_objective="joint_variational"
        )
    if "coupling_only" in result:
        result["coupling_only"] = dataclasses.replace(
            base, decoder_class_coupling="stop_gradient"
        )
    if "factorization_only" in result:
        result["factorization_only"] = dataclasses.replace(
            base, factorization_mode="parent_conditional_covariance"
        )
    return result


class SupervisedEncoder(torch.nn.Module):
    def __init__(self, n_genes, n_classes, config):
        super().__init__()
        self.config = config
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(n_genes, 256),
            torch.nn.LayerNorm(256),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 256),
            torch.nn.LayerNorm(256),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.1),
        )
        self.head = torch.nn.Linear(256, n_classes)

    def forward(self, counts, *, sample=False):
        normalized = torch.log1p(
            counts / counts.sum(dim=1, keepdim=True).clamp_min(1) * 1e4
        )
        z = self.encoder(normalized)
        logits = self.head(z)
        return dict(
            class_logits=logits,
            identity_mean=z[:, :16],
            state_mean=z[:, 16:24],
            embedding=z,
        )
