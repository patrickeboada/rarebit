"""The CVAE of cvae_hvg (the former member), trained on raw counts.

The call is the argmax of a class head with several prototypes per class.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

from rarebit.provenance import stable_hash as stable_json_hash  # SHA-256 of canonical JSON


class PureCvaeError(ValueError):
    """Raised on invalid CVAE settings or inputs."""


@dataclass(frozen=True)
class PureCvaeConfig:
    seed: int = 2718
    n_top_genes: int = 2000
    identity_dim: int = 16
    state_dim: int = 8
    hidden_dim: int = 256
    n_layers: int = 2
    n_prototypes: int = 3
    dropout_rate: float = 0.10
    batch_size: int = 1024
    max_epochs: int = 30
    patience: int = 7
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    warmup_epochs: int = 5
    kl_weight: float = 0.10
    state_kl_weight: float = 0.05
    hierarchy_weight: float = 0.20
    transition_weight: float = 0.35
    factorization_weight: float = 0.05
    contrastive_weight: float = 0.05
    consistency_weight: float = 0.10
    prototype_separation_weight: float = 0.01
    group_dro_eta: float = 0.05  # recorded only
    group_dro_smoothing: float = 0.05  # recorded only
    min_group_size: int = 12  # recorded only
    thinning_keep_probability: float = 0.80
    gene_dropout_probability: float = 0.05
    confidence_threshold: float = 0.70  # recorded only
    margin_threshold: float = 0.15  # recorded only
    entropy_threshold: float = 0.65  # recorded only
    calibration_donors: int = 2  # recorded only
    disputed_policy: str = "transition"  # recorded only
    use_noise_transition: bool = True
    use_factorized_latent: bool = True
    use_mixture_prior: bool = True
    use_energy_head: bool = True
    use_hierarchy: bool = True
    use_group_dro: bool = True
    retain_unsupported_supervision: bool = False
    use_robust_views: bool = True
    head_lr_multiplier: float = 1.0  # learning-rate multiplier for the class-density head

    def validate(self) -> None:
        if not (math.isfinite(self.head_lr_multiplier) and self.head_lr_multiplier > 0.0):
            raise PureCvaeError("head_lr_multiplier must be finite and positive.")
        weights = [f.name for f in fields(self) if f.name.endswith("_weight")]
        bad = [name for name in weights if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 0.0)]
        if bad:
            raise PureCvaeError(f"{', '.join(bad)} must be finite and at least 0.")
        integer_positive = (
            self.n_top_genes,
            self.identity_dim,
            self.state_dim,
            self.hidden_dim,
            self.n_layers,
            self.n_prototypes,
            self.batch_size,
            self.max_epochs,
            self.patience,
            self.calibration_donors,
        )
        if any(value < 1 for value in integer_positive):
            raise PureCvaeError("All model dimensions, counts, and epochs must be positive.")
        if self.identity_dim < 2 or self.state_dim < 2 or self.n_top_genes < 100:
            raise PureCvaeError("Latent dimensions must be >=2 and n_top_genes >=100.")
        probabilities = (
            self.dropout_rate,
            self.group_dro_smoothing,
            self.gene_dropout_probability,
            self.confidence_threshold,
            self.margin_threshold,
            self.entropy_threshold,
        )
        if any(not 0.0 <= value < 1.0 for value in probabilities):
            raise PureCvaeError("Probability-like configuration values must be in [0, 1).")
        if not 0.0 < self.thinning_keep_probability <= 1.0:
            raise PureCvaeError("thinning_keep_probability must be in (0, 1].")
        if self.disputed_policy not in {"transition", "unlabeled"}:
            raise PureCvaeError("disputed_policy must be 'transition' or 'unlabeled'.")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0 or self.group_dro_eta < 0.0:
            raise PureCvaeError("Optimization rates are invalid.")


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def select_train_only_genes(counts: Any, train_indices: Sequence[int], n_top_genes: int) -> Any:
    """The n_top_genes most overdispersed genes (variance over mean) among the training cells."""

    import numpy as np

    train = counts[train_indices]
    mean = np.asarray(train.mean(axis=0)).reshape(-1)
    squared = (np.asarray(train.multiply(train).mean(axis=0)).reshape(-1) if hasattr(train, "multiply")
               else (train * train).mean(0))
    variance = np.maximum(squared - mean * mean, 0.0)
    score = variance / np.maximum(mean, 1.0e-3)
    score[mean <= 0.01] = -np.inf
    n_select = min(int(n_top_genes), int(score.size))
    selected = np.argpartition(score, -n_select)[-n_select:]
    return selected[np.argsort(score[selected])[::-1]]


# torch is optional at import time; without it only the gene selection above is available
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - exercised only in dependency-poor environments
    torch = None
    nn = object  # type: ignore[assignment]
    F = None


if torch is not None:

    class BatchRows:
        """Positions of cell subsets within one training batch, found from host copies of the masks and uploaded in one
        non-blocking copy: unlike boolean-mask indexing, they never make the GPU wait, and give the same values and
        gradients."""

        def __init__(self, device: Any, positions: Mapping[str, Any],
                     splits: Mapping[str, Sequence[int]] | None = None) -> None:
            """positions: host index arrays by name. splits: for a name, the sizes of the consecutive pieces its
            positions fall into (see pieces)."""
            import numpy as np

            arrays = {name: np.asarray(value, dtype=np.int64).reshape(-1) for name, value in positions.items()}
            self.count = {name: len(value) for name, value in arrays.items()}
            self.splits = {name: list(sizes) for name, sizes in (splits or {}).items()}
            self.rows: dict[str, Any] = {}
            if arrays:
                flat = torch.from_numpy(np.concatenate(list(arrays.values())))
                if torch.device(device).type == "cuda":
                    flat = flat.pin_memory().to(device, non_blocking=True)
                else:
                    flat = flat.to(device)
                self.rows = dict(zip(arrays, torch.split(flat, list(self.count.values()))))

        def __getitem__(self, name: str) -> Any:
            return self.rows[name]

        def pieces(self, name: str) -> list[Any]:
            """The positions under name in their consecutive pieces (for example one per group)."""
            sizes = self.splits.get(name, [])
            return list(torch.split(self.rows[name], sizes)) if sizes else []


    def group_positions(groups: Any, supported: Any, n_groups: int) -> tuple[dict[str, Any], list[int]]:
        """Host positions for GroupDroWeights.objective: the groups present among the supported cells (increasing),
        their cells (group by group, each in batch order, as the group masks select them), the cells of unsupported
        groups, and the size of each present group."""
        import numpy as np

        groups = np.asarray(groups, dtype=np.int64)
        supported = np.asarray(supported, dtype=bool)
        member = np.flatnonzero(supported & (groups >= 0) & (groups < n_groups))
        member = member[np.argsort(groups[member], kind="stable")]
        sizes = np.bincount(groups[member], minlength=n_groups)
        present = np.flatnonzero(sizes)
        positions = {"dro_present": present, "dro_rows": member, "unsupported": np.flatnonzero(~supported)}
        return positions, sizes[present].tolist()


    class MultiPrototypeEnergyHead(nn.Module):
        def __init__(self, n_classes: int, n_prototypes: int, latent_dim: int) -> None:
            super().__init__()
            self.prototypes = nn.Parameter(torch.randn(n_classes, n_prototypes, latent_dim) * 0.05)
            self.log_scale = nn.Parameter(torch.zeros(n_classes, n_prototypes, latent_dim))
            self.mixture_logits = nn.Parameter(torch.zeros(n_classes, n_prototypes))
            self.temperature_raw = nn.Parameter(torch.tensor(0.0))

        def component_log_prob(self, z: Any) -> Any:
            difference = z[:, None, None, :] - self.prototypes[None, :, :, :]
            log_scale = self.log_scale.clamp(-4.0, 3.0)
            mahalanobis = (difference.square() * torch.exp(-2.0 * log_scale)[None]).sum(-1)
            normalizer = 2.0 * log_scale.sum(-1) + z.shape[-1] * math.log(2.0 * math.pi)
            return -0.5 * (mahalanobis + normalizer[None])

        def forward(self, z: Any) -> Any:
            mixture = F.log_softmax(self.mixture_logits, dim=-1)
            energies = torch.logsumexp(self.component_log_prob(z) + mixture[None], dim=-1)
            temperature = F.softplus(self.temperature_raw) + 0.25
            return energies / temperature


    class PureCvaeIdentityModel(nn.Module):
        def __init__(self, n_genes: int, config: PureCvaeConfig = PureCvaeConfig(), *,
                     classes: Sequence[str],
                     parent_by_class: Mapping[str, str] | None = None) -> None:
            super().__init__()
            config.validate()
            self.config = config
            self.classes = tuple(map(str, classes))
            if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
                raise PureCvaeError("The model requires an unambiguous class registry.")
            mapping = parent_by_class
            if mapping is None or set(mapping) != set(self.classes):
                raise PureCvaeError("A complete parent mapping is required for a custom registry.")
            self.parents = tuple(sorted({str(mapping[c]) for c in self.classes}))
            layers: list[Any] = []
            input_dim = n_genes
            for _ in range(config.n_layers):
                layers.extend(
                    [
                        nn.Linear(input_dim, config.hidden_dim),
                        nn.LayerNorm(config.hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(config.dropout_rate),
                    ]
                )
                input_dim = config.hidden_dim
            self.encoder = nn.Sequential(*layers)
            self.identity_mean = nn.Linear(config.hidden_dim, config.identity_dim)
            self.identity_logvar = nn.Linear(config.hidden_dim, config.identity_dim)
            state_dim = config.state_dim if config.use_factorized_latent else 0
            self.state_mean = nn.Linear(config.hidden_dim, max(state_dim, 1))
            self.state_logvar = nn.Linear(config.hidden_dim, max(state_dim, 1))
            decoder_input = config.identity_dim + state_dim
            self.decoder = nn.Sequential(
                nn.Linear(decoder_input, config.hidden_dim),
                nn.SiLU(),
                nn.Linear(config.hidden_dim, n_genes),
            )
            self.log_dispersion = nn.Parameter(torch.zeros(n_genes))
            self.energy_head = MultiPrototypeEnergyHead(
                len(self.classes), config.n_prototypes if config.use_energy_head else 1, config.identity_dim
            )
            transition_initial = torch.full((len(self.classes), len(self.classes)), -4.0)
            transition_initial.fill_diagonal_(4.0)
            self.transition_logits = nn.Parameter(transition_initial)
            parent_index = [self.parents.index(str(mapping[label])) for label in self.classes]
            self.register_buffer("parent_index", torch.tensor(parent_index, dtype=torch.long))
            # the classes of each parent, as column positions (not saved with the model): indexing with positions
            # instead of a mask keeps the GPU from waiting on a read-back
            self.parent_of_class = tuple(parent_index)
            members = [[c for c, p in enumerate(parent_index) if p == parent] for parent in range(len(self.parents))]
            self.parent_member_sizes = [len(m) for m in members]
            self.register_buffer("parent_members", torch.tensor(sum(members, []), dtype=torch.long), persistent=False)

        @staticmethod
        def normalize_counts(counts: Any) -> Any:
            library = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
            return torch.log1p(counts / library * 1.0e4)

        @staticmethod
        def reparameterize(mean: Any, logvar: Any, sample: bool) -> Any:
            if not sample:
                return mean
            return mean + torch.randn_like(mean) * torch.exp(0.5 * logvar.clamp(-12.0, 8.0))

        def encode(self, counts: Any, *, sample: bool = True) -> dict[str, Any]:
            hidden = self.encoder(self.normalize_counts(counts))
            identity_mean = self.identity_mean(hidden)
            identity_logvar = self.identity_logvar(hidden).clamp(-12.0, 8.0)
            if self.config.use_factorized_latent:
                state_mean = self.state_mean(hidden)
                state_logvar = self.state_logvar(hidden).clamp(-12.0, 8.0)
                state = self.reparameterize(state_mean, state_logvar, sample)
            else:
                state_mean = counts.new_zeros((counts.shape[0], 0))
                state_logvar = counts.new_zeros((counts.shape[0], 0))
                state = state_mean
            identity = self.reparameterize(identity_mean, identity_logvar, sample)
            return {
                "identity": identity,
                "identity_mean": identity_mean,
                "identity_logvar": identity_logvar,
                "state": state,
                "state_mean": state_mean,
                "state_logvar": state_logvar,
            }

        def class_logits(self, identity: Any) -> Any:
            return self.energy_head(identity)

        def parent_log_probabilities(self, class_logits: Any) -> Any:
            class_log_probs = F.log_softmax(class_logits, dim=-1)
            parents = []
            for members in torch.split(self.parent_members, self.parent_member_sizes):
                parents.append(torch.logsumexp(class_log_probs[:, members], dim=-1))
            return torch.stack(parents, dim=-1)

        def transition_matrix(self) -> Any:
            return F.softmax(self.transition_logits, dim=-1)

        def forward(self, counts: Any, *, sample: bool = True) -> dict[str, Any]:
            encoded = self.encode(counts, sample=sample)
            latent = torch.cat([encoded["identity"], encoded["state"]], dim=-1)
            scale = F.softmax(self.decoder(latent), dim=-1)
            library = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = scale * library
            logits = self.class_logits(encoded["identity"])
            return {
                **encoded,
                "mean": mean,
                "dispersion": F.softplus(self.log_dispersion) + 1.0e-4,
                "class_logits": logits,
                "parent_log_probs": self.parent_log_probabilities(logits),
                "transition": self.transition_matrix(),
            }


    def negative_binomial_nll(counts: Any, mean: Any, dispersion: Any) -> Any:
        theta = dispersion[None].clamp_min(1.0e-4)
        mu = mean.clamp_min(1.0e-6)
        log_probability = (
            torch.lgamma(counts + theta)
            - torch.lgamma(theta)
            - torch.lgamma(counts + 1.0)
            + theta * (torch.log(theta) - torch.log(theta + mu))
            + counts * (torch.log(mu) - torch.log(theta + mu))
        )
        return -log_probability.sum(dim=-1)


    def gaussian_kl(mean: Any, logvar: Any) -> Any:
        if mean.shape[1] == 0:
            return mean.new_zeros(mean.shape[0])
        return -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).sum(dim=-1)


    def mixture_prior_nll(model: Any, identity: Any, labels: Any) -> Any:
        component = model.energy_head.component_log_prob(identity)
        mixture = F.log_softmax(model.energy_head.mixture_logits, dim=-1)
        selected = component[torch.arange(len(labels), device=labels.device), labels]
        selected_mixture = mixture[labels]
        return -torch.logsumexp(selected + selected_mixture, dim=-1)


    def cross_covariance_penalty(identity: Any, state: Any) -> Any:
        if state.shape[1] == 0 or identity.shape[0] < 2:
            return identity.new_tensor(0.0)
        left = identity - identity.mean(dim=0, keepdim=True)
        right = state - state.mean(dim=0, keepdim=True)
        covariance = left.T @ right / max(identity.shape[0] - 1, 1)
        return covariance.square().mean()


    def hierarchical_supervised_contrastive_loss(
        identity: Any,
        labels: Any,
        parent_index: Any,
        temperature: float = 0.15,
        same_parent_weight: float = 0.25,
        *,
        valid_rows: Any | None = None,
    ) -> Any:
        """valid_rows: positions of the cells with a partner (another cell of the same class, or of another class with
        the same parent), found on the host; without them they are found on the device (one read-back)."""
        if identity.shape[0] < 3:
            return identity.new_zeros(())
        normalized = F.normalize(identity, dim=-1)
        similarity = normalized @ normalized.T / temperature
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        same_class = labels[:, None].eq(labels[None]) & ~eye
        cell_parents = parent_index[labels]
        same_parent = cell_parents[:, None].eq(cell_parents[None]) & ~same_class & ~eye
        positive_weight = same_class.float() + same_parent_weight * same_parent.float()
        logits_masked = similarity.masked_fill(eye, -torch.inf)
        log_prob = similarity - torch.logsumexp(logits_masked, dim=1, keepdim=True)
        if valid_rows is None:
            valid_rows = torch.nonzero(positive_weight.sum(dim=1) > 0).squeeze(1)
        if not len(valid_rows):
            return identity.new_zeros(())
        weighted = (log_prob.masked_fill(eye, 0.0) * positive_weight).sum(dim=1)
        return -(weighted[valid_rows] / positive_weight.sum(dim=1)[valid_rows]).mean()


    def symmetric_kl(logits_a: Any, logits_b: Any) -> Any:
        log_a, log_b = F.log_softmax(logits_a, -1), F.log_softmax(logits_b, -1)
        a, b = log_a.exp(), log_b.exp()
        return 0.5 * ((a * (log_a - log_b)).sum(-1) + (b * (log_b - log_a)).sum(-1))


    def prototype_separation_penalty(head: Any, minimum_distance: float = 1.0) -> Any:
        flat = head.prototypes.reshape(-1, head.prototypes.shape[-1])
        if flat.shape[0] < 2:
            return flat.new_tensor(0.0)
        distances = torch.pdist(flat)
        return F.relu(minimum_distance - distances).square().mean()


    class GroupDroWeights:
        """Group DRO: groups with higher loss get more weight (smoothed exponentiated gradient)."""

        def __init__(self, n_groups: int, *, eta: float, smoothing: float, device: Any) -> None:
            self.eta = eta
            self.smoothing = smoothing
            self.weights = torch.full((n_groups,), 1.0 / n_groups, device=device)

        def objective(self, losses: Any, group_ids: Any, supported: Any, *, retain_unsupported: bool = False,
                      rows: BatchRows | None = None) -> Any:
            """rows: the batch's groups and cells found on the host (see pure_batch_rows); without them group_ids and
            supported are read back once."""
            if rows is None:
                positions, sizes = group_positions(group_ids.cpu().numpy(), supported.cpu().numpy(), len(self.weights))
                rows = BatchRows(losses.device, positions, splits={"dro_rows": sizes})
            # each supported group's mean loss, groups in increasing order
            group_losses = [losses[cells].mean() for cells in rows.pieces("dro_rows")]
            if not group_losses:
                return losses.mean()
            indices = rows["dro_present"]
            values = torch.stack(group_losses)
            with torch.no_grad():
                self.weights[indices] *= torch.exp(self.eta * values.detach().clamp(max=20.0))
                self.weights = self.weights / self.weights.sum().clamp_min(1.0e-12)
                self.weights = (1.0 - self.smoothing) * self.weights + self.smoothing / len(self.weights)
            local = self.weights[indices]
            robust = (local / local.sum().clamp_min(1.0e-12) * values).sum()
            if retain_unsupported and rows.count["unsupported"]:
                # groups with too few cells keep the ordinary loss instead of a noisy group weight
                return robust * supported.float().mean() + losses[rows["unsupported"]].sum() / len(losses)
            return robust


    def perturb_counts(counts: Any, config: PureCvaeConfig) -> Any:
        thinned = torch.binomial(counts, torch.full_like(counts, config.thinning_keep_probability))
        if config.gene_dropout_probability > 0.0:
            keep = torch.rand_like(thinned) >= config.gene_dropout_probability
            thinned = thinned * keep
        empty = thinned.sum(dim=1) == 0
        # cells thinned to nothing keep their counts
        return torch.where(empty[:, None], counts, thinned)


    def pure_batch_rows(model: Any, host: Mapping[str, Any], n_groups: int, device: Any) -> BatchRows:
        """The cell subsets pure_cvae_loss selects, from host copies of the batch's labels, anchor mask, donor-class
        groups and supported-group mask: anchors, the groups and cells for Group DRO, and the cells with a contrastive
        partner (another cell of the same class, or of another class with the same parent)."""
        import numpy as np

        labels = np.asarray(host["labels"], dtype=np.int64)
        positions, sizes = group_positions(host["groups"], host["supported"], n_groups)
        parent = np.asarray(model.parent_of_class, dtype=np.int64)[labels]
        class_count = np.bincount(labels, minlength=len(model.classes))
        parent_count = np.bincount(parent, minlength=len(model.parents))
        positions["anchor"] = np.flatnonzero(np.asarray(host["anchor"], dtype=bool))
        positions["valid"] = np.flatnonzero((class_count[labels] > 1) | (parent_count[parent] > class_count[labels]))
        return BatchRows(device, positions, splits={"dro_rows": sizes})


    def pure_cvae_loss(
        model: Any,
        counts: Any,
        labels: Any,
        anchor_mask: Any,
        group_ids: Any,
        supported_group_mask: Any,
        dro: Any,
        *,
        epoch: int,
        anchor_weight: Any | None = None,
        host: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Training loss of cvae_hvg (former), and its parts as detached 0-dim tensors (reading one waits for the GPU).

        host: numpy copies of labels, anchor_mask, group_ids and supported_group_mask for this batch (keys labels,
        anchor, groups, supported). The training loop passes them, so the cell subsets the loss selects are found on the
        host and the GPU never waits; without them the four tensors are read back once.
        """
        config = model.config
        if host is None:
            host = dict(labels=labels.cpu().numpy(), anchor=anchor_mask.cpu().numpy(), groups=group_ids.cpu().numpy(),
                        supported=supported_group_mask.cpu().numpy())
        rows = pure_batch_rows(model, host, len(dro.weights) if dro is not None else 0, counts.device)
        output = model(counts, sample=True)
        reconstruction = negative_binomial_nll(counts, output["mean"], output["dispersion"]) / counts.shape[1]
        clean_ce = F.cross_entropy(output["class_logits"], labels, reduction="none")
        if config.use_noise_transition:
            clean_probability = F.softmax(output["class_logits"], dim=-1)
            observed_probability = clean_probability @ output["transition"]
            noisy_nll = -torch.log(
                observed_probability[torch.arange(len(labels), device=labels.device), labels].clamp_min(1.0e-8))
            identity_loss = torch.where(anchor_mask, clean_ce, noisy_nll)
        else:
            identity_loss = clean_ce * anchor_mask.float()
        if anchor_weight is not None and rows.count["anchor"]:
            # anchor_weight per anchor, rescaled to mean 1 in the batch
            scale = anchor_weight / anchor_weight[rows["anchor"]].mean().clamp_min(1.0e-8)
            identity_loss = identity_loss * torch.where(anchor_mask, scale, torch.ones_like(scale))
        if config.use_group_dro:
            supervised = dro.objective(identity_loss, group_ids, supported_group_mask,
                retain_unsupported=config.retain_unsupported_supervision, rows=rows)
        else:
            denominator = anchor_mask.float().sum().clamp_min(1.0)
            supervised = identity_loss.sum() / denominator
        if config.use_mixture_prior:
            identity_prior = mixture_prior_nll(model, output["identity"], labels).mean() / config.identity_dim
        else:
            identity_prior = (gaussian_kl(output["identity_mean"], output["identity_logvar"]).mean()
                              / config.identity_dim)
        state_kl = gaussian_kl(output["state_mean"], output["state_logvar"]).mean() / max(config.state_dim, 1)
        hierarchy = counts.new_zeros(())
        if config.use_hierarchy:
            parent_labels = model.parent_index[labels]
            hierarchy = F.nll_loss(output["parent_log_probs"], parent_labels)
        factorization = (cross_covariance_penalty(output["identity"], output["state"]) if config.use_factorized_latent
                         else counts.new_zeros(()))
        contrastive = counts.new_zeros(())
        consistency = counts.new_zeros(())
        if config.use_robust_views:
            contrastive = hierarchical_supervised_contrastive_loss(
                output["identity"], labels, model.parent_index, valid_rows=rows["valid"]
            )
            perturbed = model(perturb_counts(counts, config), sample=False)
            consistency = symmetric_kl(output["class_logits"], perturbed["class_logits"]).mean()
        transition_regularizer = counts.new_zeros(())
        if config.use_noise_transition:
            identity_matrix = torch.eye(len(model.classes), device=counts.device)
            transition_regularizer = (output["transition"] - identity_matrix).abs().mean()
        separation = prototype_separation_penalty(model.energy_head)
        warmup = min(1.0, (epoch + 1) / max(config.warmup_epochs, 1))
        total = (
            reconstruction.mean()
            + supervised
            + warmup * config.kl_weight * identity_prior
            + warmup * config.state_kl_weight * state_kl
            + config.hierarchy_weight * hierarchy
            + config.transition_weight * transition_regularizer
            + config.factorization_weight * factorization
            + config.contrastive_weight * contrastive
            + config.consistency_weight * consistency
            + config.prototype_separation_weight * separation
        )
        parts = {
            "total": total.detach(),
            "reconstruction": reconstruction.mean().detach(),
            "supervised": supervised.detach(),
            "identity_prior": identity_prior.detach(),
            "state_kl": state_kl.detach(),
            "hierarchy": hierarchy.detach(),
            "transition_regularizer": transition_regularizer.detach(),
            "factorization": factorization.detach(),
            "contrastive": contrastive.detach(),
            "consistency": consistency.detach(),
            "prototype_separation": separation.detach(),
        }
        return total, parts


else:

    class PureCvaeIdentityModel:  # pragma: no cover
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise PureCvaeError("PyTorch is required for pure CVAE outcome execution.")
