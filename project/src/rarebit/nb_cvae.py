"""The NB-CVAE of cvae_markers and cvae_boundary (the raw and restricted members).

Classes are read from the data, not fixed in code. The call is the argmax of the class head.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence
from rarebit.count_cvae import (
    PureCvaeError,
    stable_json_hash,
)

SCHEMA_VERSION = "rarebit.generalized_cvae.v2"


@dataclass(frozen=True)
class ClassRegistry:
    target_variable: str
    classes: tuple[str, ...]
    parents: tuple[str, ...]
    parent_by_class: tuple[str, ...]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def class_to_index(self) -> dict[str, int]:
        return {label: index for index, label in enumerate(self.classes)}

    @property
    def parent_index(self) -> tuple[int, ...]:
        lookup = {label: index for index, label in enumerate(self.parents)}
        return tuple(lookup[label] for label in self.parent_by_class)

    def validate(self) -> None:
        if self.n_classes < 2:
            raise PureCvaeError("A generalized classifier requires at least two classes.")
        if len(set(self.classes)) != self.n_classes:
            raise PureCvaeError("Class registry contains duplicate labels.")
        if len(self.parent_by_class) != self.n_classes:
            raise PureCvaeError("Parent mapping is not aligned to the class registry.")
        if set(self.parent_by_class) - set(self.parents):
            raise PureCvaeError("Parent mapping references unknown parents.")

    def payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "target_variable": self.target_variable,
            "K": self.n_classes,
            "classes": list(self.classes),
            "parents": list(self.parents),
            "parent_by_class": dict(zip(self.classes, self.parent_by_class)),
            "class_to_index": self.class_to_index,
            "registry_hash": stable_json_hash(
                {
                    "target_variable": self.target_variable,
                    "classes": self.classes,
                    "parent_by_class": self.parent_by_class,
                }
            ),
        }


def build_class_registry(
    labels: Sequence[str],
    *,
    target_variable: str,
    parent_by_class: Mapping[str, str] | None = None,
) -> ClassRegistry:
    classes = tuple(sorted({str(label) for label in labels}))
    mapping = {str(key): str(value) for key, value in (parent_by_class or {}).items()}
    unknown = sorted(set(mapping) - set(classes))
    if unknown:
        raise PureCvaeError(f"Parent mapping contains labels absent from {target_variable}: {unknown}.")
    parent_values = tuple(mapping.get(label, "root") for label in classes)
    registry = ClassRegistry(
        target_variable=str(target_variable),
        classes=classes,
        parents=tuple(sorted(set(parent_values))),
        parent_by_class=parent_values,
    )
    registry.validate()
    return registry


def normalize_count_matrix(values: Any) -> Any:
    import numpy as np

    matrix = (
        values.toarray().astype("float32", copy=False)
        if hasattr(values, "toarray")
        else np.asarray(values, dtype="float32")
    )
    library = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(matrix / library * 1.0e4).astype("float32", copy=False)


def _sparse_mean_variance(matrix: Any) -> tuple[Any, Any]:
    import numpy as np

    mean = np.asarray(matrix.mean(axis=0)).reshape(-1)
    squared = (
        np.asarray(matrix.multiply(matrix).mean(axis=0)).reshape(-1)
        if hasattr(matrix, "multiply")
        else np.asarray((matrix * matrix).mean(axis=0)).reshape(-1)
    )
    return mean, np.maximum(squared - mean * mean, 0.0)


def select_global_deviance_genes(counts: Any, train_indices: Sequence[int], n_top_genes: int) -> tuple[Any, Any]:
    """Rank genes by an overdispersed quasi-NB deviance statistic."""

    import numpy as np

    train = counts[train_indices]
    mean, variance = _sparse_mean_variance(train)
    variance_model = mean + 0.1 * np.square(mean)
    score = np.maximum(variance - variance_model, 0.0) / np.sqrt(variance_model + 1.0e-4)
    score[mean <= 0.01] = -np.inf
    n_select = min(int(n_top_genes), int(score.size))
    selected = np.argpartition(score, -n_select)[-n_select:]
    selected = selected[np.argsort(score[selected])[::-1]]
    return selected, score


def _class_gene_scores(
    counts: Any,
    indices: Any,
    labels: Any,
    donor_ids: Any,
    n_classes: int,
) -> tuple[Any, Any, Any]:
    """Return donor-recurrent class and pairwise gene scores."""

    import numpy as np

    subset_labels = labels[indices]
    subset_donors = donor_ids[indices]
    n_genes = counts.shape[1]
    class_scores = np.zeros((n_classes, n_genes), dtype="float32")
    signed_effect = np.zeros((n_classes, n_genes), dtype="float32")
    recurrence = np.zeros((n_classes, n_genes), dtype="int16")
    for class_index in range(n_classes):
        positive = indices[subset_labels == class_index]
        negative = indices[subset_labels != class_index]
        if not len(positive) or not len(negative):
            continue
        positive_mean = np.asarray(counts[positive].mean(axis=0)).reshape(-1)
        negative_mean = np.asarray(counts[negative].mean(axis=0)).reshape(-1)
        pooled = np.log2((positive_mean + 0.1) / (negative_mean + 0.1))
        signed_effect[class_index] = pooled.astype("float32")
        donor_effects = []
        for donor in sorted(set(subset_donors)):
            donor_indices = indices[subset_donors == donor]
            donor_labels = labels[donor_indices]
            left = donor_indices[donor_labels == class_index]
            right = donor_indices[donor_labels != class_index]
            if len(left) < 3 or len(right) < 3:
                continue
            left_mean = np.asarray(counts[left].mean(axis=0)).reshape(-1)
            right_mean = np.asarray(counts[right].mean(axis=0)).reshape(-1)
            donor_effects.append(np.log2((left_mean + 0.1) / (right_mean + 0.1)))
        if donor_effects:
            donor_matrix = np.vstack(donor_effects)
            same_direction = (np.sign(donor_matrix) == np.sign(pooled)[None]).sum(axis=0)
            recurrence[class_index] = same_direction.astype("int16")
            class_scores[class_index] = (
                np.abs(pooled) * (same_direction / max(len(donor_effects), 1))
            ).astype("float32")
        else:
            class_scores[class_index] = np.abs(pooled).astype("float32")
    return class_scores, recurrence, signed_effect


def _pair_gene_scores(
    counts: Any,
    indices: Any,
    labels: Any,
    donor_ids: Any,
    left_class: int,
    right_class: int,
) -> tuple[Any, Any, Any]:
    """Score one class boundary using recurrent donor-matched contrasts."""

    import numpy as np

    indices = np.asarray(indices, dtype=int)
    local_labels = labels[indices]
    left = indices[local_labels == left_class]
    right = indices[local_labels == right_class]
    n_genes = counts.shape[1]
    if not len(left) or not len(right):
        return (
            np.zeros(n_genes, dtype="float32"),
            np.zeros(n_genes, dtype="int16"),
            np.zeros(n_genes, dtype="float32"),
        )
    left_mean = np.asarray(counts[left].mean(axis=0)).reshape(-1)
    right_mean = np.asarray(counts[right].mean(axis=0)).reshape(-1)
    pooled = np.log2((left_mean + 0.1) / (right_mean + 0.1))
    donor_effects = []
    for donor in sorted(set(donor_ids[indices])):
        donor_indices = indices[donor_ids[indices] == donor]
        donor_labels = labels[donor_indices]
        donor_left = donor_indices[donor_labels == left_class]
        donor_right = donor_indices[donor_labels == right_class]
        if len(donor_left) < 3 or len(donor_right) < 3:
            continue
        donor_left_mean = np.asarray(counts[donor_left].mean(axis=0)).reshape(-1)
        donor_right_mean = np.asarray(counts[donor_right].mean(axis=0)).reshape(-1)
        donor_effects.append(
            np.log2((donor_left_mean + 0.1) / (donor_right_mean + 0.1))
        )
    if not donor_effects:
        return (
            np.abs(pooled).astype("float32"),
            np.zeros(n_genes, dtype="int16"),
            pooled.astype("float32"),
        )
    donor_matrix = np.vstack(donor_effects)
    recurrence = (np.sign(donor_matrix) == np.sign(pooled)[None]).sum(axis=0)
    score = np.abs(pooled) * recurrence / len(donor_effects)
    return score.astype("float32"), recurrence.astype("int16"), pooled.astype("float32")


def select_boundary_aware_genes(
    counts: Any,
    train_indices: Sequence[int],
    labels: Any,
    donor_ids: Any,
    registry: ClassRegistry,
    n_top_genes: int,
    *,
    label_graph: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Select a capped union of global, per-class, and graph-edge genes."""

    import numpy as np

    indices = np.asarray(train_indices, dtype=int)
    global_selected, global_score = select_global_deviance_genes(counts, indices, counts.shape[1])
    class_scores, recurrence, class_signed_effect = _class_gene_scores(
        counts, indices, labels, donor_ids, registry.n_classes
    )
    graph = np.zeros((registry.n_classes, registry.n_classes), dtype=float)
    if label_graph is not None:
        graph = np.asarray(label_graph, dtype=float)
        if graph.shape != (registry.n_classes, registry.n_classes):
            raise PureCvaeError("Label graph and class registry dimensions differ.")
    edges = [(i, j) for i in range(registry.n_classes) for j in range(i + 1, registry.n_classes) if graph[i, j] > 0]
    global_quota = min(len(global_selected), max(1, int(round(n_top_genes * 0.50))))
    class_total = max(0, int(round(n_top_genes * 0.30)))
    boundary_total = max(0, n_top_genes - global_quota - class_total)
    per_class = max(1, class_total // max(registry.n_classes, 1))
    per_edge = max(1, boundary_total // max(len(edges), 1)) if edges else 0
    selected: list[int] = list(map(int, global_selected[:global_quota]))
    class_records: list[dict[str, Any]] = []
    for class_index, label in enumerate(registry.classes):
        order = np.argsort(class_scores[class_index])[::-1]
        chosen = [int(index) for index in order[:per_class] if np.isfinite(class_scores[class_index, index])]
        selected.extend(chosen)
        for rank, gene_index in enumerate(chosen, start=1):
            class_records.append(
                {
                    "class_name": label,
                    "rank": rank,
                    "gene_index": gene_index,
                    "score": float(class_scores[class_index, gene_index]),
                    "signed_log2_effect": float(class_signed_effect[class_index, gene_index]),
                    "evidence_direction": (
                        "positive" if class_signed_effect[class_index, gene_index] >= 0 else "depleted"
                    ),
                    "recurrent_donors": int(recurrence[class_index, gene_index]),
                }
            )
    boundary_records: list[dict[str, Any]] = []
    for left, right in edges:
        edge_score, edge_recurrence, edge_signed_effect = _pair_gene_scores(
            counts, indices, labels, donor_ids, left, right
        )
        order = np.argsort(edge_score)[::-1]
        chosen = [int(index) for index in order[:per_edge] if np.isfinite(edge_score[index])]
        selected.extend(chosen)
        for rank, gene_index in enumerate(chosen, start=1):
            boundary_records.append(
                {
                    "left_class": registry.classes[left],
                    "right_class": registry.classes[right],
                    "edge_weight": float(graph[left, right]),
                    "rank": rank,
                    "gene_index": gene_index,
                    "score": float(edge_score[gene_index]),
                    "signed_log2_left_vs_right": float(edge_signed_effect[gene_index]),
                    "evidence_direction": (
                        f"positive_{registry.classes[left]}"
                        if edge_signed_effect[gene_index] >= 0
                        else f"positive_{registry.classes[right]}"
                    ),
                    "recurrent_donors": int(edge_recurrence[gene_index]),
                }
            )
    deduplicated = list(dict.fromkeys(selected))
    if len(deduplicated) < n_top_genes:
        deduplicated.extend(
            int(index) for index in global_selected if int(index) not in set(deduplicated)
        )
    final = np.asarray(deduplicated[: min(n_top_genes, counts.shape[1])], dtype=int)
    audit = {
        "budget": {
            "K": registry.n_classes,
            "n_graph_edges": len(edges),
            "n_top_genes": int(len(final)),
            "global_quota": global_quota,
            "per_class_quota": per_class,
            "per_edge_quota": per_edge,
        },
        "global_score": global_score,
        "class_records": class_records,
        "boundary_records": boundary_records,
    }
    return final, audit


def mean_squared_distances(rows: Any, centroids: Any) -> Any:
    """The mean squared difference between each row and each centroid, one centroid at a time: the broadcast form
    ((rows[:, None, :] - centroids[None]) ** 2).mean(axis=2) builds a rows x centroids x genes array (about 11 GB at
    60,000 cells per donor); this gives the same values bit for bit."""

    import numpy as np

    return np.stack([((rows - centroid) ** 2).mean(axis=1) for centroid in centroids], axis=1)


def oof_nearest_centroid_probabilities(
    matrix: Any,
    labels: Any,
    donor_ids: Any,
    indices: Sequence[int],
    n_classes: int,
) -> Any:
    """Nearest-centroid probabilities for indices, each donor predicted from the other donors' cells."""

    import numpy as np

    indices = np.asarray(indices, dtype=int)
    values = normalize_count_matrix(matrix[indices])
    local_labels = np.asarray(labels[indices], dtype=int)
    local_donors = np.asarray(donor_ids[indices], dtype=int)
    probabilities = np.zeros((len(indices), n_classes), dtype="float32")
    for donor in sorted(set(local_donors)):
        train_mask = local_donors != donor
        holdout_mask = local_donors == donor
        train_x = values[train_mask]
        train_y = local_labels[train_mask]
        holdout = values[holdout_mask]
        mean = train_x.mean(axis=0)
        scale = train_x.std(axis=0) + 1.0e-3
        standardized_train = (train_x - mean) / scale
        standardized_holdout = (holdout - mean) / scale
        centroids = []
        for class_index in range(n_classes):
            class_mask = train_y == class_index
            if not class_mask.any():
                raise PureCvaeError("Inner centroid graph fold is missing a class.")
            centroids.append(standardized_train[class_mask].mean(axis=0))
        centroids = np.vstack(centroids)
        distance = mean_squared_distances(standardized_holdout, centroids)
        logits = -distance / max(float(np.median(distance)), 1.0e-4)
        logits -= logits.max(axis=1, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=1, keepdims=True)
        probabilities[holdout_mask] = probability.astype("float32")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1.0e-4):
        raise PureCvaeError("OOF centroid probabilities are incomplete.")
    return probabilities


def build_train_only_label_graph(
    matrix: Any,
    labels: Any,
    donor_ids: Any,
    train_indices: Sequence[int],
    registry: ClassRegistry,
    *,
    edge_quantile: float = 0.75,
    allow_sparse_fallback: bool = False,
) -> dict[str, Any]:
    """Build a symmetric confusion/overlap graph from training donors only."""

    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    train_indices = np.asarray(train_indices, dtype=int)
    local_labels = np.asarray(labels[train_indices], dtype=int)
    local_donors = np.asarray(donor_ids)[train_indices]
    donor_support = [len(set(local_donors[local_labels == c])) for c in range(registry.n_classes)]
    if allow_sparse_fallback and min(donor_support) < 2:
        # fallback when a class has fewer than two donors: link classes that share a parent, using only the
        # parent map and the training-cell counts
        parents = np.asarray(registry.parent_index)
        adjacency = (parents[:, None] == parents[None, :]).astype(float)
        np.fill_diagonal(adjacency, 0.0)
        if registry.n_classes <= 2:
            adjacency[:] = 0.0
        support = np.bincount(local_labels, minlength=registry.n_classes).astype("float32")
        normal = adjacency / np.maximum(adjacency.sum(1, keepdims=True), 1.0)
        features = np.concatenate([normal, np.log1p(support[:, None]) / max(math.log1p(float(support.max())), 1.0),
                                   support[:, None] / max(float(support.sum()), 1.0)], axis=1).astype("float32")
        return dict(oof_probability=None, directed_confusion=None, symmetric_confusion=None,
                    latent_overlap=None, combined_graph=adjacency, adjacency=adjacency,
                    edge_threshold=None, community_ids=np.full(registry.n_classes, -1, dtype="int64"),
                    n_communities=0, class_support=support, label_features=features,
                    train_indices_hash=stable_json_hash(list(map(int, train_indices))),
                    sparse_fallback=True, fallback_reason="class_has_fewer_than_two_optimizer_donors",
                    class_donor_support=donor_support, confusion_estimated=False,
                    graph_authority="fixed_parent_adjacency_and_optimizer_support_only")
    oof = oof_nearest_centroid_probabilities(
        matrix, labels, donor_ids, train_indices, registry.n_classes
    )
    prediction = oof.argmax(axis=1)
    confusion = np.zeros((registry.n_classes, registry.n_classes), dtype="float64")
    for truth, called in zip(local_labels, prediction):
        confusion[truth, called] += 1.0
    row_total = confusion.sum(axis=1, keepdims=True)
    confusion = confusion / np.maximum(row_total, 1.0)
    symmetric_confusion = 0.5 * (confusion + confusion.T)
    np.fill_diagonal(symmetric_confusion, 0.0)
    values = normalize_count_matrix(matrix[train_indices])
    centroids = np.vstack([values[local_labels == index].mean(axis=0) for index in range(registry.n_classes)])
    standardized = (centroids - centroids.mean(axis=0)) / (centroids.std(axis=0) + 1.0e-3)
    distance = ((standardized[:, None, :] - standardized[None, :, :]) ** 2).mean(axis=2)
    positive_distance = distance[distance > 0]
    distance_scale = float(np.median(positive_distance)) if len(positive_distance) else 1.0
    overlap = np.exp(-distance / max(distance_scale, 1.0e-4))
    np.fill_diagonal(overlap, 0.0)
    combined = 0.70 * symmetric_confusion + 0.30 * overlap
    positive = combined[np.triu_indices(registry.n_classes, 1)]
    positive = positive[positive > 0]
    threshold = float(np.quantile(positive, edge_quantile)) if len(positive) else float("inf")
    adjacency = np.where(combined >= threshold, combined, 0.0)
    np.fill_diagonal(adjacency, 0.0)
    if registry.n_classes <= 2:
        adjacency[:] = 0.0
    component_count, component_labels = connected_components(csr_matrix(adjacency > 0), directed=False)
    component_sizes = np.bincount(component_labels, minlength=component_count)
    community_ids = np.asarray(
        [component if component_sizes[component] > 1 else -1 for component in component_labels],
        dtype="int64",
    )
    active = sorted(set(int(value) for value in community_ids if value >= 0))
    remap = {value: index for index, value in enumerate(active)}
    community_ids = np.asarray([remap.get(int(value), -1) for value in community_ids], dtype="int64")
    class_support = np.bincount(local_labels, minlength=registry.n_classes).astype("float32")
    normalized_graph = adjacency / np.maximum(adjacency.sum(axis=1, keepdims=True), 1.0e-8)
    label_features = np.concatenate(
        [
            normalized_graph,
            np.log1p(class_support[:, None]) / max(math.log1p(float(class_support.max())), 1.0),
            (class_support[:, None] / max(float(class_support.sum()), 1.0)),
        ],
        axis=1,
    ).astype("float32")
    return {
        "oof_probability": oof,
        "directed_confusion": confusion,
        "symmetric_confusion": symmetric_confusion,
        "latent_overlap": overlap,
        "combined_graph": combined,
        "adjacency": adjacency,
        "edge_threshold": threshold,
        "community_ids": community_ids,
        "n_communities": len(active),
        "class_support": class_support,
        "label_features": label_features,
        "train_indices_hash": stable_json_hash(list(map(int, train_indices))),
    }


@dataclass(frozen=True)
class GeneralizedCvaeConfig:
    seed: int = 2718
    n_top_genes: int = 2000
    identity_dim: int = 16
    state_dim: int = 8
    hidden_dim: int = 256
    n_layers: int = 2
    n_prototypes: int = 3
    adapter_rank: int = 8
    covariance_rank: int = 2
    dropout_rate: float = 0.10
    batch_size: int = 1024
    max_epochs: int = 25
    patience: int = 6
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    warmup_epochs: int = 5
    supervision_mode: str = "partial_elbo"
    prior_distribution: str = "gaussian"
    gradient_strategy: str = "fixed"
    donor_generalization: str = "none"
    use_graph_adapters: bool = False
    use_boundary_genes: bool = False
    use_shrinkage: bool = False
    use_distillation: bool = False
    use_swa: bool = False
    use_top_checkpoint_average: bool = False
    nonanchor_prior_objective: str = "legacy_expected_log_density"
    class_prior_mode: str = "uniform"
    decoder_class_coupling: str = "coupled"
    distillation_scope: str = "legacy_label_graph"
    factorization_mode: str = "global_covariance"
    # recorded and validated only: fit_member always samples donor x class groups with weight max(n, 12) ** -0.5
    sampler_mode: str = "donor_class_balanced"
    class_balance_mode: str = "none"
    effective_number_beta: float = 0.999
    rare_focal_gamma: float = 0.0
    reconstruction_weight: float = 1.0
    supervised_weight: float = 1.0
    identity_kl_weight: float = 0.10
    state_kl_weight: float = 0.05
    hierarchy_weight: float = 0.10
    factorization_weight: float = 0.05
    transition_weight: float = 0.10
    entropy_weight: float = 0.05
    consistency_weight: float = 0.05
    adapter_weight: float = 0.01
    router_balance_weight: float = 0.01
    distillation_weight: float = 0.10
    distillation_boundary_margin: float = 0.20
    hard_boundary_weight: float = 1.0
    maximum_sampling_weight_ratio: float = 8.0  # recorded and validated only; not read by the sampler
    donor_weight: float = 0.05
    shrinkage_strength: float = 0.25
    thinning_keep_probability: float = 0.85
    gene_dropout_probability: float = 0.03
    min_group_size: int = 12
    gradient_audit_interval: int = 1
    confidence_threshold: float = 0.70
    margin_threshold: float = 0.15
    entropy_threshold: float = 0.65
    conformal_alpha: float = 0.10
    # learning-rate multiplier for the class-density head (prototypes, scales, mixture weights, temperature);
    # 1.0 keeps a single learning rate for every parameter
    head_lr_multiplier: float = 1.0

    def validate(self) -> None:
        if not (math.isfinite(self.head_lr_multiplier) and self.head_lr_multiplier > 0.0):
            raise PureCvaeError("head_lr_multiplier must be finite and positive.")
        weights = [f.name for f in fields(self)
                   if f.name.endswith("_weight") or f.name in ("shrinkage_strength", "rare_focal_gamma")]
        bad = [name for name in weights if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 0.0)]
        if bad:
            raise PureCvaeError(f"{', '.join(bad)} must be finite and at least 0.")
        if self.supervision_mode not in {"anchor", "pseudo", "transition", "partial_elbo"}:
            raise PureCvaeError("Unknown supervision mode.")
        if self.prior_distribution not in {
            "gaussian",
            "shared_gaussian",
            "lowrank_gaussian",
            "student_t",
        }:
            raise PureCvaeError("Unknown prototype distribution.")
        if self.gradient_strategy not in {"fixed", "gradnorm", "pcgrad", "cagrad"}:
            raise PureCvaeError("Unknown gradient strategy.")
        if self.donor_generalization not in {
            "none",
            "group_dro",
            "vrex",
            "fishr",
            "sinkhorn",
        }:
            raise PureCvaeError("Unknown donor-generalization strategy.")
        if self.class_balance_mode not in {"none", "balanced_softmax", "effective_number"}:
            raise PureCvaeError("Unknown rare-tail class-balance mode.")
        if self.nonanchor_prior_objective not in {
            "legacy_expected_log_density",
            "joint_variational",
            "log_mixture",
        }:
            raise PureCvaeError("Unknown non-anchor class-prior objective.")
        if self.class_prior_mode not in {"uniform", "training_support"}:
            raise PureCvaeError("Unknown class-prior mode.")
        if self.decoder_class_coupling not in {
            "coupled",
            "stop_gradient",
            "identity_state_only",
        }:
            raise PureCvaeError("Unknown decoder class-coupling mode.")
        if self.distillation_scope not in {
            "legacy_label_graph",
            "ambiguous_adjacent_top2",
        }:
            raise PureCvaeError("Unknown distillation scope.")
        if self.factorization_mode not in {
            "global_covariance",
            "parent_conditional_covariance",
            "donor_class_conditional_covariance",
        }:
            raise PureCvaeError("Unknown identity-state factorization mode.")
        if self.sampler_mode not in {
            "donor_class_balanced",
            "donor_class_hard_boundary",
        }:
            raise PureCvaeError("Unknown sampler mode.")
        if not 0.0 <= self.effective_number_beta < 1.0 or self.rare_focal_gamma < 0:
            raise PureCvaeError("Rare-tail effective-number and focal controls are invalid.")
        positive = (
            self.n_top_genes,
            self.identity_dim,
            self.state_dim,
            self.hidden_dim,
            self.n_layers,
            self.n_prototypes,
            self.adapter_rank,
            self.covariance_rank,
            self.batch_size,
            self.max_epochs,
            self.patience,
        )
        if any(value < 1 for value in positive):
            raise PureCvaeError("Dimensions, counts, and epochs must be positive.")
        if not 0.0 < self.conformal_alpha < 1.0:
            raise PureCvaeError("conformal_alpha must be in (0, 1).")
        if not 0.0 < self.distillation_boundary_margin < 1.0:
            raise PureCvaeError("distillation_boundary_margin must be in (0, 1).")
        if self.hard_boundary_weight < 0.0 or self.maximum_sampling_weight_ratio < 1.0:
            raise PureCvaeError("Hard-boundary sampler controls are invalid.")
        if any(not 0.0 <= value < 1.0 for value in (self.dropout_rate, self.gene_dropout_probability)):
            raise PureCvaeError("dropout_rate and gene_dropout_probability must be in [0, 1).")
        if not 0.0 < self.thinning_keep_probability <= 1.0:
            raise PureCvaeError("thinning_keep_probability must be in (0, 1].")
        if not (self.learning_rate > 0.0 and self.weight_decay >= 0.0):
            raise PureCvaeError("learning_rate must be positive and weight_decay at least 0.")
        if not 0 <= self.seed < 2 ** 32:
            raise PureCvaeError("seed must be in [0, 2**32).")


try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = object  # type: ignore[assignment]
    F = None


if torch is not None:
    from rarebit.count_cvae import BatchRows

    class LabelGraphEnergyHead(nn.Module):
        """Shared class-density head with graph-generated low-rank adapters."""

        def __init__(
            self,
            n_classes: int,
            n_prototypes: int,
            latent_dim: int,
            label_features: Any,
            label_graph: Any,
            community_ids: Any,
            class_support: Any,
            config: GeneralizedCvaeConfig,
        ) -> None:
            super().__init__()
            self.n_classes = int(n_classes)
            self.n_prototypes = int(n_prototypes)
            self.latent_dim = int(latent_dim)
            self.config = config
            self.prototypes = nn.Parameter(torch.randn(n_classes, n_prototypes, latent_dim) * 0.05)
            self.log_scale = nn.Parameter(torch.zeros(n_classes, n_prototypes, latent_dim))
            self.mixture_logits = nn.Parameter(torch.zeros(n_classes, n_prototypes))
            self.temperature_raw = nn.Parameter(torch.tensor(0.0))
            self.student_df_raw = nn.Parameter(torch.tensor(2.0))
            feature_tensor = torch.as_tensor(label_features, dtype=torch.float32)
            graph_tensor = torch.as_tensor(label_graph, dtype=torch.float32)
            community_tensor = torch.as_tensor(community_ids, dtype=torch.long)
            support_tensor = torch.as_tensor(class_support, dtype=torch.float32)
            if feature_tensor.shape[0] != n_classes or graph_tensor.shape != (n_classes, n_classes):
                raise PureCvaeError("Label-graph head tensors do not match K.")
            self.register_buffer("label_features", feature_tensor)
            self.register_buffer("label_graph", graph_tensor)
            self.register_buffer("community_ids", community_tensor)
            self.register_buffer("class_support", support_tensor)
            # whether the label graph has an edge, kept on the host (refreshed when a state is loaded)
            self.graph_has_edges = bool((graph_tensor > 0).any())
            self.n_communities = int(max(int(community_tensor.max().item()) + 1, 0)) if len(community_tensor) else 0
            adapter_hidden = max(16, min(128, feature_tensor.shape[1] * 2))
            self.label_hypernetwork = nn.Sequential(
                nn.Linear(feature_tensor.shape[1], adapter_hidden),
                nn.SiLU(),
                nn.Linear(adapter_hidden, config.adapter_rank),
            )
            self.adapter_basis = nn.Parameter(torch.randn(config.adapter_rank, latent_dim) * 0.03)
            self.adapter_scale_raw = nn.Parameter(torch.tensor(-1.0))
            self.router = nn.Linear(latent_dim, max(self.n_communities, 1))

            self.generated_parameter_trunk = nn.Sequential(
                nn.Linear(feature_tensor.shape[1], adapter_hidden),
                nn.SiLU(),
            )
            self.prototype_generator = nn.Linear(
                adapter_hidden, n_prototypes * latent_dim
            )
            self.log_scale_generator = nn.Linear(
                adapter_hidden, n_prototypes * latent_dim
            )
            self.temperature_generator = nn.Linear(adapter_hidden, 1)
            self.generated_parameter_scale_raw = nn.Parameter(torch.tensor(-2.0))
            self.shared_cholesky_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.low_rank_factor = nn.Parameter(
                torch.randn(
                    n_classes,
                    n_prototypes,
                    latent_dim,
                    min(config.covariance_rank, latent_dim),
                )
                * 0.02
            )

        def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
            super()._load_from_state_dict(*args, **kwargs)
            self.graph_has_edges = bool((self.label_graph > 0).any())

        def generated_parameters(self) -> tuple[Any, Any, Any]:
            hidden = self.generated_parameter_trunk(self.label_features)
            scale = 0.25 * torch.sigmoid(self.generated_parameter_scale_raw)
            prototype = scale * torch.tanh(self.prototype_generator(hidden)).reshape(
                self.n_classes, self.n_prototypes, self.latent_dim
            )
            log_scale = scale * torch.tanh(self.log_scale_generator(hidden)).reshape(
                self.n_classes, self.n_prototypes, self.latent_dim
            )
            temperature = torch.exp(
                scale * torch.tanh(self.temperature_generator(hidden).squeeze(-1))
            )
            return prototype, log_scale, temperature

        def effective_prototypes(self, *, adapted: bool = False) -> Any:
            prototypes = self.prototypes
            if self.config.use_shrinkage and self.graph_has_edges:
                graph = self.label_graph / self.label_graph.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
                class_center = prototypes.mean(dim=1)
                neighbor = graph @ class_center
                relative_support = self.class_support / self.class_support.max().clamp_min(1.0)
                strength = self.config.shrinkage_strength * (1.0 - relative_support.sqrt())
                has_neighbor = (self.label_graph.sum(dim=1) > 0).float()
                strength = strength * has_neighbor
                prototypes = (
                    (1.0 - strength[:, None, None]) * prototypes
                    + strength[:, None, None] * neighbor[:, None, :]
                )
            if adapted and self.config.use_graph_adapters:
                prototype_shift, _, _ = self.generated_parameters()
                prototypes = prototypes + prototype_shift
            return prototypes

        def component_log_prob(self, z: Any, *, adapted: bool = False) -> Any:
            prototypes = self.effective_prototypes(adapted=adapted)
            log_scale = self.log_scale.clamp(-4.0, 3.0)
            if adapted and self.config.use_graph_adapters:
                _, scale_shift, _ = self.generated_parameters()
                log_scale = log_scale + scale_shift
            # the distributions' argument checks read a result back to the host (a GPU wait) on every call; in
            # training they are skipped, since a NaN value gives a nonfinite loss, which the training loop checks
            validate = False if self.training else None
            if self.config.prior_distribution == "shared_gaussian":
                lower = torch.tril(self.shared_cholesky_raw, diagonal=-1)
                diagonal = F.softplus(torch.diag(self.shared_cholesky_raw)) + 0.25
                lower = lower + torch.diag(diagonal)
                distribution = torch.distributions.MultivariateNormal(
                    prototypes, scale_tril=lower, validate_args=validate
                )
                return distribution.log_prob(z[:, None, None, :])
            if self.config.prior_distribution == "lowrank_gaussian":
                distribution = torch.distributions.LowRankMultivariateNormal(
                    prototypes,
                    self.low_rank_factor,
                    torch.exp(2.0 * log_scale).clamp_min(1.0e-5),
                    validate_args=validate,
                )
                return distribution.log_prob(z[:, None, None, :])
            difference = z[:, None, None, :] - prototypes[None]
            scaled_square = difference.square() * torch.exp(-2.0 * log_scale)[None]
            if self.config.prior_distribution == "student_t":
                degrees = F.softplus(self.student_df_raw) + 2.1
                constant = (
                    torch.lgamma((degrees + 1.0) / 2.0)
                    - torch.lgamma(degrees / 2.0)
                    - 0.5 * torch.log(degrees * math.pi)
                )
                per_dimension = (
                    constant
                    - log_scale[None]
                    - 0.5 * (degrees + 1.0) * torch.log1p(scaled_square / degrees)
                )
                return per_dimension.sum(dim=-1)
            mahalanobis = scaled_square.sum(dim=-1)
            normalizer = 2.0 * log_scale.sum(dim=-1) + z.shape[-1] * math.log(2.0 * math.pi)
            return -0.5 * (mahalanobis + normalizer[None])

        def class_log_density(self, z: Any, *, adapted: bool = False) -> Any:
            mixture = F.log_softmax(self.mixture_logits, dim=-1)
            density = torch.logsumexp(
                self.component_log_prob(z, adapted=adapted) + mixture[None], dim=-1
            )
            if adapted and self.config.use_graph_adapters:
                _, _, temperature = self.generated_parameters()
                density = density / temperature[None]
            return density

        def adapter_correction(self, z: Any) -> tuple[Any, Any]:
            if not self.config.use_graph_adapters or self.n_communities == 0:
                return (
                    z.new_zeros((len(z), self.n_classes)),
                    z.new_zeros((len(z), 0)),
                )
            coefficients = self.label_hypernetwork(self.label_features)
            direction = coefficients @ self.adapter_basis
            low_rank = z @ direction.T / math.sqrt(max(self.latent_dim, 1))
            generated = self.class_log_density(z, adapted=True) - self.class_log_density(
                z, adapted=False
            )
            routing = F.softmax(self.router(z)[:, : self.n_communities], dim=-1)
            class_route = z.new_zeros((len(z), self.n_classes))
            for class_index, community in enumerate(self.community_ids.tolist()):
                if community >= 0:
                    class_route[:, class_index] = routing[:, community]
            bounded_scale = torch.sigmoid(self.adapter_scale_raw)
            correction = bounded_scale * torch.tanh(low_rank + generated) * class_route
            return correction, routing

        def forward(self, z: Any) -> tuple[Any, Any, Any, Any]:
            base = self.class_log_density(z, adapted=False)
            correction, routing = self.adapter_correction(z)
            temperature = F.softplus(self.temperature_raw) + 0.25
            router_balance = (
                (routing.mean(dim=0) - 1.0 / self.n_communities).square().mean()
                if routing.shape[1]
                else z.new_zeros(())
            )
            return (
                (base + correction) / temperature,
                base / temperature,
                correction / temperature,
                router_balance,
            )


    class GeneralizedCvaeModel(nn.Module):
        def __init__(
            self,
            n_genes: int,
            registry: ClassRegistry,
            graph_bundle: Mapping[str, Any],
            config: GeneralizedCvaeConfig = GeneralizedCvaeConfig(),
        ) -> None:
            super().__init__()
            registry.validate()
            config.validate()
            self.registry = registry
            self.config = config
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
            self.state_mean = nn.Linear(config.hidden_dim, config.state_dim)
            self.state_logvar = nn.Linear(config.hidden_dim, config.state_dim)
            self.energy_head = LabelGraphEnergyHead(
                registry.n_classes,
                config.n_prototypes,
                config.identity_dim,
                graph_bundle["label_features"],
                graph_bundle["adjacency"],
                graph_bundle["community_ids"],
                graph_bundle["class_support"],
                config,
            )
            self.class_embedding = nn.Parameter(
                torch.randn(registry.n_classes, config.identity_dim) * 0.05
            )
            decoder_input = config.identity_dim + config.state_dim + config.identity_dim
            self.decoder = nn.Sequential(
                nn.Linear(decoder_input, config.hidden_dim),
                nn.SiLU(),
                nn.Linear(config.hidden_dim, n_genes),
            )
            self.log_dispersion = nn.Parameter(torch.zeros(n_genes))
            transition = torch.full((registry.n_classes, registry.n_classes), -4.0)
            transition.fill_diagonal_(4.0)
            self.transition_logits = nn.Parameter(transition)
            self.register_buffer("parent_index", torch.tensor(registry.parent_index, dtype=torch.long))
            # the classes of each parent, as column positions (not saved with the model): indexing with positions
            # instead of a mask keeps the GPU from waiting on a read-back
            members = [[c for c, p in enumerate(registry.parent_index) if p == parent]
                       for parent in range(len(registry.parents))]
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

        def encode(self, counts: Any, *, sample: bool) -> dict[str, Any]:
            hidden = self.encoder(self.normalize_counts(counts))
            identity_mean = self.identity_mean(hidden)
            identity_logvar = self.identity_logvar(hidden).clamp(-12.0, 8.0)
            state_mean = self.state_mean(hidden)
            state_logvar = self.state_logvar(hidden).clamp(-12.0, 8.0)
            return {
                "identity_mean": identity_mean,
                "identity_logvar": identity_logvar,
                "identity": self.reparameterize(identity_mean, identity_logvar, sample),
                "state_mean": state_mean,
                "state_logvar": state_logvar,
                "state": self.reparameterize(state_mean, state_logvar, sample),
            }

        def decode(self, counts: Any, identity: Any, state: Any, class_probability: Any) -> Any:
            if self.config.decoder_class_coupling == "stop_gradient":
                class_probability = class_probability.detach()
            if self.config.decoder_class_coupling == "identity_state_only":
                class_context = identity.new_zeros((len(identity), self.config.identity_dim))
            else:
                class_context = class_probability @ self.class_embedding
            latent = torch.cat([identity, state, class_context], dim=-1)
            scale = F.softmax(self.decoder(latent), dim=-1)
            return scale * counts.sum(dim=1, keepdim=True).clamp_min(1.0)

        def parent_log_probabilities(self, class_logits: Any) -> Any:
            class_log_probability = F.log_softmax(class_logits, dim=-1)
            values = []
            for members in torch.split(self.parent_members, self.parent_member_sizes):
                values.append(torch.logsumexp(class_log_probability[:, members], dim=-1))
            return torch.stack(values, dim=-1)

        def transition_matrix(self) -> Any:
            return F.softmax(self.transition_logits, dim=-1)

        def forward_identity(self, counts: Any, *, sample: bool = True) -> dict[str, Any]:
            """Encode and classify, without reconstruction."""
            encoded = self.encode(counts, sample=sample)
            logits, global_logits, adapter, router_balance = self.energy_head(encoded["identity"])
            probability = F.softmax(logits, dim=-1)
            return {
                **encoded,
                "dispersion": F.softplus(self.log_dispersion) + 1.0e-4,
                "class_logits": logits,
                "global_logits": global_logits,
                "adapter_correction": adapter,
                "router_balance_penalty": router_balance,
                "class_probability": probability,
                "parent_log_probs": self.parent_log_probabilities(logits),
                "transition": self.transition_matrix(),
            }

        def forward(self, counts: Any, *, sample: bool = True) -> dict[str, Any]:
            output = self.forward_identity(counts, sample=sample)
            output["mean"] = self.decode(
                counts, output["identity"], output["state"], output["class_probability"]
            )
            return output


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
        return -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).sum(dim=-1)


    def log_normal_sample(sample: Any, mean: Any, logvar: Any) -> Any:
        return -0.5 * (
            math.log(2.0 * math.pi) + logvar + (sample - mean).square() * torch.exp(-logvar)
        ).sum(dim=-1)


    def variational_class_prior_kl(model: Any, output: Mapping[str, Any], labels: Any, anchor: Any) -> Any:
        """Per-cell KL term of the identity latent against the class prior.

        Labeled (anchor) cells use their own class density. Unlabeled cells follow
        config.nonanchor_prior_objective: legacy_expected_log_density (default),
        joint_variational (adds the KL of the class posterior) or log_mixture (the mixture density).
        """

        log_q = log_normal_sample(
            output["identity"], output["identity_mean"], output["identity_logvar"]
        )
        class_log_p = model.energy_head.class_log_density(output["identity"])
        q_y = output["class_probability"]
        anchor_log_p = class_log_p[torch.arange(len(labels), device=labels.device), labels]
        objective = model.config.nonanchor_prior_objective
        if objective == "legacy_expected_log_density":
            unlabeled_term = log_q - (q_y * class_log_p).sum(dim=-1)
        else:
            if model.config.class_prior_mode == "training_support":
                prior = model.energy_head.class_support.clamp_min(1.0)
                prior = prior / prior.sum()
            else:
                prior = class_log_p.new_full(
                    (model.registry.n_classes,), 1.0 / model.registry.n_classes
                )
            log_prior = prior.clamp_min(1.0e-12).log()[None, :]
            if objective == "joint_variational":
                categorical = q_y * (
                    q_y.clamp_min(1.0e-12).log() - log_prior - class_log_p
                )
                unlabeled_term = log_q + categorical.sum(dim=-1)
            elif objective == "log_mixture":
                unlabeled_term = log_q - torch.logsumexp(
                    log_prior + class_log_p, dim=-1
                )
            else:  # unreachable: the config rejects other objectives
                raise PureCvaeError(f"Unsupported non-anchor objective: {objective}.")
        anchor_term = log_q - anchor_log_p
        return torch.where(anchor, anchor_term, unlabeled_term)


    def cross_covariance_penalty(left: Any, right: Any) -> Any:
        if len(left) < 2:
            return left.new_tensor(0.0)
        left_centered = left - left.mean(dim=0, keepdim=True)
        right_centered = right - right.mean(dim=0, keepdim=True)
        covariance = left_centered.T @ right_centered / max(len(left) - 1, 1)
        return covariance.square().mean()


    def conditional_cross_covariance_penalty(
        left: Any,
        right: Any,
        group_ids: Any,
        *,
        minimum_group_size: int,
    ) -> Any:
        penalties = []
        weights = []
        for group in group_ids.unique():
            selected = group_ids == group
            if int(selected.sum().item()) >= minimum_group_size:
                penalties.append(cross_covariance_penalty(left[selected], right[selected]))
                weights.append(float(selected.sum().item()))
        if not penalties:
            return cross_covariance_penalty(left, right)
        weight = left.new_tensor(weights)
        weight /= weight.sum().clamp_min(1.0)
        return (torch.stack(penalties) * weight).sum()


    def symmetric_kl(logits_a: Any, logits_b: Any) -> Any:
        log_a, log_b = F.log_softmax(logits_a, -1), F.log_softmax(logits_b, -1)
        a, b = log_a.exp(), log_b.exp()
        return 0.5 * ((a * (log_a - log_b)).sum(-1) + (b * (log_b - log_a)).sum(-1))


    def perturb_counts(counts: Any, config: GeneralizedCvaeConfig) -> Any:
        thinned = torch.binomial(counts, torch.full_like(counts, config.thinning_keep_probability))
        if config.gene_dropout_probability > 0:
            keep = torch.rand_like(thinned) >= config.gene_dropout_probability
            thinned = thinned * keep
        empty = thinned.sum(dim=1) == 0
        # cells thinned to nothing keep their counts
        return torch.where(empty[:, None], counts, thinned)


    def vrex_penalty(per_cell_loss: Any, donor_ids: Any) -> Any:
        donor_losses = []
        for donor in donor_ids.unique():
            selected = per_cell_loss[donor_ids == donor]
            if len(selected):
                donor_losses.append(selected.mean())
        if len(donor_losses) < 2:
            return per_cell_loss.new_tensor(0.0)
        return torch.stack(donor_losses).var(unbiased=False)


    def group_dro_penalty(
        per_cell_loss: Any,
        labels: Any,
        donor_ids: Any,
        n_classes: int,
        min_support: int,
        temperature: float = 5.0,
    ) -> Any:
        group_losses = []
        for donor in donor_ids.unique():
            for class_index in range(n_classes):
                selected = per_cell_loss[(donor_ids == donor) & (labels == class_index)]
                if len(selected) >= min_support:
                    group_losses.append(selected.mean())
        if len(group_losses) < 2:
            return per_cell_loss.new_tensor(0.0)
        values = torch.stack(group_losses)
        robust = torch.logsumexp(temperature * values, dim=0) / temperature
        return robust - values.mean()


    def fishr_style_penalty(
        logits: Any,
        labels: Any,
        donor_ids: Any,
        anchor: Any,
        n_classes: int,
        min_support: int,
    ) -> Any:
        probability = F.softmax(logits, dim=-1)
        score_gradient = probability - F.one_hot(labels, n_classes).float()
        penalties = []
        for class_index in range(n_classes):
            class_mask = (labels == class_index) & anchor
            donor_variances = []
            for donor in donor_ids[class_mask].unique():
                selected = score_gradient[class_mask & (donor_ids == donor)]
                if len(selected) >= min_support:
                    donor_variances.append(selected.var(dim=0, unbiased=False))
            if len(donor_variances) >= 2:
                penalties.append(torch.stack(donor_variances).var(dim=0, unbiased=False).mean())
        return torch.stack(penalties).mean() if penalties else logits.new_tensor(0.0)


    def _sinkhorn_cost(left: Any, right: Any, epsilon: float = 0.5, iterations: int = 8) -> Any:
        cost = torch.cdist(left, right).square() / max(left.shape[1], 1)
        kernel = torch.exp(-cost / epsilon).clamp_min(1.0e-12)
        a = left.new_full((len(left),), 1.0 / len(left))
        b = right.new_full((len(right),), 1.0 / len(right))
        u = torch.ones_like(a)
        v = torch.ones_like(b)
        for _ in range(iterations):
            u = a / (kernel @ v).clamp_min(1.0e-12)
            v = b / (kernel.T @ u).clamp_min(1.0e-12)
        transport = u[:, None] * kernel * v[None]
        return (transport * cost).sum()


    def conditional_sinkhorn_penalty(
        identity: Any,
        labels: Any,
        donor_ids: Any,
        n_classes: int,
        min_support: int,
        cap: int = 16,
    ) -> Any:
        penalties = []
        for class_index in range(n_classes):
            class_mask = labels == class_index
            groups = []
            for donor in donor_ids[class_mask].unique():
                selected = identity[class_mask & (donor_ids == donor)]
                if len(selected) >= min_support:
                    if len(selected) > cap:
                        # a random subset of cap cells, repeatable under the fit's torch seed
                        selected = selected[
                            torch.randperm(len(selected), device=selected.device)[:cap]
                        ]
                    groups.append(selected)
            for position in range(len(groups) - 1):
                penalties.append(_sinkhorn_cost(groups[position], groups[position + 1]))
        return torch.stack(penalties).mean() if penalties else identity.new_tensor(0.0)


    @dataclass
    class LossBundle:
        """The training loss, its task groups, its parts as detached 0-dim tensors (reading one waits for the GPU), and
        cell counts (ints, except partial_label_cells, a 0-dim tensor)."""

        total: Any
        task_losses: dict[str, Any]
        parts: dict[str, Any]
        counts: dict[str, Any]


    def rare_tail_cross_entropy(logits: Any, labels: Any, class_support: Any, config: GeneralizedCvaeConfig) -> Any:
        """Per-cell cross-entropy with an optional rare-class adjustment (config.class_balance_mode).

        none (default), balanced_softmax (log class counts added to the logits) or effective_number
        (class weights from the effective number of cells); rare_focal_gamma > 0 adds a focal factor.
        """

        support = class_support.to(device=logits.device, dtype=logits.dtype).clamp_min(1.0)
        if config.class_balance_mode == "balanced_softmax":
            adjusted = logits + support.log()[None, :]
            loss = F.cross_entropy(adjusted, labels, reduction="none")
            probability = F.softmax(adjusted, dim=-1)
        elif config.class_balance_mode == "effective_number":
            beta = float(config.effective_number_beta)
            weight = (1.0 - beta) / (1.0 - torch.pow(logits.new_tensor(beta), support)).clamp_min(1.0e-8)
            weight = weight / weight.mean().clamp_min(1.0e-8)
            loss = F.cross_entropy(logits, labels, weight=weight, reduction="none")
            probability = F.softmax(logits, dim=-1)
        else:
            loss = F.cross_entropy(logits, labels, reduction="none")
            probability = F.softmax(logits, dim=-1)
        if config.rare_focal_gamma > 0:
            true_probability = probability[
                torch.arange(len(labels), device=labels.device), labels
            ].clamp(1.0e-8, 1.0)
            loss = loss * (1.0 - true_probability).pow(float(config.rare_focal_gamma))
        return loss


    def generalized_cvae_loss(
        model: Any,
        counts: Any,
        labels: Any,
        anchor_mask: Any,
        candidate_mask: Any,
        donor_ids: Any,
        teacher_probability: Any | None,
        *,
        epoch: int,
        anchor_weight: Any | None = None,
        host: Mapping[str, Any] | None = None,
    ) -> LossBundle:
        """host: a numpy copy of anchor_mask for this batch (key anchor). The training loop passes it, so the anchor and
        non-anchor cells are found on the host and the GPU never waits; without it anchor_mask is read back once."""
        import numpy as np

        config = model.config
        anchor_host = np.asarray(host["anchor"] if host is not None else anchor_mask.cpu().numpy(), dtype=bool)
        rows = BatchRows(counts.device, {"anchor": np.flatnonzero(anchor_host),
                                         "non_anchor": np.flatnonzero(~anchor_host)})
        n_anchor, n_non_anchor = rows.count["anchor"], rows.count["non_anchor"]
        output = model.forward_identity(counts, sample=True)
        one_hot = F.one_hot(labels, model.registry.n_classes).float()
        decoder_class = torch.where(anchor_mask[:, None], one_hot, output["class_probability"])
        mean = model.decode(counts, output["identity"], output["state"], decoder_class)
        reconstruction = negative_binomial_nll(counts, mean, output["dispersion"]) / counts.shape[1]
        clean_ce = rare_tail_cross_entropy(
            output["class_logits"], labels, model.energy_head.class_support, config
        )
        if anchor_weight is not None and n_anchor:
            # confidence-weighted anchor loss: each anchor's identity loss is scaled by its
            # weight, renormalized so the batch's anchor mass is unchanged; non-anchors keep 1
            scale = anchor_weight / anchor_weight[rows["anchor"]].mean().clamp_min(1.0e-8)
            clean_ce = clean_ce * torch.where(anchor_mask, scale, torch.ones_like(scale))
        if config.supervision_mode == "anchor":
            supervised_per_cell = clean_ce[rows["anchor"]]
            supervised = supervised_per_cell.mean() if n_anchor else clean_ce.new_zeros(())
            supervised_donor_ids = donor_ids[rows["anchor"]]
            supervised_labels = labels[rows["anchor"]]
        elif config.supervision_mode == "pseudo":
            supervised_per_cell = clean_ce
            supervised = supervised_per_cell.mean()
            supervised_donor_ids = donor_ids
            supervised_labels = labels
        elif config.supervision_mode == "transition":
            observed = output["class_probability"] @ output["transition"]
            noisy = -torch.log(
                observed[torch.arange(len(labels), device=labels.device), labels].clamp_min(1.0e-8)
            )
            supervised_per_cell = torch.where(anchor_mask, clean_ce, noisy)
            supervised = supervised_per_cell.mean()
            supervised_donor_ids = donor_ids
            supervised_labels = labels
        else:
            candidate_probability = (
                output["class_probability"] * candidate_mask.float()
            ).sum(dim=-1).clamp_min(1.0e-8)
            partial_nll = -torch.log(candidate_probability)
            selected_partial = partial_nll[rows["non_anchor"]]
            anchor_term = clean_ce[rows["anchor"]].mean() if n_anchor else clean_ce.new_zeros(())
            partial_term = selected_partial.mean() if n_non_anchor else clean_ce.new_zeros(())
            negative_entropy = (
                output["class_probability"]
                * torch.log(output["class_probability"].clamp_min(1.0e-8))
            ).sum(dim=-1)
            entropy_term = negative_entropy[rows["non_anchor"]].mean() if n_non_anchor else clean_ce.new_zeros(())
            supervised = anchor_term + partial_term + config.entropy_weight * entropy_term
            supervised_per_cell = torch.where(anchor_mask, clean_ce, partial_nll)
            supervised_donor_ids = donor_ids
            supervised_labels = labels
        identity_kl = variational_class_prior_kl(model, output, labels, anchor_mask).mean()
        state_kl = gaussian_kl(output["state_mean"], output["state_logvar"]).mean()
        hierarchy = counts.new_zeros(())
        if len(model.registry.parents) > 1:
            if not n_non_anchor:
                hierarchy = F.nll_loss(output["parent_log_probs"], model.parent_index[labels])
            elif n_anchor:
                hierarchy = F.nll_loss(
                    output["parent_log_probs"][rows["anchor"]], model.parent_index[labels[rows["anchor"]]]
                )
        if config.factorization_mode == "parent_conditional_covariance":
            factorization_group = model.parent_index[labels]
            factorization = conditional_cross_covariance_penalty(
                output["identity"],
                output["state"],
                factorization_group,
                minimum_group_size=max(3, config.min_group_size // 4),
            )
        elif config.factorization_mode == "donor_class_conditional_covariance":
            factorization_group = donor_ids * model.registry.n_classes + labels
            factorization = conditional_cross_covariance_penalty(
                output["identity"],
                output["state"],
                factorization_group,
                minimum_group_size=max(3, config.min_group_size // 4),
            )
        else:
            factorization = cross_covariance_penalty(output["identity"], output["state"])
        perturbed = model.forward_identity(perturb_counts(counts, config), sample=False)
        consistency = symmetric_kl(output["class_logits"], perturbed["class_logits"]).mean()
        transition_regularizer = counts.new_zeros(())
        if config.supervision_mode == "transition":
            identity = torch.eye(model.registry.n_classes, device=counts.device)
            transition_regularizer = (output["transition"] - identity).abs().mean()
        adapter_regularizer = output["adapter_correction"].square().mean()
        distillation = counts.new_zeros(())
        distillation_count = 0
        if config.use_distillation and teacher_probability is not None:
            teacher = teacher_probability.clamp_min(1.0e-8)
            student_log = F.log_softmax(output["class_logits"], dim=-1)
            per_cell_distillation = F.kl_div(
                student_log, teacher, reduction="none"
            ).sum(dim=-1)
            if config.distillation_scope == "ambiguous_adjacent_top2":
                top = output["class_probability"].topk(2, dim=-1)
                margin = top.values[:, 0] - top.values[:, 1]
                adjacent = (
                    model.energy_head.label_graph[top.indices[:, 0], top.indices[:, 1]]
                    > 0
                )
                boundary_mask = adjacent & (
                    margin <= config.distillation_boundary_margin
                )
            else:
                boundary_mask = model.energy_head.label_graph[labels].sum(dim=-1) > 0
            if boundary_mask.any():
                distillation = per_cell_distillation[boundary_mask].mean()
                distillation_count = int(boundary_mask.sum().item())
        donor = counts.new_zeros(())
        if config.donor_generalization == "group_dro":
            donor = group_dro_penalty(
                supervised_per_cell,
                supervised_labels,
                supervised_donor_ids,
                model.registry.n_classes,
                max(3, config.min_group_size // 4),
            )
        elif config.donor_generalization == "vrex":
            donor = vrex_penalty(supervised_per_cell, supervised_donor_ids)
        elif config.donor_generalization == "fishr":
            donor = fishr_style_penalty(
                output["class_logits"],
                labels,
                donor_ids,
                anchor_mask,
                model.registry.n_classes,
                max(3, config.min_group_size // 4),
            )
        elif config.donor_generalization == "sinkhorn":
            donor = conditional_sinkhorn_penalty(
                output["identity"],
                labels,
                donor_ids,
                model.registry.n_classes,
                max(3, config.min_group_size // 4),
            )
        warmup = min(1.0, (epoch + 1) / max(config.warmup_epochs, 1))
        task_losses = {
            "identity": config.supervised_weight * supervised,
            "generative": config.reconstruction_weight * reconstruction.mean()
            + warmup * config.identity_kl_weight * identity_kl
            + warmup * config.state_kl_weight * state_kl,
            "structure": config.hierarchy_weight * hierarchy
            + config.factorization_weight * factorization
            + config.consistency_weight * consistency
            + config.transition_weight * transition_regularizer
            + config.adapter_weight * adapter_regularizer
            + config.router_balance_weight * output["router_balance_penalty"],
            "generalization": config.donor_weight * donor
            + config.distillation_weight * distillation,
        }
        total = sum(task_losses.values())
        parts = {
            "total": total.detach(),
            "supervised": supervised.detach(),
            "reconstruction": reconstruction.mean().detach(),
            "identity_variational_kl": identity_kl.detach(),
            "state_kl": state_kl.detach(),
            "hierarchy": hierarchy.detach(),
            "factorization": factorization.detach(),
            "consistency": consistency.detach(),
            "transition_regularizer": transition_regularizer.detach(),
            "adapter_regularizer": adapter_regularizer.detach(),
            "router_balance": output["router_balance_penalty"].detach(),
            "distillation": distillation.detach(),
            "donor_generalization": donor.detach(),
        }
        return LossBundle(
            total=total,
            task_losses=task_losses,
            parts=parts,
            counts={
                "batch_cells": int(len(labels)),
                "trusted_anchor_cells": n_anchor,
                "non_anchor_cells": n_non_anchor,
                "partial_label_cells": (candidate_mask.sum(dim=1) < model.registry.n_classes).sum(),
                "boundary_distillation_cells": distillation_count,
            },
        )


else:

    class GeneralizedCvaeModel:  # pragma: no cover
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise PureCvaeError("PyTorch is required for generalized CVAE execution.")


    def _torch_required(*_args: Any, **_kwargs: Any) -> Any:  # pragma: no cover
        raise PureCvaeError("PyTorch is required for generalized CVAE execution.")


    generalized_cvae_loss = _torch_required


def average_state_dicts(states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not states:
        raise PureCvaeError("Cannot average an empty checkpoint sequence.")
    result: dict[str, Any] = {}
    for key in states[0]:
        values = [state[key] for state in states]
        if hasattr(values[0], "is_floating_point") and values[0].is_floating_point():
            result[key] = sum(value.float() for value in values) / len(values)
        else:
            result[key] = values[0].clone()
    return result
