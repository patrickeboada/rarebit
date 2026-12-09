"""The marker-first gene panel, chosen from training cells only."""

from __future__ import annotations
import hashlib
from typing import Sequence

import numpy as np

from rarebit.provenance import stable_hash

# record label kept from the module's old name, rare_tissue_cvae
SCHEMA = "rarebit.rare_tissue_cvae.v3"


def select_gene_panel(counts, genes: Sequence[str], train_indices, labels,
                      donors, classes, *, budget=1000, allowed=None,
                      preserve_markers=True, minimum_detected_cells=2, marker_programs=None):
    """The marker-first gene panel, from training cells only.

    Marker genes (at most a third of budget), the most variable genes, genes that separate each class and each
    pair of similar classes, then more variable genes up to budget."""
    from scipy import sparse
    train = np.asarray(train_indices, dtype=int)
    if not len(train) or len(set(train.tolist())) != len(train):
        raise ValueError("Training indices must be nonempty and unique.")
    names = np.asarray(genes, dtype=str)
    if len(set(names)) != len(names) or counts.shape[1] != len(names):
        raise ValueError("Gene registry is ambiguous.")
    eligible = np.ones(len(names), bool) if allowed is None else np.asarray(allowed, bool)
    if eligible.shape != (len(names),) or not eligible.any():
        raise ValueError("Invalid eligible-gene universe.")
    x = sparse.csr_matrix(counts[train], dtype=np.float32)
    detected = np.asarray((x > 0).sum(axis=0)).ravel()
    eligible &= detected >= minimum_detected_cells
    library = np.asarray(x.sum(axis=1)).ravel()
    normalized = x.multiply((1e4 / np.maximum(library, 1))[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean ** 2, 0)
    global_score = variance / np.maximum(mean, .05)
    global_score[~eligible] = -np.inf
    local_labels = np.asarray(labels)[train]
    local_donors = np.asarray(donors)[train]
    groups = sorted(set(zip(local_donors.tolist(), local_labels.tolist())))
    lookup = {g: i for i, g in enumerate(groups)}
    codes = np.asarray([lookup[g] for g in zip(local_donors.tolist(), local_labels.tolist())])
    sizes = np.bincount(codes, minlength=len(groups))
    membership = sparse.csr_matrix((1 / np.maximum(sizes[codes], 1), (codes, np.arange(len(train)))),
                                   shape=(len(groups), len(train)))
    profiles = np.asarray((membership @ normalized).toarray())
    # Across-donor medians prevent a large donor from defining a class program.
    class_profiles = []
    for c in range(len(classes)):
        rows = [i for i, g in enumerate(groups) if g[1] == c and sizes[i] >= 3]
        class_profiles.append(np.median(profiles[rows], axis=0) if rows else np.zeros(len(names)))
    class_profiles = np.asarray(class_profiles)
    contrast = class_profiles - np.median(class_profiles, axis=0)
    class_score = np.abs(contrast)
    class_score[:, ~eligible] = -np.inf
    programs = {k: (v.split() if isinstance(v, str) else list(v))
                for k, v in ({} if marker_programs is None else marker_programs).items()}
    marker_set = {g for v in programs.values() for g in v}
    protected = np.flatnonzero(eligible & np.isin(names, list(marker_set))) if preserve_markers else np.array([], int)
    cap = min(int(budget), int(eligible.sum()))
    if cap < 2:
        raise ValueError("Too few detectable training genes.")
    # markers fill at most a third of the panel
    protected = protected[np.argsort(-detected[protected], kind='stable')][:min(len(protected), cap // 3)]
    selected = list(map(int, protected))
    global_order = np.argsort(-global_score, kind='stable')
    selected.extend(int(i) for i in global_order[:max(1, cap // 2)] if eligible[i])
    quota = max(1, int(.3 * cap) // len(classes))
    for c in range(len(classes)):
        selected.extend(int(i) for i in np.argsort(-class_score[c], kind='stable')[:quota] if eligible[i])
    # genes separating each class from its most similar class
    norms = np.linalg.norm(class_profiles, axis=1)
    similarity = (class_profiles @ class_profiles.T) / np.maximum(norms[:, None] * norms[None, :], 1e-8)
    np.fill_diagonal(similarity, -np.inf)
    edges = sorted({tuple(sorted((c, int(np.argmax(similarity[c]))))) for c in range(len(classes))})
    edge_quota = max(1, int(.2 * cap) / max(len(edges), 1))
    for a, b in edges:
        score = np.abs(class_profiles[a] - class_profiles[b])
        score[~eligible] = -np.inf
        selected.extend(int(i) for i in np.argsort(-score, kind='stable')[:int(edge_quota)] if eligible[i])
    selected = list(dict.fromkeys(selected))
    seen = set(selected)
    selected.extend(int(i) for i in global_order if eligible[i] and int(i) not in seen)
    final = np.asarray(selected[:cap], int)
    audit = dict(schema=SCHEMA, selection='train_only_logcount_variance_class_boundary_marker_union',
                 input_genes=len(names), eligible_genes=int(eligible.sum()), selected_genes=len(final),
                 train_cells=len(train), train_donors=sorted(set(map(str, local_donors))),
                 protected_markers=names[protected].tolist(), marker_program_hash=stable_hash(programs),
                 panel_sha256=hashlib.sha256('\n'.join(names[final]).encode()).hexdigest(),
                 marker_availability=[
                     dict(gene=g, in_input=g in set(names),
                          eligible=bool(eligible[np.flatnonzero(names == g)[0]]) if g in set(names) else False,
                          selected=g in set(names[final]))
                     for g in sorted(marker_set)])
    return final, audit
