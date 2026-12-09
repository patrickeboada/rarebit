"""Neighbor vote for cells the calibrated release withholds (rarebit vote).

Each withheld cell takes the majority released call among its neighbors in the embedding's nearest-neighbor graph
(scanpy's connectivities, 15 neighbors by default; the graph is symmetric, so a cell also counts the cells that have
it among their 15), counting only calls under the cell's parent candidate; with no such neighbor, the model's top call
stands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rarebit.errors import InputError, MismatchError, MissingInputError


def vote(W, released, call, parent_candidate, parent):
    """Majority released call among graph neighbors under the cell's parent candidate.

    W is a sparse neighbor graph over the cells, released marks the released cells, call is the model's top call
    per cell, parent_candidate is the release's parent candidate per cell (empty if none), and parent maps each
    class to its parent group. Returns each cell's label and where it came from.
    """
    final = call.copy().astype(object)
    source = np.where(released, "released", "").astype(object)
    for i in np.flatnonzero(~released):
        nb = W.indices[W.indptr[i]:W.indptr[i + 1]]
        nb = nb[released[nb]]
        pc = parent_candidate[i]
        if isinstance(pc, str) and pc:
            nb = nb[[parent.get(call[j]) == pc for j in nb]]
        if len(nb):
            final[i], source[i] = pd.Series(call[nb]).value_counts().index[0], "neighbor-supported"
        else:
            source[i] = "model top call"
    return final, source


def knn_graph(embedding, n_neighbors=15, random_state=0):
    """The nearest-neighbor graph scanpy builds on an embedding (one row per cell), with UMAP weights."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(np.zeros((embedding.shape[0], 1), dtype=np.float32))
    a.obsm["X_embedding"] = np.asarray(embedding)
    sc.pp.neighbors(a, use_rep="X_embedding", n_neighbors=n_neighbors, random_state=random_state)
    return a.obsp["connectivities"].tocsr()


def vote_run(run_dir, embedding, cells, *, method="global_former_raw", n_neighbors=15, contract=None):
    """Label every cell of a finished rarebit train run, filling withheld calls by neighbor vote.

    embedding holds one row per entry of cells (the cell names, in the same order). contract is the run's
    dataset_contract.json (default: the one its run_contract.json records; give it when the dataset has moved).
    Returns a DataFrame indexed by cell with the model call, its resolution, the final label and its source.
    """
    from rarebit.stacked_cvae.datasets import contract_hash
    from rarebit.stacked_cvae.evaluation import read_predictions

    run_dir = Path(run_dir)
    settings = json.loads((run_dir / "run_contract.json").read_text())
    if contract is None:
        contract = Path(settings["dataset_contract"])
        if not contract.is_file():
            raise MissingInputError(f"{contract}, the dataset contract {run_dir / 'run_contract.json'} records, does "
                                    "not exist: if the dataset was moved, give its new location (--contract)")
    contract = json.loads(Path(contract).read_text())
    recorded = settings.get("contract_hash")  # runs trained before it was recorded lack it
    if recorded is not None and recorded != contract_hash(contract):
        raise MismatchError(f"the dataset contract's classes, parent groups or marker programs differ from those "
                            f"{run_dir} was trained with")
    parent = contract["parent_by_class"]
    # names as written: cells, classes or parent groups such as "0001" or "NA" are not numbers or missing values
    pred = read_predictions(run_dir / "predictions.csv.gz",
                            usecols=["cell_barcode", "method", "scenario", "prediction", "resolution",
                                     "parent_candidate"])
    methods = sorted(set(pred.method))
    if method not in methods:
        raise InputError(f"method {method!r} is not in {run_dir / 'predictions.csv.gz'}; its methods: {methods}")
    g = pred[(pred.method == method) & (pred.scenario == "clean")].set_index("cell_barcode")
    cells = pd.Index(cells).astype(str)
    if not g.index.is_unique or set(g.index) != set(cells):
        raise InputError("The embedding's cells must be exactly the run's predicted cells.")
    g = g.reindex(cells)
    released = (g.resolution == "broad_identity").to_numpy()
    call = g.prediction.astype(str).to_numpy()
    final, source = vote(knn_graph(embedding, n_neighbors), released, call, g.parent_candidate.to_numpy(), parent)
    return pd.DataFrame({"model_call": call, "resolution": g.resolution.to_numpy(), "label": final,
                         "label_source": source}, index=cells)
