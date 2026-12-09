import logging
import os
from contextlib import contextmanager

import pytest

# keep the tests light and repeatable on any machine: few threads, and the CPU unless a test names a device
os.environ.setdefault("RAREBIT_TORCH_THREADS", "2")
os.environ.setdefault("RAREBIT_DEVICE", "cpu")


@contextmanager
def logged():
    """The messages of the rarebit logger while the block runs (it may not propagate to the root logger)."""
    from rarebit.logs import LOGGER

    lines, level = [], LOGGER.level

    class Keep(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = Keep()
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        LOGGER.removeHandler(handler)
        LOGGER.setLevel(level)


@pytest.fixture
def threads():
    """Put torch's CPU thread count back after a test that changes it."""
    import torch

    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="session")
def toy_adata():
    from rarebit.toy import make_toy_anndata

    return make_toy_anndata(n_donors=8, cells_per_class=20, n_classes=4, n_genes=150, seed=1)


@pytest.fixture(scope="session")
def toy_contract(toy_adata, tmp_path_factory):
    from rarebit.prepare import prepare_dataset

    out = tmp_path_factory.mktemp("data") / "toy"
    return prepare_dataset(toy_adata, out, label_key="cell_type", donor_key="donor",
                           parent_by_class=toy_adata.uns["toy_parents"],
                           marker_programs=toy_adata.uns["toy_markers"])


TRAIN_ARGS = ["--device", "cpu", "--epochs", "2", "--gene-budget", "100", "--batch-size", "128",
              "--no-stress", "--reduced-comparators", "--smoke"]


@pytest.fixture(scope="session")
def smoke_runs(toy_contract, tmp_path_factory):
    """Two one-fold training runs on the toy dataset (different gene budgets), as a small library."""
    from rarebit import harness

    root = tmp_path_factory.mktemp("runs")
    runs = {}
    for name, extra in {"a": [], "b": ["--gene-budget", "120"]}.items():
        runs[name] = root / name
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(runs[name])] + TRAIN_ARGS + extra)
    return runs
