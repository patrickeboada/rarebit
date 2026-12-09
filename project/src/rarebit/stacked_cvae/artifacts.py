"""Artifact checksums, atomic JSON writes, and progress events."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np

from rarebit.logs import log  # noqa: F401 - re-exported for harness.py and training.py


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x),
        )
        + "\n"
    )
    os.replace(temporary, path)
