"""Explicit inputs to member fitting, independent of command-line parsing."""

from __future__ import annotations
from dataclasses import dataclass, fields
from pathlib import Path

from rarebit.devices import AUTO


@dataclass(frozen=True)
class TrainingOptions:
    """Settings shared by every member in one run; the data and code hashes identify the fit cache."""

    output_dir: Path
    source_sha256: str
    code_hash: str
    device: str = AUTO  # rarebit.devices; rarebit train passes the device it resolved
    epochs: int = 25
    batch_size: int = 2048
    gene_budget: int = 1000
    resume: bool = False

    @classmethod
    def from_namespace(cls, namespace) -> TrainingOptions:
        """The fields, taken from parsed command-line arguments."""
        return cls(
            **{field.name: getattr(namespace, field.name) for field in fields(cls)}
        )
