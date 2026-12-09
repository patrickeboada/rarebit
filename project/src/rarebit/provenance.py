"""Provenance of written model files, and a lossless JSON encoding for fitted calibrations.

provenance() records the package version, the git commit and whether the package's files had uncommitted changes
(when the package sits in rarebit's own git checkout; otherwise RAREBIT_COMMIT from the environment, else
None), and a hash of the package's Python source. The source hash identifies the code even when it was copied
without git.

encode / decode turn nested dicts, lists, tuples, numpy arrays and numpy scalars into JSON and back without
loss: floats are written by json with repr (exact for float64), arrays keep their dtype and shape, and dicts
with non-string keys keep their key types. same compares two such objects exactly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rarebit.stacked_cvae.artifacts import digest as sha256  # the SHA-256 of a file

PACKAGE = Path(__file__).resolve().parent


def source_hash() -> str:
    """SHA-256 over every .py file of the package (relative path and content, sorted by path)."""
    h = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        h.update(str(path.relative_to(PACKAGE)).encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=PACKAGE, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _own_checkout() -> bool:
    """Whether the package sits in rarebit's own git checkout (project/src/rarebit under the root of a repository
    whose pyproject.toml names the project rarebit), not in a copy or an installed package inside some other
    repository."""
    top = _git("rev-parse", "--show-toplevel")
    if top is None:
        return False
    root = Path(top).resolve()
    if PACKAGE.resolve() != root / "project" / "src" / "rarebit" or not (root / "pyproject.toml").is_file():
        return False
    return re.search(r'^name\s*=\s*"rarebit"\s*$', (root / "pyproject.toml").read_text(), re.M) is not None


def provenance() -> dict:
    from rarebit import __version__

    commit = _git("rev-parse", "HEAD") if _own_checkout() else None
    dirty = None
    if commit:
        status = _git("status", "--porcelain", "--", str(PACKAGE))
        dirty = None if status is None else bool(status)
    else:
        commit = os.environ.get("RAREBIT_COMMIT")
    return dict(package_version=__version__, commit=commit, uncommitted_changes=dirty, source_sha256=source_hash())


def encode(x):
    """A JSON-ready copy of x that decode turns back into an object same as x."""
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return {"__ndarray__": [encode(v) for v in x.ravel().tolist()], "dtype": "object", "shape": list(x.shape)}
        return {"__ndarray__": x.ravel().tolist(), "dtype": x.dtype.str, "shape": list(x.shape)}
    if isinstance(x, np.generic):
        return {"__npscalar__": x.item(), "dtype": x.dtype.str}
    if isinstance(x, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in x):
            return {k: encode(v) for k, v in x.items()}
        return {"__dict__": [[encode(k), encode(v)] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {"__tuple__": [encode(v) for v in x]}
    if isinstance(x, list):
        return [encode(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError(f"cannot encode {type(x).__name__}")


def decode(x):
    if isinstance(x, list):
        return [decode(v) for v in x]
    if not isinstance(x, dict):
        return x
    if "__ndarray__" in x:
        shape = tuple(x["shape"])
        if x["dtype"] == "object":
            out = np.empty(len(x["__ndarray__"]), dtype=object)
            out[:] = [decode(v) for v in x["__ndarray__"]]
            return out.reshape(shape)
        return np.asarray(x["__ndarray__"], dtype=np.dtype(x["dtype"])).reshape(shape)
    if "__npscalar__" in x:
        return np.dtype(x["dtype"]).type(x["__npscalar__"])
    if "__dict__" in x:
        return {_hashable(decode(k)): decode(v) for k, v in x["__dict__"]}
    if "__tuple__" in x:
        return tuple(decode(v) for v in x["__tuple__"])
    return {k: decode(v) for k, v in x.items()}


def _hashable(k):
    return tuple(_hashable(v) for v in k) if isinstance(k, list) else k


def dumps(x) -> str:
    return json.dumps(encode(x), indent=0, allow_nan=True)


def loads(text: str):
    return decode(json.loads(text))


def same(a, b) -> bool:
    """Exact equality of nested objects: same types, keys, key order, array dtypes, shapes and values (NaN = NaN)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype == object:
            return all(same(u, v) for u, v in zip(a.ravel(), b.ravel()))
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


# stable hashes, the code hash of an entry point's imports, and fit genealogy records

def stable_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def audit_fit_genealogy(outer_donor: str, records: Sequence[Mapping[str, Any]],
                        *, forbidden_donors: Sequence[str] = ()) -> dict[str, Any]:
    """Check that no fit record, or any record it was built from, used the held-out or forbidden donors."""
    forbidden = {str(outer_donor), *map(str, forbidden_donors)}
    visited = []
    def visit(record):
        if 'fit_donors' not in record:
            raise ValueError("An upstream record lacks fit_donors.")
        exposed = forbidden & set(map(str, record['fit_donors']))
        if exposed:
            raise ValueError(f"Upstream donor exposure: {sorted(exposed)} in {record.get('role')}.")
        visited.append(record.get('hash', stable_hash(record)))
        for parent in record.get('parents', []):
            visit(parent)
    for record in records:
        visit(record)
    return dict(passed=True, outer_donor=str(outer_donor), forbidden=sorted(forbidden),
                n_records=len(visited), genealogy_hash=stable_hash(visited))


def fit_record(role: str, donors: Sequence[str], *, parents=(), **metadata) -> dict[str, Any]:
    result = dict(role=role, fit_donors=sorted(set(map(str, donors))), parents=list(parents), **metadata)
    result['hash'] = stable_hash(result)
    return result


def source_dependency_hashes(root, entrypoints, packages=("rarebit",)):
    """SHA-256 of every source file of packages (under root) that the entry points import, found by parsing
    (nothing is imported). Other packages under root, such as numpy next to an installed rarebit, are not followed."""
    import ast
    import hashlib
    from pathlib import Path

    root = Path(root).resolve()
    pending = [Path(p).resolve() for p in entrypoints]
    result = {}

    def enqueue_module(parts):
        if not parts or parts[0] not in packages:
            return
        # Python executes each existing package initializer along the path.
        for size in range(1, len(parts) + 1):
            initializer = root.joinpath(*parts[:size], "__init__.py")
            if initializer.is_file():
                pending.append(initializer)
        if parts:
            module = root.joinpath(*parts).with_suffix(".py")
            if module.is_file():
                pending.append(module)

    while pending:
        path = pending.pop()
        relative = str(path.relative_to(root))
        if relative in result:
            continue
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        package = list(path.parent.relative_to(root).parts)
        enqueue_module(package)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    enqueue_module(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.level > len(package):
                    continue
                base = package[: len(package) - node.level + 1] if node.level else []
                if node.module:
                    base = base + node.module.split(".")
                enqueue_module(base)
                for alias in node.names:
                    if alias.name != "*":
                        enqueue_module(base + [alias.name])
    return dict(sorted(result.items()))
