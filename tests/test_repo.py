"""The repository: no machine-specific paths, the old module names, the recorded commit and the worked example."""

import fnmatch
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


# The release carries no machine-specific paths.


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"/home/|/Users/|Desktop|/datadrive|(?<![\w<])\.[a-z]+_(?:artifacts|staging)\b"
                       r"|nie[0-9]\b|\.uci\.edu")
SUFFIXES = {"", ".py", ".sh", ".json", ".csv", ".md", ".toml", ".yml", ".yaml", ".cfg", ".txt", ".sha256", ".ipynb",
            ".html"}


def ignored_folder(relative, patterns):
    """Whether a path lies in a folder that .gitignore names (a pattern ending in /), as in git: a pattern with no other
    / matches a folder at any depth, one with a / matches from the repository root, and the last matching pattern
    decides, so a later !pattern takes a folder back."""
    parts, ignored = relative.parts[:-1], False
    for pattern in patterns:
        name = pattern.removeprefix("!")
        if "/" in name:
            n = name.count("/") + 1
            hit = any(fnmatch.fnmatch("/".join(parts[:k]), name) for k in range(n, len(parts) + 1))
        else:
            hit = any(fnmatch.fnmatch(part, name) for part in parts)
        if hit:
            ignored = not pattern.startswith("!")
    return ignored


def release_files():
    """The repository's own files, not the outputs of the quick start or the demo (which record absolute paths on
    purpose): with git, the tracked files and new ones it does not ignore; without git (an unpacked archive), every
    file outside the folders .gitignore names."""
    if (ROOT / ".git").exists():
        try:
            listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                                    capture_output=True, check=True).stdout.decode()
            return [ROOT / name for name in listed.split("\0") if name]
        except (OSError, subprocess.CalledProcessError):
            pass  # no git program: fall back to .gitignore's folders
    gitignore = ROOT / ".gitignore"
    lines = gitignore.read_text().splitlines() if gitignore.exists() else []
    patterns = [line.strip().strip("/") for line in lines if line.strip().endswith("/") and not line.startswith("#")]
    return [p for p in ROOT.rglob("*") if p.is_file() and not ignored_folder(p.relative_to(ROOT), patterns)]


def test_no_internal_paths():
    files = [p for p in release_files() if p.is_file() and p.suffix in SUFFIXES and ".pytest_cache" not in p.parts]
    assert files
    this = Path(__file__).resolve()  # this file lists the patterns once, in FORBIDDEN
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in files for i, line in enumerate(p.read_text().splitlines(), 1)
            if FORBIDDEN.search(line) and not (p.resolve() == this and line.startswith("FORBIDDEN = "))]
    assert not hits, hits


# The historically named modules stay importable: their names give the same objects as the modules the code moved to,
# and the record labels written into outputs keep their values.


OLD = ["stacked_cvae_v2", "rare_tissue_cvae", "cvae_qualification", "calibrated_cvae_stack", "generalized_cvae",
       "pure_cvae_identity"]


@pytest.mark.parametrize("old", OLD)
def test_old_module_names_give_the_moved_objects(old):
    module = importlib.import_module(f"rarebit.{old}")
    names = [n for n in dir(module) if not n.startswith("_")]
    assert names
    for name in names:
        obj = getattr(module, name)
        if callable(obj):  # looked up under its own name: a stub can re-export an alias (stable_json_hash)
            home = obj.__module__
            assert home != f"rarebit.{old}" and getattr(importlib.import_module(home), obj.__name__) is obj


def test_record_labels_keep_their_values():
    from rarebit import genes, nb_cvae, stacking, temperature, thresholds

    assert temperature.SCHEMA_VERSION == "rarebit.stacked_cvae_v2.v1"
    assert stacking.SCHEMA_VERSION == "rarebit.calibrated_cvae_stack.v2"
    assert thresholds.SCHEMA == genes.SCHEMA == "rarebit.rare_tissue_cvae.v3"
    assert nb_cvae.SCHEMA_VERSION == "rarebit.generalized_cvae.v2"


# The commit recorded in run records and model folders.


def _git(path, *args):
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=path, check=True,
                   capture_output=True)


def test_commit_only_from_rarebits_own_checkout(tmp_path, monkeypatch):
    import rarebit.provenance as prov

    monkeypatch.delenv("RAREBIT_COMMIT", raising=False)
    repo = tmp_path / "repo"
    (repo / "project" / "src" / "rarebit").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = \"rarebit\"\n")
    (repo / "lib" / "site-packages" / "rarebit").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(prov, "PACKAGE", repo / "project" / "src" / "rarebit")
    assert prov.provenance()["commit"] == head
    # an installed copy inside some other repository: that repository's commit is not rarebit's
    monkeypatch.setattr(prov, "PACKAGE", repo / "lib" / "site-packages" / "rarebit")
    record = prov.provenance()
    assert record["commit"] is None and record["uncommitted_changes"] is None
    # a copy in the same place in another project's repository (project/src is a common layout): not rarebit's commit
    (repo / "pyproject.toml").write_text("[project]\nname = \"another-project\"\n")
    monkeypatch.setattr(prov, "PACKAGE", repo / "project" / "src" / "rarebit")
    assert prov.provenance()["commit"] is None
    monkeypatch.setenv("RAREBIT_COMMIT", "abc123")
    assert prov.provenance()["commit"] == "abc123"


def test_a_failed_status_call_records_no_clean_state(monkeypatch):
    import rarebit.provenance as prov

    monkeypatch.setattr(prov, "_own_checkout", lambda: True)
    monkeypatch.setattr(prov, "_git", lambda *args: "abc" if args[0] == "rev-parse" else None)
    record = prov.provenance()
    assert record["commit"] == "abc" and record["uncommitted_changes"] is None


def test_code_hash_follows_only_rarebit(tmp_path):
    """An installed rarebit sits next to numpy and torch; the code hash must not walk into them."""
    from rarebit.provenance import source_dependency_hashes

    layout = {"rarebit": {"__init__.py": "", "a.py": "import numpy\nfrom rarebit import b\n", "b.py": "x = 1\n"},
              "numpy": {"__init__.py": "import os\n"}}
    for pkg, files in layout.items():
        (tmp_path / pkg).mkdir()
        for name, text in files.items():
            (tmp_path / pkg / name).write_text(text)
    hashes = source_dependency_hashes(tmp_path, [tmp_path / "rarebit" / "a.py"])
    assert sorted(hashes) == ["rarebit/__init__.py", "rarebit/a.py", "rarebit/b.py"]


# The rare-type demo (examples/rare_type_demo): its data and dataset are built as its README says.


DEMO = Path(__file__).resolve().parents[1] / "examples" / "rare_type_demo"


def test_demo_data_and_prepare(tmp_path):
    from rarebit.cli import _prepare, _prepare_parser

    subprocess.run([sys.executable, str(DEMO / "simulate.py")], cwd=tmp_path, check=True, capture_output=True)
    config = json.loads((DEMO / "config.json").read_text())
    settings = dict(config["prepare"], input=tmp_path / config["prepare"]["input"],
                    output_dir=tmp_path / config["prepare"]["output_dir"],
                    parents=str(tmp_path / config["prepare"]["parents"]),
                    markers=str(tmp_path / config["prepare"]["markers"]))
    blank = ["--input", "-", "--output-dir", "-", "--label-key", "-", "--donor-key", "-"]
    s = vars(_prepare_parser().parse_args(blank))
    s.update(settings)
    contract = json.loads(_prepare(settings=s).read_text())
    assert contract["n_units"] == 8 and "rare" in contract["classes"] and "unseen" in contract["classes"]
    assert contract["parent_by_class"]["similar_a"] == contract["parent_by_class"]["similar_b"] == "similar"
    assert "--withheld-class" in config["train"]["flags"]


def test_demo_rare_count_option(tmp_path):
    import anndata as ad

    subprocess.run([sys.executable, str(DEMO / "simulate.py"), "--rare-per-donor", "3"], cwd=tmp_path, check=True,
                   capture_output=True)
    assert (ad.read_h5ad(tmp_path / "demo" / "data.h5ad").obs.cell_type == "rare").sum() == 24
    too_few = subprocess.run([sys.executable, str(DEMO / "simulate.py"), "--rare-per-donor", "2"], cwd=tmp_path,
                             capture_output=True, text=True)
    assert too_few.returncode != 0 and "at least 3" in too_few.stderr
