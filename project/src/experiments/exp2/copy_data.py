#!/usr/bin/env python3
"""Copy Experiment 1's datasets, except the 0.1% sets, here (gate E-b).

Reads only Experiment 1's data/ folder. A listing of that folder (relative path, size, modification time in ns) is
taken before and after; the gate needs them identical. Each copied contract keeps every field except an absolute
`counts_path`, which is pointed at the copy. The copy's counts SHA-256 must equal the contract's `counts_sha256`.

Usage: python copy_data.py   (on <LAB_SERVER>; writes data/ and results/gate_E-b.json under the Experiment 2 folder)
"""
import hashlib
import json
import shutil
from pathlib import Path

SRC = Path("<DATA_ROOT>/rarebit_exp1_20261124/data")
EXP2 = Path("<DATA_ROOT>/rarebit_exp2_20261124")
DST = EXP2 / "data"
PART_A = [f"partA_variants/g2_nb_noise00_s{s}_c3000__Common_A__p{p}" for s in (41, 42)
          for p in ("2.5", "1.0", "0.5", "0.25")]
PART_B = ["partB/citeseq_clean", "partB/citeseq_noise20"]


def listing(root):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in root.rglob("*") if p.is_file())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    before = listing(SRC)
    (EXP2 / "results").mkdir(parents=True, exist_ok=True)
    (EXP2 / "results" / "exp1_data_listing_before.json").write_text(json.dumps(before))
    sets = []
    for rel in PART_A + PART_B:
        src, dst = SRC / rel, DST / Path(rel).name
        if dst.exists():
            raise SystemExit(f"{dst} exists; refusing to overwrite")
        shutil.copytree(src, dst)
        contract_path = dst / "dataset_contract.json"
        contract = json.loads(contract_path.read_text())
        changed = None
        if Path(contract["counts_path"]).is_absolute():
            changed = dict(old=contract["counts_path"], new=str(dst / "counts.h5ad"))
            contract["counts_path"] = changed["new"]
            contract_path.write_text(json.dumps(contract, indent=2) + "\n")
        counts = Path(contract["counts_path"])
        counts = counts if counts.is_absolute() else dst / counts
        digest = sha256(counts)
        sets.append(dict(set=dst.name, source=str(src), counts=str(counts), counts_sha256=digest,
                         contract_sha256=contract["counts_sha256"], equal=digest == contract["counts_sha256"],
                         counts_path_changed=changed))
    shutil.copy2(SRC / "partA_variants" / "titration_manifest.csv", DST / "titration_manifest.csv")
    after = listing(SRC)
    gate = dict(sets=sets, all_counts_equal=all(s["equal"] for s in sets), n_sets=len(sets),
                exp1_listing_files=len(before), exp1_listing_unchanged=before == after)
    gate["passed"] = gate["all_counts_equal"] and gate["exp1_listing_unchanged"] and len(sets) == 10
    (EXP2 / "results" / "gate_E-b.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: v for k, v in gate.items() if k != "sets"}))


if __name__ == "__main__":
    main()
