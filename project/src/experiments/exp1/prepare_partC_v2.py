#!/usr/bin/env python3
"""Experiment 1, Part C: `nbcvae prepare` (1.1.0) with the atlas's stroma prepare settings (its config's prepare block),
unchanged except: input, output_dir, name, layer (the combined file holds counts in X), condition_key = "condition"
and keep_obs. Same as prepare_partC.py with the name and traced columns as arguments.
Usage: python -I prepare_partC_v2.py --src SRC --config CONFIG --input H5AD --output-dir DIR --name NAME
       --keep-obs C ...
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--keep-obs", nargs="+", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from nbcvae import cli

    block = json.loads(a.config.read_text())["prepare"]
    s = dict(vars(cli._prepare_parser().parse_args(["--input", "-", "--output-dir", "-", "--label-key", "-",
                                                     "--donor-key", "-"])))
    s.update(block)
    s.update(input=a.input, output_dir=a.output_dir, name=a.name, layer=None, condition_key="condition",
             keep_obs=list(a.keep_obs))
    shown = {k: (str(v) if isinstance(v, Path) else v) for k, v in s.items() if k != "markers"}
    print(json.dumps(shown, indent=1, default=str), flush=True)
    path = cli._prepare(settings=s)
    print(f"contract: {path}", flush=True)


if __name__ == "__main__":
    main()
