# Provenance

Where the code came from, and how each step was checked. The full record (per-file hashes, the removed definitions
and every comparison) is kept with the development history, which is not part of this repository.

## nbcvae 0.1.0 (16 Oct 2026)

0.1.0 was the code that trained and read out the cell-type labels of a single-cell atlas, cut down to what that
pipeline runs:

- Definitions that nothing reachable refers to were removed (static analysis); the kept code was copied verbatim, with
  its imports renamed to the package. The harness takes an argument list and hashes only the package's own files.
- Study-specific defaults (an earlier annotation's classes and a default marker list) were removed. The harness always
  passed the dataset's classes, parent groups and marker programs, so training never used them.
- New: the command line, `prepare` (the dataset builder, generalized), the library readout, the neighbor vote and the
  toy data.

Checks, on CPU with the versions of `environment.yml`: trained on synthetic data with every member family and stress
scenario, the original code and 0.1.0 gave identical predictions, tables and records. On the atlas's saved runs, 0.1.0
reproduced the atlas's stored calls, probabilities and release for every cell, and its member selection in every fold;
restored members replayed their saved predictions exactly. Not checked: retraining the atlas models (on a GPU,
refits are not bit-identical).

## Rarebit 1.2.0.dev0 (3 Dec 2026)

The source was `nbcvae` 1.1.0 plus release for any classifier, the MLP development arms, and saved models (`export`,
`predict`). A script replaced `nbcvae` with `rarebit` and `NBCVAE_` with `RAREBIT_` in every code, test and config
file; a notebook with stored results and six study-specific run configurations were left out, and the MIT License was
added.

Checks, on CPU with Python 3.10 and the versions of `environment.yml`: rarebit's test suite passed, also from an
installed wheel (nbcvae's passed but for the test of the left-out notebook). The README quick start plus `export` and
`predict` on the toy data wrote the same 4,700 files under both names, with every prediction table, probability array,
checkpoint tensor and saved MLP weight identical (records differ only in names, code hashes and timings). `rarebit
predict` with a model folder written by `nbcvae export` gave that run's own calls. Not checked: training on a GPU,
or Python other than 3.10. (The tests have since also run with the lower bounds in `pyproject.toml`.)
