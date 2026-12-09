# Rarebit

Rarebit assigns cell types in single-cell RNA-seq data and is built for rare cell types. Train it on labeled cells;
it types cells from donors it has not seen.

For each cell it reports:

- **the most likely type**, with a calibrated probability for every type;
- **a release status:** the type is released only if an upper bound on that type's error rate is at most 10%;
  otherwise the cell gets its broader parent group or is marked for review;
- **a novelty score:** how unlike every training type the cell is.

> **CS 284A:** the course project is [project/](project/README.md): the model code, the results and their evidence.
> Start with [project/project.ipynb](project/project.ipynb), which GitHub shows with every output.

## Results so far

In the CS 284A evaluation (versions 1.0.0 and 1.1.0, then named `nbcvae`), on donors held out from training and
under rules fixed before scoring ([details](docs/evaluation.md), [evidence](project/README.md)):

- On 10 confirmation sets held out from development, Rarebit had the highest mean macro-F1: 0.918, against 0.889 for
  scANVI and 0.842 for CellTypist. It led every row of the report's benchmark table but one (Parse blood cells,
  0.0033 behind scANVI); the table shows the eight simulated sets as one mean row.
- With 20% of training labels wrong, its precision on three rare blood types stayed at 0.973 or higher; scANVI's
  fell to 0.640 and CellTypist's to 0.395.
- With those blood types' labels made scarce, it had the highest macro-F1 over all 31 types at every label level,
  and with 30 to 8 labeled cells of a simulated type per donor its recall was above both tools.
- Limits with scarce labels: at 2 labels per donor, 4 of 6 checks failed on recall (CellTypist was ahead), and at 1
  label per donor, outside the rule, scANVI had the higher rare-type F1.
- Limits of the release step: with 20% wrong labels it released almost nothing, and on stimulated cells after training
  on unstimulated ones 12.0% of its released calls were wrong, above its 10% target.

## How it works

Rarebit's default pool holds two generative models (CVAEs) and four versions of one neural-network classifier
(MLP), and it combines those that best predict donors left out of training. In unpublished development runs on 31
datasets, the classifiers carried over 90% of the combined weight, most of it on the two versions with a learned gene
gate; the generative models also supply the novelty score. Every cell is scored by models that never saw its donor
([how it works](docs/method.md)).

## What you need

- An AnnData file with raw integer counts.
- A cell-type label and a donor (the person, animal, library or study) for every training cell; at least 8 donors.
- Recommended: marker gene lists and parent groups for the types. Without parent groups a call is released as its
  type or sent to review, with no broader group in between; without marker lists the gene panel is chosen from the
  data alone.

## Install

```bash
conda env create -f environment.yml
```

```bash
conda activate rarebit_env
```

Or, into an existing environment: `pip install -e .` (`pip install -e ".[test]"` adds what the tests need). Rarebit
runs on a CUDA GPU when the installed PyTorch can use it and on the CPU otherwise; `--device cpu` or `--device gpu`
chooses ([devices](docs/usage.md#devices)).

## Quick start (toy data, about 6 minutes on a CPU)

```bash
rarebit toy --output toy/toy.h5ad
```

```bash
rarebit run configs/toy.json
```

The first command writes a small synthetic dataset; the second trains Rarebit on it. The calls are in
`toy/runs/library/library_predictions.csv.gz`.

To save the trained model and type cells with it:

```bash
rarebit export --contract toy/dataset/dataset_contract.json --run base=toy/runs/base --run balanced=toy/runs/balanced --library toy/runs/library --output toy/model
```

```bash
rarebit predict --model toy/model --input toy/toy.h5ad --donor-key donor --output toy/predict/calls.csv.gz
```

(Here the "new" cells are the toy cells the model was trained on, so this only shows the commands.)

## Worked example

[examples/rare_type_demo](examples/rare_type_demo/README.md) simulates a rare type, two similar subtypes and a type left
out of training, runs Rarebit (about 20 minutes on 4 CPU threads) and summarizes the calls, the release step and the
novelty score for several sizes of the rare type.

## Documentation

- [Using Rarebit](docs/usage.md): your own data, typing new cells, the output columns, releasing another
  classifier's calls.
- [How it works](docs/method.md): the ensemble, gene panels, calibration and release, the novelty score, the
  donor-held-out folds.
- [What has been tested](docs/evaluation.md): results so far and the package's history.
- [How Rarebit was compared](docs/comparisons.md): how CellTypist and scANVI were run, and where the comparison is
  uneven.
- [Development](docs/development.md): code map and tests.
- [CS 284A project](project/README.md): the course's notebook, data sample, two trained models, scored results and
  the experiments' scripts, in the course's layout (the package itself is in `project/src/rarebit`).

## Citation

To be added with the publication.

## Status and license

Pre-release, version 1.2.0.dev0; earlier versions were named `nbcvae` ([CHANGELOG.md](CHANGELOG.md)). MIT License; see
[LICENSE](LICENSE).
