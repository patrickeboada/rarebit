# Rare-type demo

A worked example on simulated data, run end to end on a CPU. It shows what Rarebit reports for each cell: the most
probable type, whether the call is released as its type or its parent group, and the novelty score.

## The data

`simulate.py` writes 8 donors of negative-binomial counts (300 genes) with seven cell types:

| Type | Cells per donor | What it shows |
|---|---|---|
| common_1, common_2, common_3 | 40, 40, 30 | easy, plentiful types |
| similar_a, similar_b | 40 each | two subtypes that share most marker genes (parent group `similar`) |
| rare | 6 by default (`--rare-per-donor N`) | a rare type with its own marker genes |
| unseen | 12 | a type left out of training (`--withheld-class unseen`) |

Every donor shifts every gene a little, and library sizes vary between cells. Each type has a marker program in
`demo/markers.json`. The `unseen` program, named after no training class, adds a marker review flag (`marker_flag`)
to the run's `global_former_raw` calls in `demo/runs/base/predictions.csv.gz`; the library calls that `evaluate.py`
scores do not carry it.

## Run it

From this folder:

```bash
python simulate.py
```

```bash
rarebit run config.json
```

```bash
python evaluate.py
```

`config.json` prepares the dataset, trains one configuration with `unseen` left out (30 epochs, 200 genes, no stress
scenarios), adds the MLP members and selects the library. It took about 20 minutes on 4 CPU threads. Every cell is typed
by models that never saw its donor.

## Results (6 rare cells per donor, seed 0)

`evaluate.py` scores Rarebit's most probable type for each true type:

| Type | Cells | Recall | Precision |
|---|---|---|---|
| common_1 | 320 | 1.000 | 0.988 |
| common_2 | 320 | 1.000 | 0.982 |
| common_3 | 240 | 1.000 | 0.980 |
| rare | 48 | 0.792 | 0.927 |
| similar_a | 320 | 0.753 | 0.760 |
| similar_b | 320 | 0.741 | 0.752 |

The release step decides, per cell, whether the call is released as a type, released as its parent group only,
or sent to review:

| Type | Released as its type | Released as another type | Parent group only | Sent to review |
|---|---|---|---|---|
| common_1 | 0.997 | 0.000 | 0.003 | 0.000 |
| common_2 | 1.000 | 0.000 | 0.000 | 0.000 |
| common_3 | 1.000 | 0.000 | 0.000 | 0.000 |
| rare | 0.667 | 0.167 | 0.021 | 0.146 |
| similar_a | 0.103 | 0.016 | 0.881 | 0.000 |
| similar_b | 0.219 | 0.019 | 0.753 | 0.009 |
| unseen | 0.000 | 0.531 | 0.344 | 0.125 |

The novelty score separates the `unseen` cells from the trained types' cells with an AUROC of 0.95. The 5% novelty
flag marks 64% of the `unseen` cells, 62% of the rare cells and 3.1% of the other trained types' cells.

The within-type score (`novelty_within_type`, each cell measured against the threshold-donor cells the library calls
the same type) is above 0.95 for 18% of the `unseen` cells, 6% of the rare cells and 0.7% of the other trained types'
cells, and separates `unseen` from trained cells with an AUROC of 0.92. 29% of the rare cells get no value, because
in some folds fewer than 10 threshold-donor cells are called rare. At 12 rare cells per donor the shares above 0.95 are
21%, 3% and 0.7% (every cell has a value) and the AUROC is 0.92.

## How the rare type depends on its size

The same run with other values of `--rare-per-donor` (each a separate simulation):

| Rare cells per donor | Rare cells | Recall | Released as rare | Released as another type | Rare cells flagged as novel | Unseen: novelty AUROC |
|---|---|---|---|---|---|---|
| 3 | 24 | 0.333 | 0.000 | 0.333 | 0.62 | 0.91 |
| 6 | 48 | 0.792 | 0.667 | 0.167 | 0.62 | 0.95 |
| 12 | 96 | 0.948 | 0.948 | 0.042 | 0.21 | 0.95 |
| 24 | 192 | 0.984 | 0.984 | 0.016 | 0.09 | 0.96 |

## What to take from it

- **Release.** Common types are released almost entirely. Most cells of the two similar subtypes are released only
  as their parent group: their subtype calls rarely meet the release rule, and their parent calls do.
- **The rare type.** With 3 cells per donor none of its cells is released as rare, and a third of them are released
  as another type. From 12 per donor on, almost all of them are released correctly.
- **What it shows.** Simulated marker genes are clean and nearly linear: this demo shows how the method works, not
  how it compares with other methods.
- **Cells of an unknown type.** The release step does not use the novelty score: about half or more of the `unseen`
  cells (49% to 73% across these runs) are released as one of the trained types. The novelty score and its 5% flag are
  the signal to look at for those cells.
- **The novelty flag and small rare types.** Cells of a small rare type are flagged often too (62% at 3 or 6 cells per
  donor), because the model knows them less well: they get lower top probabilities, sit farther from their type's
  center and are reconstructed less well than common cells. For a cell called as a known rare type, read the
  within-type score: it compares the cell with cells the library calls the same type, and it rarely marks rare cells
  (6% above 0.95). It catches fewer `unseen` cells than the pooled score, though (18% against 64%), so the two
  columns answer different questions: "unlike every trained type" and "unusual for the type it was called".
