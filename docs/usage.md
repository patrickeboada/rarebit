# Using Rarebit

## The steps

| Step | Command | Notes |
|---|---|---|
| Prepare | `rarebit prepare --input data.h5ad --label-key L --donor-key D --output-dir DATA` | raw counts (`--layer` or `--use-raw` if not in `X`); cells without a label are excluded from training but still predicted |
| Train | `rarebit train --dataset-contract DATA/dataset_contract.json --output-dir RUN` | `--resume` continues an interrupted run |
| Members | `rarebit members --contract DATA/dataset_contract.json --run RUN` | the regularized MLPs; GPU recommended (4 to 15 minutes per run on IFNB, a blood dataset of 8 donors) |
| Library | `rarebit library --contract DATA/dataset_contract.json --run NAME=RUN ... --output-dir LIB` | one run or several; `--members NAME=DIR` reads members from another folder |
| All of it | `rarebit run config.json` | one JSON config (see `configs/toy.json`) |

Useful `prepare` options:

- `--parents parents.json` (`{"class": "parent group"}`, at least two groups): the parent-group fallback of the
  release step.
- `--markers markers.json` (`{"program": ["Gene1", "Gene2"]}`, each program named after its class): genes put in the
  panel first. Programs named after no training class (with at least one named after a class) add a marker review
  flag to a run's `global_former_raw` calls; library calls do not carry it.
- `--exclude-label`, `--min-cells-per-class` (default 20), `--drop-genes-regex` (for example `^MT-|^RP[SL]`),
  `--subset-key` with `--subset-value`, and `--rename-labels`.

Unless `--no-stress` is given, training also predicts perturbed copies of the test cells (50% and 20% depth, 20%
dropout, 10% ambient contamination, doublets) to measure robustness.

Commands check their inputs first and stop with a message naming the fix, for example a run read with another
dataset contract, a fold role with fewer than 12 labeled cells, or an output folder that already holds a run. From
Python these are `rarebit.RarebitError` (also a `ValueError`, `FileExistsError` or `FileNotFoundError`).

**`rarebit run`.** The `prepare` section takes the `prepare` options with underscores (a list repeats an option, true
or false sets a switch, null keeps the default; `parents`, `markers` and `rename_labels` take a path or an object).
The whole config, every run's train options included, is checked before anything runs. A finished run is reused only
if the config would train it the same way; otherwise `rarebit run` names the differences and stops.
`"mlp_members": false` keeps the original pool; with one configuration its calls are then `global_former_raw`, with no
library.

## Step by step on the toy data

On the README's toy data (8 donors, 4 cell types), in folders of their own:

```bash
rarebit prepare --input toy/toy.h5ad --output-dir toy/steps/dataset --label-key cell_type --donor-key donor --parents toy/toy_parents.json --markers toy/toy_markers.json
rarebit train --dataset-contract toy/steps/dataset/dataset_contract.json --output-dir toy/steps/base --epochs 10 --gene-budget 150 --batch-size 256 --no-stress --reduced-comparators
rarebit members --contract toy/steps/dataset/dataset_contract.json --run toy/steps/base
rarebit train --dataset-contract toy/steps/dataset/dataset_contract.json --output-dir toy/steps/balanced --epochs 10 --gene-budget 150 --batch-size 256 --no-stress --reduced-comparators --class-balance-mode effective_number
rarebit members --contract toy/steps/dataset/dataset_contract.json --run toy/steps/balanced
rarebit library --contract toy/steps/dataset/dataset_contract.json --run base=toy/steps/base --run balanced=toy/steps/balanced --output-dir toy/steps/library
```

The same from Python (options as keywords, underscores for dashes):

```python
import rarebit
from rarebit.library import select_library
from rarebit.mlp_members import train_members

rarebit.configure_logging()  # print progress as the command line does; quiet otherwise
contract = "toy/steps/dataset/dataset_contract.json"
run = rarebit.train(contract, "toy/python/base", epochs=10, gene_budget=150, batch_size=256, no_stress=True,
                    reduced_comparators=True)
train_members(contract, run)
select_library(contract, {"base": run}, "toy/python/library")
```

## Devices

- `--device auto` (default): GPU 0 (`cuda:0`) when the installed PyTorch can use it, else the CPU. Also `cpu`, `gpu`,
  `cuda:N`; Apple GPUs (`mps`) are not supported. `RAREBIT_DEVICE` changes the default.
- `RAREBIT_TORCH_THREADS` (default 4) sets PyTorch's CPU threads; CPU results depend on it.
- A run records its device and thread count, and a resume needs the same (members only while fits are left to
  train). GPU and CPU results differ slightly, and GPU results can vary from run to run: use `cpu` for exact repeats.

## Typing new cells

1. **Weights.** `rarebit members` saves each final fit's weights. For older runs, `--recover-weights` refits them and
   keeps them only if the refit reproduces the stored probabilities exactly (same GPU type and software needed).
2. **Export.** `rarebit export --contract C --run NAME=RUN --library LIB --output MODEL` writes one folder per outer
   fold (members, calibration, novelty reference, `MANIFEST.sha256`), after checking that each fold reproduces the
   stored library.
3. **Predict.** `rarebit predict --model MODEL --input new.h5ad [--layer L | --use-raw] [--donor-key K] [--fold F|all]
   --output calls.csv.gz` writes the library's columns per cell and fold, and the novelty score. Genes are matched by
   name and a missing panel gene is an error; a cell with no counts in the model's genes goes to review. With
   `--fold all`, `calls_summary.csv.gz` describes the folds' calls; no rule for combining folds has been tested.

Each fold's model never saw that fold's held-out donors, so calls on new data are only as good as the held-out-donor
scores behind the method. Model folders hold pickled checkpoints: load them only from a source you trust.

## Releasing another classifier's calls

The release step works on any classifier's donor-held-out probabilities and gives the same columns as
`library_predictions.csv.gz`, apart from the novelty score. From Python, `certify` runs your classifier on Rarebit's
folds and inner folds, so every out-of-fold probability comes from a model that never saw that cell's donor:

```python
from rarebit.release import certify

def fit_predict(data, fit_rows, query_rows, classes, fold):
    # data: the loaded contract (data["counts"] raw counts, data["y"] class indices, data["donors"], ...)
    # return an array of probabilities, len(query_rows) x len(classes), rows summing to 1
    ...

calls = certify("toy/dataset/dataset_contract.json", fit_predict, "release_out")
```

From files: `rarebit roles --contract C --output roles.json`, then per outer fold `DIR/<outer>/final.csv.gz` (the
final model's probabilities for the fold's temperature, threshold and test cells) and `DIR/<outer>/oof.csv.gz`
(out-of-fold probabilities for its development cells), each with `cell_barcode` and one column per class, and
`rarebit release --contract C --roles roles.json --predictions DIR --output-dir OUT`. Hand-made out-of-fold tables
must keep each cell's donor out of the model that scores it; `certify` guarantees it.

- **Measured.** On CellTypist's and scANVI's probabilities this rule raised the released share by 5.1 and 3.4
  percentage points over the 1.0.0 rule on the benchmark's 11 confirmation sets, with the error among released calls
  changing by +0.2 and -0.3 points; on stored
  probabilities it reproduces that benchmark's resolution on every test cell.
- **Limits.** The 90% bound is nominal, it bounds each type's pooled error rather than each donor's, errors are
  counted against the calibration labels (with 20% wrong labels almost nothing is released), and there is no novelty
  score for other classifiers.

## Outputs

A run (`rarebit train --output-dir RUN`) writes `predictions.csv.gz` (one row per test cell, method and scenario),
metrics per test donor (`donor_metrics.csv`, `class_donor_metrics.csv`) and their means per method and scenario
(`method_comparison.csv`): macro-F1 and balanced accuracy over the types with at least 12 cells in that donor and in
at least 3 donors, the `all_group_` columns over every type, and log loss, Brier score, ECE and parent accuracy; one
folder per fold (members, calibration, `novelty.csv.gz`) and its settings (`run_contract.json`, `source_hashes.json`).
A library writes `library_predictions.csv.gz`, `pooled_metrics.csv` and `per_class_f1.csv`.

| Column | Meaning |
|---|---|
| `prediction` | most probable type after calibration |
| `p_<class>` | calibrated probabilities |
| `resolution` | `broad_identity` (released), `parent_only` or `review_required` |
| `released_label` | the released type, its parent group, or `Unresolved` |
| `parent_candidate` | the most probable parent group |
| `core`, `strict_core`, `review` | class thresholds passed (donor-mean error; the release rule) and the review flag |
| `novelty_score`, `novelty_flag_5pct` | novelty score and its 5% flag ([method.md](method.md)) |
| `novelty_within_type`, `novelty_within_type_cells` | the score among threshold donors' cells called the same type, and how many (no value under 10) |
| `reference_label` | the training label |

`rarebit vote --run RUN --embedding E.h5ad --output votes.csv.gz` fills a run's unreleased calls with the majority
released call among each cell's neighbors in the embedding: scanpy's 15-nearest-neighbor graph, made symmetric (a cell
also counts the cells that have it among their 15), restricted to the cell's parent candidate; it needs scanpy.
