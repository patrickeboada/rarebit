# Changelog

Versions 0.1.0 to 1.1.0 were developed under the name `nbcvae`; their entries keep the commands and module names of
that time (`nbcvae <command>` is now `rarebit <command>`, `nbcvae.<module>` is now `rarebit.<module>`).

## 1.2.0.dev0 (unreleased)

The first version under the name `rarebit`. The rename changes no call, probability, release or novelty score
(PROVENANCE.md); the fixes marked below change outputs.

### Added

- Saved models: `rarebit members` saves the MLP weights (`--recover-weights` adds them to finished runs when an
  exact refit reproduces them), `rarebit export` writes one self-contained folder per outer fold, refusing folds that
  do not reproduce the library, and `rarebit predict` types an `.h5ad` of raw counts with them, with the novelty score.
- Release for any classifier (`rarebit.release`: `certify`, `release_frames`, `rarebit release`, `rarebit roles`): a
  classifier's donor-held-out probabilities released as the library releases its own. On the benchmark's stored
  probabilities it reproduces the benchmark's own release exactly.
- Opt-in release settings (`--release-target-error`, `--release-level`, `--release-min-calls`, `--release-min-donors`;
  `--release-support` writes what blocked each type), and `novelty_within_type`: the novelty score measured against
  cells called the same type.
- `rarebit.train()` (the command from Python); `rarebit run` checks every config key and option before anything runs.
- Development arms of the MLP members (`rarebit members --arm`), opt-in; none was adopted.
- Knockout arms Z1 to Z8 of the MLP members (`rarebit members --arm Z1` and so on), opt-in, for the noise ablation: each
  removes one part of the recipe (count augmentation, dropout, weight decay, label smoothing, early stopping) or sets
  the sampler's balance to none or full; Z8 removes the first five together. With no arm, the members are unchanged.
- A worked example (`examples/rare_type_demo`), and `project/`, the CS 284A course folder: the notebook, a data
  sample, two trained models, the scored result tables, the experiments' scripts as they ran, the report's figure
  code and the comparator runner (`pip install -e ".[compare]"`; `docs/comparisons.md`).

### Changed

- Renamed from `nbcvae`: the package (`import rarebit`), the command (`rarebit`), the environment variables
  (`RAREBIT_*`), the schema labels written into records and model folders (`rarebit.*`) and the conda environment
  (`rarebit_env`). `rarebit predict` reads model folders written by `nbcvae export`.
- Layout: the package is in `project/src/rarebit`, in the CS 284A course's layout, and an install exposes only the
  package. Its modules are named for what they do (`nb_cvae`, `count_cvae`, `temperature`, `thresholds`,
  `diagnostics`, `stacking`, `genes`, `stress`, `provenance`); the old module names remain as stubs that give the same
  objects, so old imports and saved models work. The docs name the ensemble members by role (cvae_markers, cvae_hvg,
  mlp_plain, mlp, mlp_smooth, mlp_gate, mlp_gate_smooth, cvae_boundary).
- License: MIT (`nbcvae` had none); building needs setuptools 77 or later.
- `--device auto` is the default: GPU 0 when it is usable (CUDA or ROCm), else the CPU. Every command that takes a
  device sets PyTorch's CPU thread count from `RAREBIT_TORCH_THREADS` (default 4); runs record the device and thread
  count, and `--resume` refuses others.
- Faster, with identical outputs: release thresholds about 250 times faster; CVAE training without a GPU wait per
  batch (cvae_hvg about 30% faster per batch on a GPU); the NB-CVAE centroid step without an 11 GB array at 60,000
  cells per donor; `rarebit predict` moves one batch at a time to the device.
- `rarebit library` releases through `rarebit.release.release_fold`, the function external classifiers use; the
  stored libraries of the benchmark's 11 confirmation sets and 4 IFNB sets are reproduced cell for cell.
- Mistakes a user can fix stop with a one-line message (`rarebit.RarebitError`), before an output folder is written;
  progress goes through Python's logging.

### Removed

- `rarebit release --method-name`: the output has no method column, so it changed nothing.
- Two of the development arms, tested in the CS 284A report's Experiment 3B and not adopted: an MLP with
  six residual layers of 512 units, and the same with a parent-then-subtype output head (`--arm D6`, `--arm H6`).
  Their scores and rule outcome are in `project/data/results/exp3/`.
- Study-specific run configurations, and a notebook with its stored results.

### Fixed

Outputs change:

- `rarebit vote` names its label source `neighbor-supported` (was `neighbour-supported`).
- Per-donor metric tables leave out cells without a usable label, as the pooled metrics did; calls on them counted as
  wrong (on the toy data the logistic comparator's macro-F1 is 1.000, not 0.974).
- The latent typicality of a class with no donor of 12 or more training cells, but 12 or more in all, is centered on
  its own cells, not on all cells; this changes the latent part of the novelty score for such classes.
- With `--fold-exclusions`, every-donor calibration keeps the excluded cells (dropping them made the release more
  lenient), `rarebit members` leaves them out as the run's own members do, and `--semi-supervised` demotes only those
  that could be fitted.
- `--withheld-class` reaches `rarebit members`, `library`, `export` and `clean` (before, the MLP members were trained
  on the withheld type). The development arms keep to it and to the training condition.
- `rarebit predict` sends a cell with no counts in a fold's genes to review instead of releasing it, and `rarebit
  export` over an earlier export replaces every checkpoint that differs (an old one could be used by predict).
- The library and export average each MLP member over the seeds its fit records; a library written over an earlier
  one replaces its folds; `--members NAME=DIR` reads the members from DIR.
- At an exact tie between parent groups, a class is not released while the parent candidate is another group.
- `--drop-genes-regex` matches anywhere in a gene name (it matched only at the start); `rarebit prepare` treats empty
  labels as missing, and a `rarebit run` config's single `exclude_label` is one label (it was split into letters).
- Names that read as numbers or missing values ("NA", "01") stay text when tables are read back, so such classes and
  donors stay in the metric tables; `unknown_detection.csv` counts only labeled cells of a withheld type as unknown.
- A donor class whose cells all have zero sampling weight no longer makes the donor's metrics NaN, and
  `novelty_within_type` is empty, not 1.0, for cells without a novelty row.
- `use_top_checkpoint_average=false` turns checkpoint averaging off; the comparator port leaves excluded cells out of
  scANVI's reference. The code hash covers only rarebit's own files, and the recorded commit comes only from rarebit's
  own checkout.
- With pandas 3, a cell, donor or class named NA, None or null was read as a missing value by `rarebit release`,
  `library`, `export` and a run's summary tables; such names are now read as text with pandas 2 and 3 alike.

Checks and messages: runs, members, libraries and exports refuse a dataset contract, fold-exclusion file, device, thread
count, seed set or arm other than the one they were made with, instead of mixing them; finished runs are reused only
when a config would train them the same way; options, configs and member overrides are checked before an output folder
is written; recorded paths are absolute; `rarebit library` reads runs trained with the stress scenarios, and training
runs without class-named marker programs. Loss weights and the focal gamma must be finite and not negative, and the head
learning-rate multiplier finite and positive; `subset_values` needs `subset_key`; raw counts must be whole numbers
within 1e-5 at any size; a failed git status call records no clean state; and the message for a missing `--layer` no
longer lists `None` as a layer (anndata 0.13 and later).

### Known limitations

- The novelty score marks many cells of small rare types as novel: they sit in the tail of all three components
  (top probability, latent distance, reconstruction residual) among the threshold donors' cells. In the rare-type
  demo, 62% of rare cells were flagged at 3 or 6 cells per donor, 21% at 12 and 9% at 24, against 3-5% of the other
  trained types.
- `--noise-aware-calibration` counts the model's own confident mistakes as label noise, so with a weak model it
  releases calls above the 10% target. In a simulation with six types it met the target with models 88% to 97%
  accurate and 10-20% of labels wrong, but the released calls had 12-13% true error at 84% accuracy and 16-17% at 79%,
  with clean or noisy labels (docs/method.md). The help text of the option says so.

## 1.1.0 (15 Nov 2026)

### Added

- Continuous novelty score (`nbcvae.novelty`): `nbcvae train` writes `fold_xx/novelty.csv.gz`, `nbcvae novelty`
  computes it for finished runs, and `nbcvae library` carries `novelty_score` and `novelty_flag_5pct` into
  `library_predictions.csv.gz`. The score is the one adopted by the leave-one-type-out benchmark and
  reproduces that benchmark's per-cell scores exactly on the 13 nbcvae 1.0.0 runs. The release is unchanged.
- `nbcvae train --training-condition / --test-condition`: train on one condition, test on another; members and
  library follow the run.
- `nbcvae library --calibration`: `every_donor_bound`, `every_donor_floor` or `held_out` (the 1.0.0 rule).

### Changed

- The library calibrates on every donor by default (`every_donor_bound`): the temperature and release thresholds also
  use every development donor's inner out-of-fold predictions, and each type is released up to a one-sided 90% upper
  bound of 10% pooled error (donor-clustered standard error). It was adopted under a rule fixed in advance: on 11
  confirmation sets it released 6.6 percentage points more cells with no rise in the mean error among released calls,
  while the mean share of donors above 10% error rose by 1.2 points, within the rule's limit of 2; the gain was
  largest on the real kidney sets. Calls and macro-F1 are unchanged. `nbcvae run` reads `"calibration"`
  from the config, so a config can pin `held_out`. `--noise-aware-calibration` implies `held_out` (it was built for
  the held-out donors); asking for both every-donor calibration and noise-aware calibration is an error.

## 1.0.0 (14 Nov 2026)

Every default below was adopted under a pre-registered test and confirmed on 11 datasets held out from development
(8 fresh-seed simulations, Lake 2025 kidney epithelial and endothelial, Xu 2023 kidney): +0.039 macro-F1 and +0.087
rare-type F1 over 0.1.0.

### Added

- `nbcvae members`: four regularized MLP members (`e7`, `e8`, `gate`, `e8gate`, five seeds each), trained into a
  finished run on its folds and gene panels.
- `nbcvae library --families` and `--members`; the default (`auto`) pools `former`, `raw`, `e7`, `e8`, `gate`,
  `e8gate` when a run holds the MLP members, and writes the pool to `library_pool.json`.
- `nbcvae train --head-lr-multiplier` (learning rate of the CVAE members' class-density head) and
  `--[no-]retain-rare-supervision`.
- Opt-in options that did not meet their adoption rules (off by default): `--noise-aware-calibration`,
  `--fold-exclusions` with `nbcvae clean` and `nbcvae suspects`, `--semi-supervised` with
  `nbcvae.prepare.hide_labels`.

### Changed

- `nbcvae run` trains the MLP members after each configuration and always selects a library
  (`"mlp_members": false` restores 0.1.0 behavior).
- Training defaults: batch 512 (was 2048), up to 60 epochs (was 25), `former` keeps donor x class groups under 12
  cells in its classification loss, and the class-density head learns at 20 times the base rate (was 1). With the
  0.1.0 settings most CVAE fits stopped at the epoch cap and the class prototypes barely left their initialization.
- The CVAE parent (hierarchy) loss uses labeled cells only (no change when every cell is labeled).
- The 0.1.0 training settings remain available as options (`--head-lr-multiplier 1`,
  `--no-retain-rare-supervision`, the epoch and batch options) and the original pool as `"mlp_members": false`.

### Known limitations

- The release rule's 10% worst-donor error target is an empirical aim, not a guarantee: thresholds are point
  estimates on two threshold donors (on IFNB 15 of 81 donor x type groups of released calls exceed 10%).
- `sampler_mode` and `maximum_sampling_weight_ratio` are recorded in the configuration but not used by the sampler,
  and the sampler's group-size floor is fixed at 12.
- GPU kernels are not forced to be deterministic; refits match bit for bit in about 559 of 560 member fits.

## 0.1.0 (16 Oct 2026)

Standalone release of the code that produced the cell-type labels of a single-cell atlas, bit-verified against
those labels (PROVENANCE.md).
