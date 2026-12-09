# Development

## Code map

The package is in `project/src/rarebit/` (the CS 284A course's layout puts all code in `project/src`);
`pip install -e .` installs it from there, and only it: the course and experiment scripts beside it stay out of the
import path.

| Module | Role |
|---|---|
| `cli.py` | the `rarebit` command |
| `prepare.py` | AnnData to dataset (`counts.h5ad` + `dataset_contract.json`) |
| `harness.py` | per-fold training, stacking, calibration and prediction (`rarebit train`) |
| `library.py` | greedy library selection (`rarebit library`) |
| `release.py` | the release step for any classifier (`rarebit release`, `rarebit roles`, `certify`) |
| `mlp_members.py` | the regularized MLP members (`rarebit members`), their weights and weight recovery |
| `member_variants.py` | opt-in development arms of the MLP members (`rarebit members --arm`); not defaults |
| `bundle.py` | exported models and typing new cells (`rarebit export`, `rarebit predict`) |
| `provenance.py` | provenance of written model files, lossless JSON for fitted calibrations, stable hashes, the code hash of an entry point's imports, fit genealogy |
| `novelty.py` | the novelty score (`rarebit novelty`) |
| `noise.py` | opt-in noise-aware calibration and in-fold label cleaning (`rarebit clean`, `rarebit suspects`); not defaults |
| `neighbors.py` | neighbor vote (`rarebit vote`) |
| `toy.py` | synthetic data |
| `errors.py` | the errors a user can fix (`RarebitError` and its subclasses) |
| `logs.py` | progress records on the `rarebit` logger (`configure_logging`) |
| `devices.py` | the device (`--device`, `RAREBIT_DEVICE`) and PyTorch's CPU threads (`RAREBIT_TORCH_THREADS`) |
| `stacked_cvae/` | data loading, folds (`splits.py`), member fitting (`training.py`), member configurations (`models.py`), inference, calibration, comparators, metrics |
| `nb_cvae.py` | the NB-CVAE of cvae_markers (`raw`) and cvae_boundary (`restricted`) |
| `count_cvae.py` | the count-native CVAE of cvae_hvg (`former`) |
| `temperature.py` | probability checks, donor-class weights, temperature scaling |
| `thresholds.py` | release thresholds and the hierarchical release |
| `diagnostics.py` | latent typicality, depth-aware cuts, marker review |
| `stacking.py` | the two-member stack weight and its application |
| `genes.py` | the marker-first gene panel |
| `stress.py` | count perturbations for the stress scenarios |
| `stacked_cvae_v2.py`, `rare_tissue_cvae.py`, `cvae_qualification.py`, `calibrated_cvae_stack.py`, `generalized_cvae.py`, `pure_cvae_identity.py` | stubs kept for old imports and saved models |

## Environment

`environment.yml` pins the versions the tests were run with (Python 3.10, PyTorch 2.5.1, numpy 2.2.6,
pandas 2.3.3, scikit-learn 1.7.2, anndata 0.11.4, scanpy 1.11.5) and installs this package in editable mode.

## Tests

```bash
pytest -m "not slow"
```

```bash
pytest
```

On a CPU the first takes about 2 minutes and the full suite about 7.

| File | Checks |
|---|---|
| `test_prepare.py` | `rarebit prepare` and the loaded dataset; names that look like numbers or missing values |
| `test_folds.py` | donor roles and the cells each needs; changing donors a fit does not use leaves every member identical |
| `test_train.py` | one training fold end to end with a determinism check, options, the run contract, conditions, metric tables |
| `test_fits.py` | the CVAE member fits: reuse, the cells each loss selects, semi-supervised fits |
| `test_members.py` | the MLP members: fits, their cells, resume, saved weights, the opt-in arms |
| `test_library_release.py` | library selection, calibration, thresholds, the release step for any classifier, noise-aware calibration, the neighbor vote |
| `test_predict.py` | the novelty score, export and predict |
| `test_cli.py` | the command line, `rarebit run`'s config, devices and threads |
| `test_project.py` | the CS 284A project folder: the saved models reproduce the scored calls, the notebook's functions give the headline results, and the figures draw |
| `test_repo.py` | no machine-specific paths, the old module names, the recorded commit, the worked example |
