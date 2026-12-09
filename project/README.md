# CS 284A project: Rarebit

Rarebit types cells in single-cell RNA-seq data and is built for rare cell types. This folder is the CS 284A (fall
2026) final project in the course's layout: a notebook and its HTML, a data sample, two trained models, the scored
result tables, and all code in `src/`. The package itself is `src/rarebit`, and the notebook needs nothing outside
this folder.

**Start here:** [project.ipynb](project.ipynb), which GitHub shows with every output ([project.html](project.html) is
the same). It covers the model, the data, both models' predictions on a held-out donor (where they work and where they
fail), and the performance against scANVI and CellTypist.

## Main results

Every number below comes from the scored tables in `data/results/`. The notebook shows each one except Experiment
1C's: `src/figures.py` draws those (Appendix Figure A3), and the per-library values are in
`exp1C/jasmine_within_library.csv`.

- **Benchmark.** On 10 confirmation sets held out from development, Rarebit had the highest mean macro-F1 (0.918;
  scANVI 0.889, CellTypist 0.842) and rare-type F1 (0.869; 0.790, 0.747). It led every row of Appendix Table A1 but
  Parse, where scANVI was 0.0033 higher.
- **Wrong labels** (Experiments 1A, 1B). With 20% of training labels wrong, Rarebit's rare-type precision stayed at
  0.973 or higher; scANVI's fell to 0.640 and CellTypist's to 0.395. For 327 true HSPC in 1B it made 324 and 328 calls,
  the tools up to 492 and 722. With clean or wrong labels, its recall and F1 stayed within 0.02 of the better tool's in
  all 12 checks.
- **Scarce labels** (Experiment 2). On a simulated type it passed all 8 rule settings, and with 30 to 8 labels per donor
  (the 1% to 0.25% label levels) its recall beat both tools at both seeds. On three rare blood types it had the highest
  macro-F1 over all 31 types at every label level (0.907 with all labels; 0.889, 0.841) and passed 17 of 21 checks; the
  four misses were all recall at 2 labels per donor, and at 1 label per donor (outside the rule) scANVI had the higher
  rare-type F1 and recall.
- **A new tissue** (Experiment 1C). Trained on the lab's urethra atlas, its FAP calls carried their marker genes in
  another lab's urethra data: 30 to 41 percentage points within each of the four libraries with FAP calls (post hoc),
  against 28 points in the atlas. Each value is the share of FAP calls with at least one count of a marker minus that
  share among the other cells, averaged over 10 off-panel markers.
- **What did not work.** No change tested in Experiment 3 met its preset rule. The release step released 93.3% of
  IFNB and 88.0% of CITE-seq cells with clean labels (4.8% and 5.3% of them wrong) but almost nothing with 20% wrong
  labels; on stimulated cells after training on unstimulated ones, 12.0% of its released calls were wrong, above its
  10% target.

## Run it

A copy of this folder alone needs numpy, pandas, scipy, scikit-learn, PyTorch, matplotlib and Jupyter;
`pip install -r requirements.txt` installs the versions the notebook ran with (Python 3.11 to 3.13). On Python 3.14
or later, which some of those versions do not support, install current versions instead:
`pip install numpy pandas scipy scikit-learn torch matplotlib nbconvert ipykernel` (checked on Python 3.13 with pandas
3.1, numpy 2.5, scikit-learn 1.10 and PyTorch 2.15: the same results). In the repository, `pip install -e "..[course]"`
from this folder installs everything. No GPU is needed.

```bash
jupyter nbconvert --to html --execute project.ipynb
```

```bash
python src/figures.py
```

The first runs the notebook in seconds and rewrites `project.html`; its cells call `src/model.py` (the sample, the
models, their predictions and release), `src/results.py` (the scored results as tables), `src/simulations.py` (the
simulated data) and `src/plots.py`. The second draws the report's Figures 1 to 4 and A1 to A5 into `figures/`, with
the plotted values of Figures 2, 4, A1, A2 and A5 as CSV files. To change the notebook, edit `src/build_notebook.py`,
then run `python src/build_notebook.py`, `jupyter nbconvert --to notebook --execute --inplace project.ipynb` and
`jupyter nbconvert --to html project.ipynb`.

## Where each result comes from

| Report | Evidence in `data/results/` (or as named) | Shown by |
|---|---|---|
| 4.1, Figure 1, Appendix Table A2 (the method) | the package (`src/rarebit`) | notebook part 1, `figures.py` (Figure 1) |
| Section 3 (data sets) | `benchmark/sets.csv`, `exp1B/`, `exp1C/`, `data/`, `src/simulations.py` | notebook parts 2 and 4, `figures.py` (Figure A3) |
| 5.1, Appendix Table A1, Figure A1 (benchmark) | `benchmark/` | notebook part 4 (`results.benchmark`; the simulations set by set and from their per-cell calls), `figures.py` (Figure A1) |
| 5.2, Figure 2, Appendix Tables A3 and A4, Figure A2 (Experiments 1A, 1B) | `exp1A/`, `exp1B/` (Figure 2's IFNB rows: `benchmark/`) | notebook part 4 (`results.wrong_labels`), `figures.py` (Figures 2, A2) |
| 5.2, Appendix Figure A3 (Experiment 1C) | `exp1C/` | `figures.py` (Figure A3) |
| 5.3, Appendix Table A3, Figure A4 (Experiment 2A) | `exp2A/` | notebook part 4 (`results.scarce_labels`), `figures.py` (Figure A4) |
| 5.3, Figure 3, Appendix Table A5, Figure A5 (Experiment 2B) | `exp2B/` | notebook part 4 (`results.scarce_labels`), `figures.py` (Figures 3, A5) |
| 5.4, Figure 4, Appendix Table A6 (Experiment 3) | `exp3/` | notebook part 4 (`results.architecture_changes`), `figures.py` (Figure 4) |
| 5.5 (the release step) | `exp3/3A_scores.csv`, `exp1B/`, `benchmark/` | notebook parts 3 and 4 (`results.release`) |
| How the published tools ran | `src/experiments/exp1/comparators.py` (as run) | `src/comparators.py` (its port; its docstring gives each tool's settings) |
| Calls and release decisions of donor P1 | `data/`, `models/` | notebook part 3 (`model.py`, which checks them against the scored runs) |

**The experiments' scripts.** `src/experiments/` holds the scripts that made the tables, as they ran: with `nbcvae`
1.1.0 (this package's earlier name), except the `predict` check, which ran a later development version. Lab paths are
replaced by placeholders such as `<DATA_ROOT>` and `<LAB_SERVER>`, so the scripts show how each table was made but do
not run outside the lab. The preregistered plans they cite are not included. `kitlib.py`, the helper the scorers of 3A
to 3C import, is the copy released with `nbcvae` 1.1.0. The checksums they cite are of the files as they ran; the copies
here were edited since (lab paths replaced, notes removed), so none matches its checksum. The benchmark's own pipeline
is not included either; `src/simulations.py` regenerates its simulated sets. The benchmark tables keep only the rows of
Rarebit, scANVI (on Rarebit's panel) and CellTypist; no kept row was changed. The scripts' folders and notes keep the
development numbering:

| Report | Scripts (`src/experiments/`) | Results (`data/results/`) |
|---|---|---|
| 1A | `exp1/` (Part B) | `exp1A/` |
| 1B | `exp5/` | `exp1B/` |
| 1C | `exp1/` (Part C) | `exp1C/` |
| 2A | `exp1/` (Part A) | `exp2A/` |
| 2B | `exp3/` | `exp2B/` |
| 3A | `exp2/` | `exp3/3A_*` |
| 3B | `exp4/` | `exp3/3B_*` |
| 3C | `p3/`; `p3b/` (a follow-up, stopped by its premise check before any training) | `exp3/3C_*` |
| Appendix Table A6's semi-supervised row | `exp3/score_exp3_q2.py` | `exp3/semisupervised_summary.json` |
| 4.2 (the check of `rarebit predict`) | `predict/` | |

**Experiment 3's changes** stay in the package as opt-in options, not defaults: deeper MLPs
(`rarebit members --arm A2`), CVAE features as MLP inputs (`--arm G1`), rebalanced final layers
(`--arm B0 --rebalance-dirs R1=DIR,R2=DIR`) and semi-supervised training
(`rarebit train --semi-supervised --member-override supervision_mode=partial_elbo`). Experiment 3B's six-layer MLP
and its parent-then-subtype head were removed from the package after the experiment.

**Reported but not reproducible from these files:**

- the urethra atlas's 13 mice, its label shares (MSC 4%, Lsamp+ 44%) and its 60,129 cells;
- the CITE-seq panel of 228 antibodies;
- Jasmine et al.'s 52,105 cells, and scMuscle's 365,011 cells from 19 studies;
- the number of labels per rare type at 2 labels per donor (Section 5.3);
- the check of `rarebit predict` in Section 4.2 (124,422 cells; one fold's novelty score matched on 866 of 867 cells).

## Data sets

| Data | Source | Used in | Here |
|---|---|---|---|
| IFNB blood cells, control and interferon-beta stimulated | Kang et al. 2018 [4], GEO GSE96583 | Appendix Table A1 (development; clean, 20% random, 20% similar-type and marker-derived labels), transfer test, release step, Experiment 3 | scores: `benchmark/`, `exp3/` |
| CITE-seq blood cells (RNA and surface proteins) | Hao et al. 2021 [9], GEO GSE164378 | Experiments 1A, 1B, 2B and 3 | donor P1 (`data/`), `models/`, `exp1A/`, `exp1B/`, `exp2B/`, `exp3/` |
| Simulations: 8 confirmation, 18 development, 2A's two seeds | this project (simulators G2 and SCV4) | Appendix Table A1, development, Experiments 2A and 3 | regenerated by `src/simulations.py`; scores: `benchmark/` (`sets.csv` describes each set; `simulation_calls.csv.gz` holds the 8 confirmation sets' per-cell calls), `exp2A/`, `exp3/` |
| Kidney endothelium; kidney epithelium | Lake et al. 2025 [7] | Appendix Table A1 (endothelium); the eleventh confirmation set and Experiment 3's guards (epithelium) | `benchmark/`, `exp3/` |
| Kidney | Xu et al. 2023 [8] | Appendix Table A1 | `benchmark/` |
| Skin fibroblasts | Steele et al. 2025 [6] | Appendix Table A1 (development) | `benchmark/rerun_scores.csv` |
| Parse blood cells | Oesinghaus et al. 2025 [5]; Parse Biosciences, 10 Million Human PBMCs | Appendix Table A1 (development) | `benchmark/rerun_scores.csv` |
| Mouse urethra fibroblasts | Jasmine et al. 2025 [10], GEO GSE293686 | Experiment 1C | `exp1C/` |
| Mouse muscle FAPs | scMuscle (McKellar et al. 2021 [11]), Dryad doi:10.5061/dryad.t4b8gtj34 | Experiment 1C | `exp1C/` |
| Mouse urethra stromal atlas | the lab's, unpublished | Experiment 1C's training set | `exp1C/` (held-out reference rows) |

**Full data.** This folder stores only a sample of the data: donor P1's cells, plus the scored results (`data/`,
2.2 MB; the course allows 5 MB). The full data of the larger sources are referenced, not copied: this table and
`data/results/benchmark/sets.csv` give each source's accession or reference (the lab's urethra atlas is unpublished).

Appendix Table A1 shows 10 of the benchmark's 11 confirmation sets; kidney epithelium counts only in the calibration
error (Section 5.1). Three of the eight confirmation simulations had wrong training labels: two with 20% swapped to a
similar type, one with 8% redrawn at random (`sets.csv`).

The code is under the MIT License. The data in `data/` derive from the public datasets above (donor P1's
counts from Hao et al. 2021) and stay under their terms. References, numbered as in the report and in `sets.csv`:
[4] Kang et al., Nature Biotechnology 36, 89-94 (2018); [5] Oesinghaus et al., bioRxiv (2025),
doi:10.64898/2025.12.12.693897; [6] Steele et al., Nature Immunology 26, 1807-1820 (2025); [7] Lake et al., bioRxiv
(2025), doi:10.1101/2025.09.26.678707; [8] Xu et al., Cell 186, 5876-5891 (2023); [9] Hao et al., Cell 184, 3573-3587
(2021); [10] Jasmine et al., Mucosal Immunology 18, 1325-1340 (2025); [11] McKellar et al., Communications Biology 4,
1280 (2021).

## Files

Every file in this folder, with one line each.

### The folder

| File | What it is |
|---|---|
| `README.md` | This file: what the folder holds, how to run it, where each result comes from, and every file. |
| `project.html` | The notebook with every cell's output. |
| `project.ipynb` | The notebook: the model, the data and simulations, predictions on a held-out donor, and the performance (runs in seconds). |
| `requirements.txt` | The packages the notebook needs, at the versions it ran with (`pip install -r requirements.txt`). |

### Data (`data/`, 2.2 MB)

The notebook reads every file here (through `src/model.py` and `src/results.py`) except the eleven marked "not in the
notebook": the sources of numbers the report's text quotes, the CVAE test, Experiment 1C's tables (`src/figures.py`
draws four of them as Appendix Figure A3) and the experiments' GPU job time. The simulated data are not stored:
`src/simulations.py` regenerates each simulated set from the seed that `data/results/benchmark/sets.csv` gives
(Experiment 2A: seeds 41 and 42); one secondary set also needs a label-hiding step that is not included.

| File | What it is |
|---|---|
| `data/genes.csv` | The 1,017 genes of `p1_counts.npz`, in column order. |
| `data/p1_cells.csv.gz` | Donor P1's cells: truth, and Experiment 1A's stored calls, release and novelty score (three methods; clean and 20% wrong labels). |
| `data/p1_counts.npz` | Raw RNA counts of donor P1's 5,126 cells (CITE-seq blood, capped at 300 per donor and label) on the genes the models read. |
| `data/release_clean.json` | The clean-label model's fold settings: members, 31 types, 1,000 genes, parent groups, temperature and release thresholds. |
| `data/release_noisy.json` | The same for the model trained with 20% wrong labels. |
| `data/results/benchmark/ablation_rules.json` | The preset test of the two CVAEs: without them, mean macro-F1 changed by 0.002 (not in the notebook or the report). |
| `data/results/benchmark/release_sets.csv` | Calibration error and release per benchmark set, method and calibration (Section 5.1's calibration error; not in the notebook). |
| `data/results/benchmark/rerun_scores.csv` | The rerun of the October development sets: Rarebit (1.1 as `nbcvae_1.1`), scANVI and CellTypist on 21 sets, incl. the skin and Parse rows; `october_nbcvae_final` is the October development version (not reported). |
| `data/results/benchmark/sets.csv` | Every benchmark set (38) and the transfer test, read from its data: role, source, simulator, labels, cells, subjects, types. |
| `data/results/benchmark/simulation_calls.csv.gz` | The stored calls of Rarebit (1.0.0), scANVI and CellTypist for the 57,600 cells of the 8 simulated confirmation sets, with truth. |
| `data/results/benchmark/table1_scores.csv` | The 14 Nov benchmark: Rarebit (1.0.0 as `method`), scANVI and CellTypist on 17 sets, Appendix Table A1's 14 and 3 more. |
| `data/results/benchmark/transfer_release.csv` | The release step on the IFNB transfer test, per method and calibration (Rarebit, default calibration: 12.0% wrong among released). |
| `data/results/benchmark/transfer_scores.csv` | The IFNB transfer test per method: macro-F1 (Section 5.1: 0.837 against CellTypist's 0.850) and 1.0.0's release (0.1.0's row is not reported); not in the notebook. |
| `data/results/compute/gpu_jobs.csv` | Every GPU job in the experiments' run logs (548; 12 minutes on average); not in the notebook. |
| `data/results/exp1A/scores.csv` | Experiment 1A: recall, precision and F1 of the three rare types and macro-F1, per method and label set. |
| `data/results/exp1B/describe/describe_release.csv` | Experiment 1B: Rarebit's released share and error, clean and in two wrong-label draws. |
| `data/results/exp1B/describe/describe_summary.csv` | Experiment 1B: macro-F1 over 31 types and mean small-type precision, per method and draw. |
| `data/results/exp1B/describe/describe_types.csv` | Experiment 1B: per-type recall, precision, F1 and calls. |
| `data/results/exp1B/post_hoc_checks.txt` | Experiment 1B post hoc checks: release outcomes and the wrong labels' make-up (Section 5.2's 1B facts; not in the notebook). |
| `data/results/exp1B/rule/rule.csv` | Experiment 1B rule checks (Appendix Table A4): Rarebit against the better tool, per draw and type. |
| `data/results/exp1B/rule/scores.csv` | Experiment 1B: scores of the three types and macro-F1, per method and draw. |
| `data/results/exp1B/rule/summary.json` | Experiment 1B rule outcome: tolerance 0.02, no failing check (Section 5.2; not in the notebook). |
| `data/results/exp1C/jasmine_marker_summary.csv` | Experiment 1C marker readout per called state, Jasmine et al. (Appendix Figure A3; not in the notebook). |
| `data/results/exp1C/jasmine_states.csv` | Experiment 1C share called, flagged as novel and released per state, Jasmine et al. (Appendix Figure A3; not in the notebook). |
| `data/results/exp1C/jasmine_within_library.csv` | Experiment 1C post hoc marker readout within each Jasmine et al. library (Section 5.2's 30 to 41 percentage points, 0.30 to 0.41 in the CSV; not in the notebook). |
| `data/results/exp1C/scmuscle_marker_summary.csv` | Experiment 1C marker readout per called state, scMuscle (Appendix Figure A3; not in the notebook). |
| `data/results/exp1C/scmuscle_states.csv` | Experiment 1C state shares, scMuscle (Appendix Figure A3; not in the notebook). |
| `data/results/exp2A/scores.csv` | Experiment 2A: the simulated type's scores per label level, seed and method. |
| `data/results/exp2B/rule.csv` | Experiment 2B rule checks per level, seed and type. |
| `data/results/exp2B/scores.csv` | Experiment 2B: scores of the three types and macro-F1 per level, seed and method. |
| `data/results/exp3/3A_rules.json` | Experiment 3A: the keep rule's outcome for deeper MLPs and for CVAE features as MLP inputs. |
| `data/results/exp3/3A_scores.csv` | Experiment 3A: scores per set, arm and seed set, with release shares (Section 5.5's release rates are the default arm's). |
| `data/results/exp3/3B_rules.json` | Experiment 3B: the keep rule's outcome for the six-layer MLP and its parent-then-subtype head. |
| `data/results/exp3/3B_scores.csv` | Experiment 3B: scores per set, arm and seed set. |
| `data/results/exp3/3C_rules.json` | Experiment 3C: the keep rule's outcome for the two re-balanced final layers. |
| `data/results/exp3/3C_scores.csv` | Experiment 3C: scores per set, arm and seed set. |
| `data/results/exp3/semisupervised_summary.json` | Rule outcome of the semi-supervised CVAE (on 2B's titration). |

### Models (`models/`)

| File | What it is |
|---|---|
| `models/build_report.json` | Checks that the library step and the ten refit networks reproduce the scored runs exactly (`src/demo/build_demo.py` writes it as `BUILD_REPORT.json`). |
| `models/rarebit_clean_e8gate_seed14142.pt` | Clean-label model for donor P1's fold, network seed 14142 (one of five). |
| `models/rarebit_clean_e8gate_seed16180.pt` | The same model, seed 16180. |
| `models/rarebit_clean_e8gate_seed2718.pt` | The same model, seed 2718. |
| `models/rarebit_clean_e8gate_seed27182.pt` | The same model, seed 27182. |
| `models/rarebit_clean_e8gate_seed31415.pt` | The same model, seed 31415. |
| `models/rarebit_noisy_gate_seed14142.pt` | 20%-wrong-label model for donor P1's fold, network seed 14142 (one of five). |
| `models/rarebit_noisy_gate_seed16180.pt` | The same model, seed 16180. |
| `models/rarebit_noisy_gate_seed2718.pt` | The same model, seed 2718. |
| `models/rarebit_noisy_gate_seed27182.pt` | The same model, seed 27182. |
| `models/rarebit_noisy_gate_seed31415.pt` | The same model, seed 31415. |

### Course scripts (`src/`)

| File | What it is |
|---|---|
| `src/build_notebook.py` | Writes `project.ipynb`'s text and code cells: edit it, not the notebook, then execute the notebook to fill in the outputs. |
| `src/comparators.py` | CellTypist and scANVI on a Rarebit run's folds: a port of `src/experiments/exp1/comparators.py` (needs the `compare` extra). |
| `src/figures.py` | Draws the report's Figures 1 to 4 and A1 to A5 from `data/results/` into `figures/`. |
| `src/model.py` | The deliverables as functions: the sample, the two models, their predictions and release, and where they work and fail. |
| `src/plots.py` | The notebook's plots: benchmark, wrong labels, scarce labels, architecture changes, and rare-type F1 on the held-out donor. |
| `src/results.py` | The scored results as tables, one function per result (`benchmark`, `wrong_labels`, `scarce_labels`, `release` and six more). |
| `src/simulations.py` | The benchmark's two simulators (G2, SCV4) and 2A's label titration, regenerating each simulated set from its seed, cell for cell. |

### The Rarebit package (`src/rarebit/`, the model; version 1.2.0.dev0)

| File | What it is |
|---|---|
| `src/rarebit/__init__.py` | The package: its version, its errors, `configure_logging` and `rarebit.train` (one configuration, as `rarebit train` does). |
| `src/rarebit/__main__.py` | Runs the command line as `python -m rarebit`. |
| `src/rarebit/bundle.py` | Saved models: `rarebit export` writes one folder per outer fold; `rarebit predict` types new cells with them. |
| `src/rarebit/calibrated_cvae_stack.py` | Kept for old imports and saved models; the code is now in rarebit.stacking. |
| `src/rarebit/cli.py` | The `rarebit` command (also `python -m rarebit`); `rarebit --help` lists the subcommands. |
| `src/rarebit/count_cvae.py` | The count-native CVAE behind cvae_hvg (`former`), trained on raw counts. |
| `src/rarebit/cvae_qualification.py` | Kept for old imports and saved models; the code is now in rarebit.thresholds, rarebit.diagnostics, rarebit.stress and rarebit.provenance. |
| `src/rarebit/devices.py` | The compute device (`--device`, `RAREBIT_DEVICE`) and PyTorch's CPU thread count. |
| `src/rarebit/diagnostics.py` | Atypicality diagnostics of a call: latent typicality, depth-aware distance cuts and the marker review. |
| `src/rarebit/errors.py` | The errors a user can fix (`RarebitError` and its kinds: input, options, settings, run folders). |
| `src/rarebit/generalized_cvae.py` | Kept for old imports; the code is now in rarebit.nb_cvae (the NB-CVAE of cvae_markers and cvae_boundary). |
| `src/rarebit/genes.py` | The marker-first gene panel, chosen from training cells only. |
| `src/rarebit/harness.py` | Donor-held-out training and prediction for one ensemble configuration (`rarebit train`). |
| `src/rarebit/library.py` | The library: greedy selection over the members of one or more runs, then calibration and release (`rarebit library`). |
| `src/rarebit/logs.py` | Progress records on the `rarebit` logger (`configure_logging`). |
| `src/rarebit/member_variants.py` | Opt-in development arms of the MLP members (`rarebit members --arm`); not defaults. |
| `src/rarebit/mlp_members.py` | The regularized MLP members, trained into a finished run with their weights (`rarebit members`). |
| `src/rarebit/nb_cvae.py` | The NB-CVAE behind cvae_markers (`raw`) and cvae_boundary (`restricted`). |
| `src/rarebit/neighbors.py` | The neighbor vote for cells the release withholds (`rarebit vote`). |
| `src/rarebit/noise.py` | Label-noise estimation, noise-aware calibration and in-fold label cleaning (`rarebit clean`, `rarebit suspects`). |
| `src/rarebit/novelty.py` | The continuous novelty score: how unlike every training type a cell is (`rarebit novelty`). |
| `src/rarebit/prepare.py` | Turns an AnnData of raw counts into a dataset for training (`rarebit prepare`). |
| `src/rarebit/provenance.py` | Provenance of written model files, and a lossless JSON encoding for fitted calibrations. |
| `src/rarebit/pure_cvae_identity.py` | Kept for old imports; the code is now in rarebit.count_cvae (the count-native CVAE of cvae_hvg). |
| `src/rarebit/rare_tissue_cvae.py` | Kept for old imports and saved models; the code is now in five modules (thresholds, diagnostics, stacking, genes, provenance). |
| `src/rarebit/release.py` | The release step for any classifier's donor-held-out probabilities (`rarebit roles`, `rarebit release`, `certify`). |
| `src/rarebit/stacked_cvae/__init__.py` | Training internals: dataset loading, donor folds, member fitting, calibration and evaluation. |
| `src/rarebit/stacked_cvae/artifacts.py` | Artifact checksums, atomic JSON writes, and progress events. |
| `src/rarebit/stacked_cvae/baselines.py` | Fit and replay donor-weighted logistic and centroid comparators. |
| `src/rarebit/stacked_cvae/calibration.py` | Temperature and release thresholds: fitting them, and applying them to predictions. |
| `src/rarebit/stacked_cvae/datasets.py` | Verified count loader for dataset contracts. |
| `src/rarebit/stacked_cvae/evaluation.py` | Per-donor and per-class metrics of the predictions; doublet mixtures and unknown types are scored apart. |
| `src/rarebit/stacked_cvae/inference.py` | Checkpoint reconstruction and deterministic batched prediction. |
| `src/rarebit/stacked_cvae/marker_targets.py` | Stack weight for datasets whose readout rows are restricted (obs.readout_eligible). |
| `src/rarebit/stacked_cvae/models.py` | Member configurations and the supervised encoder comparator. |
| `src/rarebit/stacked_cvae/options.py` | Explicit inputs to member fitting, independent of command-line parsing. |
| `src/rarebit/stacked_cvae/splits.py` | Donor folds and roles. |
| `src/rarebit/stacked_cvae/training.py` | Gene panels, member fitting and checkpoint selection. |
| `src/rarebit/stacked_cvae_v2.py` | Kept for old imports and saved models; the code is now in rarebit.temperature (stable_hash: rarebit.provenance). |
| `src/rarebit/stacking.py` | The two-member stack: one weight blending cvae_hvg with another member, and its application. |
| `src/rarebit/stress.py` | Count perturbations for the stress scenarios of `rarebit train`: depth thinning, gene dropout, ambient RNA and doublets. |
| `src/rarebit/temperature.py` | Probability checks, donor-class weights and temperature scaling (one temperature per fold and method). |
| `src/rarebit/thresholds.py` | Release thresholds and the hierarchical release. |
| `src/rarebit/toy.py` | A small synthetic AnnData of negative-binomial counts for the quick start and the tests (`rarebit toy`). |

### The experiments' scripts (`src/experiments/`, `src/demo/`; as they ran, lab paths replaced)

| File | What it is |
|---|---|
| `src/demo/build_demo.py` | Built this folder's demo from Experiment 1A: donor P1's sample and the two models of its fold, refit and checked against the scored runs. |
| `src/experiments/exp1/build_partC_input.py` | 1C input: the atlas's stroma cells (trained on) and Jasmine et al.'s fibroblasts (predicted only) in one AnnData for `nbcvae prepare`. |
| `src/experiments/exp1/build_partC_scmuscle_input.py` | 1C input for the second query: the atlas's stroma cells and scMuscle's FAPs in one AnnData. |
| `src/experiments/exp1/build_reference.py` | 1C: rebuilds the cell labels of Jasmine et al.'s urethra data (GEO has no labels) from the paper's marker sets. |
| `src/experiments/exp1/citeseq_build_partB.py` | 1A datasets: CITE-seq cells with protein-confirmed rare types, capped at 300 per donor and label, clean and 20% wrong labels. |
| `src/experiments/exp1/citeseq_gates.py` | 1A: the planned protein-only gates for the three rare types (they failed; revised gates replaced them). |
| `src/experiments/exp1/citeseq_gates_amend1.py` | 1A: the revised gates' counts under their two options (option A was used). |
| `src/experiments/exp1/citeseq_marker_look.py` | 1A: a descriptive look at the gate antibodies within the authors' rare labels, after the planned gates failed. |
| `src/experiments/exp1/comparators.py` | The comparator runner the benchmark and Experiments 1A, 1B, 2A and 2B ran (the report uses its CellTypist and scANVI arms). |
| `src/experiments/exp1/partC_readout.py` | 1C readout for Jasmine et al.: state shares, novelty, release and marker readouts (descriptive; no rule). |
| `src/experiments/exp1/partC_readout_v2.py` | 1C readout, general version (used for scMuscle). |
| `src/experiments/exp1/partC_scmuscle_required_genes.json` | 1C: the 110 genes the scMuscle query had to carry. |
| `src/experiments/exp1/partC_scmuscle_required_genes_d13.json` | 1C: the six state marker genes (Pi16, Lsamp, Rxfp1, Hhip, Bmp5, Tnfaip6) the scMuscle readout needs. |
| `src/experiments/exp1/partC_within_library.py` | 1C post hoc: the marker readout within each Jasmine et al. library. |
| `src/experiments/exp1/prepare_partC.py` | 1C: `nbcvae prepare` on the combined AnnData with the atlas's stroma settings. |
| `src/experiments/exp1/prepare_partC_v2.py` | 1C: the same, with the name and traced columns as arguments (used for scMuscle). |
| `src/experiments/exp1/run_partA.sh` | 2A runner: per titration level and seed, Rarebit (train, members, library), CellTypist and scANVI. |
| `src/experiments/exp1/run_partB.sh` | 1A runner: the same steps per CITE-seq dataset (clean and 20% wrong labels). |
| `src/experiments/exp1/run_partC.sh` | 1C runner: Rarebit trained on the atlas's stroma predicts Jasmine et al.'s fibroblasts, then the readout. |
| `src/experiments/exp1/run_partC_scmuscle.sh` | 1C runner for scMuscle's FAPs. |
| `src/experiments/exp1/score_config_partA.json` | 2A: the runs the scorer reads (10). |
| `src/experiments/exp1/score_config_partB.json` | 1A: the runs the scorer reads (2). |
| `src/experiments/exp1/score_exp1.py` | The scorer of 2A, 1A, 2B and 1B (one configuration each), fixed before the first run: recall, precision, F1 and the preset rule. |
| `src/experiments/exp1/score_partA_when_done.sh` | Runs the 2A scorer once, when Part A finishes. |
| `src/experiments/exp1/score_partB_when_done.sh` | Runs the 1A scorer once, when Part B finishes. |
| `src/experiments/exp1/sim_partA.py` | 2A: the G2 simulations (12 subjects of 3,000 cells, seeds 41 and 42), from the benchmark's G2 simulator. |
| `src/experiments/exp1/titrate_partA.py` | 2A: cuts the simulated type's labels to 75, 30, 15, 8 and 3 per subject. |
| `src/experiments/exp2/copy_data.py` | 3A: copies 2A's eight datasets and 1A's two into this experiment and checks the copies. |
| `src/experiments/exp2/featcheck_exp2.py` | 3A: checks the CVAE fits that the CVAE-feature arm reads (files, donors, checksums). |
| `src/experiments/exp2/figures_exp2.py` | 3A figures, written before any result existed (layout revised after scoring; plotted values unchanged). |
| `src/experiments/exp2/gpu_smoke_exp2.py` | 3A: a GPU check on the toy data: the default arm must equal the package's members, and the two changes must run. |
| `src/experiments/exp2/guard_null_reference.py` | 3A: how often the keep rule's macro-F1 guards would fail from seed variation alone, computed without new data. |
| `src/experiments/exp2/pipeline_exp2.py` | 3A pipeline: checks, trainings and readouts of the default and the two changes (deeper MLPs, CVAE features). |
| `src/experiments/exp2/score_exp2.py` | 3A scorer and keep rule, fixed before any training. |
| `src/experiments/exp3/build_exp3_base.py` | 2B base dataset: the CITE-seq cells capped at 1,000 per donor and label, clean labels. |
| `src/experiments/exp3/describe_exp3.py` | 2B description without a rule, run once after the scorers: the rare types' precision and F1, other rare types and the release. |
| `src/experiments/exp3/launch_v2_if_capped.sh` | 2B: relaunches the runner with a 35 GPU-hour cap if the first stopped at its 25-hour cap. |
| `src/experiments/exp3/run_exp3.sh` | 2B runner: per dataset, Rarebit's default, CellTypist and scANVI, and semi-supervised Rarebit on the titrated sets; then it scores once. |
| `src/experiments/exp3/run_exp3_v2.sh` | 2B runner with the 35 GPU-hour cap. |
| `src/experiments/exp3/score_config_q1.json` | 2B: the runs the scorer reads (9). |
| `src/experiments/exp3/score_exp3_q2.py` | 2B's second scorer: Rarebit's default against semi-supervised Rarebit (Appendix Table A6's semi-supervised row). |
| `src/experiments/exp3/titrate_exp3.py` | 2B titrations: each rare type keeps its label on at most 10, 5, 2 or 1 cells per donor, with two seeds. |
| `src/experiments/exp4/figures_exp4.py` | 3B figures: the default, 3A's deeper MLPs and the two 3B changes. |
| `src/experiments/exp4/gpu_smoke_exp4.py` | 3B: a GPU check on the toy data: the default arm equals the package's members, and the two changes run. |
| `src/experiments/exp4/pipeline_exp4.py` | 3B pipeline: checks, trainings and readouts of the six-layer MLP and its parent-then-subtype head. |
| `src/experiments/exp4/score_exp4.py` | 3B scorer: 3A's keep rule for the two changes, against 3A's stored default. |
| `src/experiments/exp5/build_exp5.py` | 1B data: the CITE-seq set capped at 1,000 with 20% wrong labels in two draws, and its checks. |
| `src/experiments/exp5/describe_exp5.py` | 1B description without a rule (release and calls per type), run once after the scorer. |
| `src/experiments/exp5/figures_exp5.py` | 1B figure: recall and precision of the three types by method, clean beside wrong labels. |
| `src/experiments/exp5/post_hoc_checks_exp5.py` | 1B checks added after the scores were read (release outcomes, make-up of the wrong labels). |
| `src/experiments/exp5/run_exp5.sh` | 1B runner: the two wrong-label draws, with Rarebit, CellTypist and scANVI. |
| `src/experiments/exp5/score_config_exp5.json` | 1B: the runs the scorer reads (2). |
| `src/experiments/kitlib.py` | The helper the 3A to 3C scorers import for macro-F1 and accuracy (`score`), as released with `nbcvae` 1.1.0. |
| `src/experiments/p3/check_rules_p3.py` | 3C: recomputes the keep rule from the scores, independently of the scorer. |
| `src/experiments/p3/figures_p3.py` | 3C figures, written before any result existed (layout revised after scoring; plotted values unchanged). |
| `src/experiments/p3/gpu_smoke_p3.py` | 3C: a GPU check on toy data that the re-balancing option leaves the default unchanged and the re-balanced layers differ. |
| `src/experiments/p3/pipeline_p3.py` | 3C pipeline: checks, trainings and readouts of the two re-balanced final layers. |
| `src/experiments/p3/rule_reference_p3.py` | 3C: a reference for the keep rule, computed without new data. |
| `src/experiments/p3/score_p3.py` | 3C scorer and 3A's keep rule, fixed before any training. |
| `src/experiments/p3b/figures_stage0_p3b.py` | 3C follow-up: the figure of its premise check. |
| `src/experiments/p3b/gpu_smoke_p3b.py` | 3C follow-up: the same GPU check for the label-trust option and its two final layers. |
| `src/experiments/p3b/pipeline_p3b.py` | 3C follow-up pipeline: the premise check, and the trainings that would have followed it. |
| `src/experiments/p3b/rule_reference_p3b.py` | 3C follow-up: a reference for its development rule, written before its plan was fixed. |
| `src/experiments/p3b/score_p3b.py` | 3C follow-up: the scorer of those trainings (never run: the premise check stopped the follow-up). |
| `src/experiments/p3b/stage0_p3b.py` | 3C follow-up: the premise check on stored predictions, run before any training; it stopped the follow-up. |
| `src/experiments/predict/check_predict.py` | 4.2: checks that the saved models and `nbcvae predict` reproduce the stored calls. |
| `src/experiments/predict/run_checks.sh` | 4.2: the runner of those checks. |

## Limitations and next steps

- **Version.** The report used versions 1.0.0 (most of the benchmark) and 1.1.0 (then `nbcvae`); this is 1.2.0.dev0,
  whose fixes change some outputs. The sample's calls and release decisions are the same for every cell; nothing else
  was rerun.
- **Reproduction.** Rerunning the experiments needs the public datasets and the lab's servers (the scripts' paths are
  placeholders). Making them run elsewhere is the next step.
- **Comparison.** The tools ran once per setting with a fixed protocol and no tuning, while Rarebit had been tuned on
  earlier datasets; CellTypist also trained on one more donor's labels and was unseeded, and scANVI saw the held-out
  cells without labels (settings in `src/comparators.py`). Not yet tried: scANVI with Experiment 2B's hidden-label
  cells, CellTypist on Rarebit's gene panel, and more seeds per tool.
