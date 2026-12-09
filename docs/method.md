# How Rarebit works

| Step | What happens |
|---|---|
| Folds | Whole donors are held out: per fold, test, temperature, threshold and development donors (below). |
| Members | Two CVAEs and four regularized MLPs are trained on the development donors. |
| Library | Greedy selection with replacement (Caruana et al., 2004) picks a weighted blend of members per fold, on out-of-fold predictions. |
| Calibration | One temperature, fitted on held-out donors, rescales the blend. |
| Release | A type's calls are released only below an error bound; otherwise its parent group, otherwise review. |
| Novelty | A score of how unlike every training type a cell is; it does not change the release. |

The IFNB, simulation and 31-dataset numbers on this page come from unpublished development runs; their data and
scripts are not included. The CS 284A results are in [What has been tested](evaluation.md).

## Members

| Member | Code name | Model | Seeds |
|---|---|---|---|
| cvae_markers | `raw` | NB-CVAE: class-prototype mixture prior, prototype-energy head, class graph from training donors | 3 |
| cvae_hvg | `former` | count-native CVAE: identity and state latents, group-DRO over donor-by-class groups | 1 |
| mlp, mlp_smooth | `e8`, `e7` | MLP on log counts (dropout 0.3, weight decay 0.1, count augmentation); label smoothing 0.1 for `e7` | 5 each |
| mlp_gate, mlp_gate_smooth | `e8gate`, `gate` | the same with a learned soft gene gate (64-unit bottleneck, L1) | 5 each |

mlp_plain (`encoder`, two layers of 256) is trained in every run for its gene panel, and pooled only when the
regularized MLPs are absent; cvae_boundary (`restricted`) is fitted unless `--reduced-comparators` is set, outside the
default pool. A run's own readout, `global_former_raw`, blends cvae_hvg and cvae_markers with one weight chosen on
out-of-fold predictions; every run also fits a logistic regression and a nearest-centroid classifier as comparators.

- **Why these MLPs.** On IFNB (blood cells of 8 donors, control and interferon-beta stimulated) the default pool beat
  the earlier one (cvae_hvg, cvae_markers, mlp_plain): +0.008 macro-F1 with clean labels, +0.026 and +0.041 with 20%
  random or similar-type noise, +0.07 to +0.10 with 5-30% of labels kept.
- **Where the weight goes.** On 31 development datasets, the MLPs carried 92% of the libraries' selected weight
  (mlp_gate 45%, mlp_gate_smooth 21%, mlp 16%, mlp_smooth 10%, cvae_hvg 6%, cvae_markers 3%).

## Training

| Setting | Default |
|---|---|
| Gene panel | 1,000 genes from the training donors only: declared marker genes first (up to a third), then high-dispersion, class-contrast and closest-pair genes; cvae_hvg takes the most overdispersed genes |
| Sampling | weight 1/sqrt(n), n the size of the cell's donor-by-class group, counted as 12 if smaller |
| Batch, epochs | 512, up to 60; early stopping on a separate checkpoint donor (patience 7, or 10 for the regularized MLPs) |
| CVAE class head | learns at 20 times the base rate (`--head-lr-multiplier`); cvae_markers and cvae_boundary average their top three checkpoints when better |
| Small groups | cvae_hvg keeps donor-by-class groups under 12 cells in its loss (`--retain-rare-supervision`) |
| Seeds | averaged within a member |

These defaults came in with 1.0.0, replacing batch 2048, 25 epochs and one learning rate ([CHANGELOG](../CHANGELOG.md)).
On IFNB they raised cvae_markers by +0.009 to +0.051 macro-F1 and `global_former_raw` by +0.02 to +0.10; the default
library moved by +0.000 to +0.003.

## Calibration and release

Each class gets the most inclusive probability threshold whose pooled error, on the threshold donors plus every
development donor scored by models that never saw it, has a one-sided 90% upper bound of at most 10% (standard error
clustered by donor; at least 3 donors and 12 calls). The temperature is fitted on the temperature donors plus the same
development donors. Parent groups get the same. A cell is released
as its type (`broad_identity`), else as its parent group (`parent_only`), else marked `review_required`; its most
probable type (`prediction`) and probabilities (`p_<class>`) are always reported. The library uses the thresholds
only; a run's `global_former_raw` readout also withholds cells it flags as atypical.

- **Measured.** On the benchmark's 11 confirmation sets this rule released 6.6 points more cells than 1.0.0's, with no
  rise in the error among released calls (mean over the sets); the mean share of donors above 10% error rose by 1.2
  points, most on Lake 2025 epithelial (about 15 cells per donor and type).
- **Caveat.** The bound is nominal. In simulation it held in 74% to 93% of replicates when six or more donors differ,
  was too lenient with few calls (a type above 10% true error released in 2.4% to 17.5% of replicates at 12 to 150
  calls), and choosing the threshold with the most calls added false releases in 12 of 100 settings.

| Option (`rarebit library`, `rarebit release`) | Effect |
|---|---|
| `--calibration` | `every_donor_bound` (default since 1.1.0); `every_donor_floor` (worst donor with at least 12 calls: lower error, fewer released); `held_out` (1.0.0: temperature donors and 2 threshold donors) |
| `--release-target-error`, `--release-level`, `--release-min-calls`, `--release-min-donors` | a stricter or looser release (an exact one-sided 90% binomial bound of 10% needs at least 22 error-free calls); level and donors apply to `every_donor_bound` only |
| `--release-support` | per fold and type: calibration calls, donors, threshold or what blocked it |
| `--noise-aware-calibration` (`rarebit library` and `train` only) | with `held_out`: corrects for estimated label noise above 5%; in simulation true error stayed at 2.5% to 9.5% for models 88% to 97% accurate but reached 12% to 17% at 79% to 84% |

## Novelty score

`novelty_score` (0 to 1) averages three depth-matched percentiles against the threshold donors' cells: one minus
`global_former_raw`'s top probability, cvae_markers' latent distance and the reconstruction residual.
`novelty_flag_5pct` marks cells above the threshold donors' 95th percentile.

- With one IFNB type withheld at a time it ranks the unseen type above known cells (mean AUROC 0.79) and flags 27%
  of it at 5% of known cells flagged. A marker list for a suspected type does better (0.93): a high score is a
  reason to look, not a call.
- Small rare types score high too (62% flagged at 6 cells per donor), so `novelty_within_type` averages the same
  percentiles among the threshold donors' cells the library calls the same type, without depth matching (with at
  least 10 of them).

## Held-out-donor folds

| Role | Donors per fold | Used for |
|---|---|---|
| test | 1 per fold, n folds for n donors (about n/k with `--outer-folds k`) | predicted only |
| temperature | 1, or 2 when at least 10 donors remain | the temperature |
| threshold | 2 | the release thresholds |
| development | the rest | training: 3 inner folds give out-of-fold predictions; the final members are refitted, one donor picking the checkpoint |

Every cell is predicted once, by models, weights and thresholds that never saw its donor. Folds are a fixed function
of the donor names (sha256, seed 20260906).
