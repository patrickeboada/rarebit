# What has been tested

Rarebit 1.0.0 (most of the benchmark) and 1.1.0 (then named `nbcvae`), with package defaults, against scANVI and
CellTypist on donors held out from training, under rules fixed before scoring (CS 284A report, unpublished). All three
were trained on the same labels in the same donor folds (CellTypist on all of a fold's development donors, scANVI and
Rarebit's final members without its checkpoint donor) and scored by their most probable type, before Rarebit's release
step ([how they were run](comparisons.md)). Every number is recomputed from the scored tables in
[project/](../project/README.md).

## Results

| Test | Rarebit | scANVI | CellTypist |
|---|---|---|---|
| Benchmark, 10 confirmation sets: mean macro-F1 | **0.918** | 0.889 | 0.842 |
| Benchmark: mean rare-type F1 | **0.869** | 0.790 | 0.747 |
| 20% wrong labels: lowest precision on three rare blood types | **0.973** | 0.640 | 0.395 |
| 20% wrong labels: calls for 327 true stem cells (HSPC), two draws | **324, 328** | 478, 492 | 670, 722 |
| Blood with three rare types (CITE-seq), all labels: macro-F1 over all 31 types | **0.907** | 0.889 | 0.841 |

- **Benchmark.** Highest macro-F1 in every row of the report's benchmark table but one (Parse blood cells, 0.0033
  behind scANVI); the table shows the eight simulated sets as one mean row.
- **Types with a known truth** (a simulated type scarce in the training labels; rare blood types whose labels were
  confirmed by surface protein, with clean or 20% wrong training labels): in all 20 rule checks, Rarebit's recall
  and F1 were never more than 0.02 below the better tool's.
- **Scarce labels.** On the simulated type, its recall was above both tools with 30 to 8 labeled cells per donor
  (the 1% to 0.25% label levels), with more false calls than scANVI (precision 0.988 or higher for every
  method). With the blood types' labels cut, it had the highest macro-F1 over all 31 types at every label level
  (all, 10, 5 and 2 per donor) and passed 17 of 21 checks; the four misses were recall
  at 2 labels per donor, where CellTypist, trained on one more donor's labels, was the better tool (scANVI tied it
  once).
- **Release step.** With clean labels it released 93.3% of IFNB (blood cells of 8 donors, control and
  interferon-beta stimulated) and 88.0% of CITE-seq cells (4.8% and 5.3% of them
  wrong; Experiment 3's retrained default).

## What did not work

- With 20% wrong training labels, the release step released almost nothing.
- Trained on unstimulated IFNB cells and tested on stimulated ones, 12.0% of its released calls were wrong, above its
  10% target.
- No change aimed at rare-type recall met its rule (deeper or wider MLPs, CVAE features, rebalanced final layers, a
  parent-then-subtype head), so none is a default; a noise-robust final layer was stopped by its premise check before
  any training. The deeper MLP and the CVAE features remain opt-in (`rarebit members --arm A2`, `--arm G1`), as do
  the rebalanced final layers (`--arm B0 --rebalance-dirs R1=DIR,R2=DIR`); the six-layer MLP and its
  parent-then-subtype head were not carried over.

The 1.0.0 defaults were adopted under pre-registered rules and confirmed on 11 datasets held out from development
(8 fresh-seed simulations, Lake 2025 kidney epithelial and endothelial, Xu 2023 kidney; the benchmark table shows 10,
without kidney epithelium); see the [CHANGELOG](../CHANGELOG.md).

## History

Rarebit grew out of an NB-CVAE ensemble that labeled the cells of a single-cell atlas. Versions 0.1.0 to 1.1.0 were
developed under the name `nbcvae`; 0.1.0 was cut from the atlas's own training code and checked against the atlas's
labels ([PROVENANCE](../PROVENANCE.md)). The study-specific configurations that `nbcvae` carried are not part of this
repository.
