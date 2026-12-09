# How Rarebit was compared with CellTypist and scANVI

One script, [`project/src/experiments/exp1/comparators.py`](../project/src/experiments/exp1/comparators.py), ran both
tools on each Rarebit run's own donor folds: the same training labels, scored on the same held-out donors by each
method's most probable type (Rarebit's before its release step); the table below gives the donors each method fit.
[`project/src/comparators.py`](../project/src/comparators.py) is its port to this package, for new runs. The tools:
CellTypist (Domínguez Conde et al., Science 2022) and scANVI (Xu et al., Molecular Systems Biology 2021) in scvi-tools
(Gayoso et al., Nature Biotechnology 2022).

## What each method received

| | Rarebit | scANVI | CellTypist |
|---|---|---|---|
| Version | 1.0.0 in most of the benchmark (1.1.0 for skin fibroblasts and Parse) and 1.1.0 in Experiments 1 to 3 (then `nbcvae`), package defaults | scvi-tools 1.3.3 | 1.7.1 |
| Genes | its 1,000-gene panel, chosen per fit from the training donors | the same panel for that fold | every gene, then its own feature selection |
| Marker lists | used only to put genes into the panel first, never as labels | none (it gets the marker genes through the panel) | none |
| Labeled cells | development donors; final members leave out the checkpoint donor | the same cells as Rarebit's final members | all development donors |
| Cells without a label | not used | not used in training | not used |
| Held-out cells | only predicted | mapped without labels by scANVI's query step (100 epochs) | only predicted |
| Settings | defaults, chosen on earlier datasets | 2 layers, 30 latent dimensions, negative-binomial, donor as batch; pretrained without labels, then 20 epochs with labels; one fixed protocol | defaults except feature selection on (not CellTypist's default); not tuned |
| Seed | fixed | 2718 | none: repeated runs differ slightly |

Training labels were identical for all three in every comparison, including IFNB's marker-derived labels and the sets
with wrong labels. Cells whose labels were removed in the scarce-label tests went to no method. (Rarebit's
semi-supervised mode, which can learn from them, changed rare-type recall by -0.0009 against its own default and is
not a default.)

## Where the comparison is uneven

| Difference | Favors |
|---|---|
| scANVI's query step adapts to the held-out donors' cells (without their labels); the others never see them | scANVI |
| CellTypist trains on one more donor's labels (no checkpoint donor) | CellTypist |
| Rarebit's defaults were chosen on earlier datasets, including other seeds of both simulators used here; CellTypist ran untuned and scANVI with one fixed protocol | Rarebit |
| Rarebit and scANVI read a panel that starts with the declared marker genes; CellTypist reads every gene | unclear |
| scANVI was not given the hidden-label cells of the titration as unlabeled training cells, which it can use | Rarebit |
| Each method ran once per setting; CellTypist was not seeded | none |

The preset rules allowed 0.02 for run-to-run variation. CellTypist's unseeded variation was measured only on toy data,
where two pairs of runs disagreed on 0.8% and 1.7% of 120 test cells, not on the real sets.

## Running it

```bash
pip install -e ".[compare]"
```

```bash
python project/src/comparators.py --contract C --run RUN --out OUT --arms celltypist scanvi_panel
```

Each arm writes `OUT/<arm>/<fold>/predictions.csv.gz`, the frame Rarebit writes for its own methods.
`--celltypist-seed N` makes CellTypist repeat. CellTypist needs more than 300 genes, so use
`rarebit toy --output toy600/toy.h5ad --n-genes 600` rather than the quick start's 200-gene data. On toy data this
port matched the original script: identical scANVI outputs, and CellTypist outputs within the original's own
run-to-run variation.
