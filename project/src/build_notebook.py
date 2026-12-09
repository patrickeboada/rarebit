"""Writes project.ipynb: the notebook's text and code live here, so edit this file, not the notebook. Run it from the
project folder, then execute the notebook to fill in its outputs and export the HTML:

    python src/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace project.ipynb
    jupyter nbconvert --to html project.ipynb

The notebook's metadata (kernel and language) is kept from the existing project.ipynb.
"""
from pathlib import Path

import nbformat as nbf

NOTEBOOK = Path(__file__).resolve().parents[1] / "project.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Rarebit: rare cell types under scarce and wrong labels

Rarebit assigns cell types to single-cell RNA-seq data and is built for rare cell types. It is trained on labeled cells
and types cells of donors it has not seen. For each cell it reports the most likely type with calibrated
probabilities, whether that call is released (only if an upper bound on the type's error rate is at most 10%;
otherwise the cell gets its broader parent group or is left for review), and a novelty score.

This notebook shows:

1. **The model**: how Rarebit works, and the two trained models in `models/`.
2. **The data sample**: one held-out donor's cells (`data/`), and the simulated data, regenerated from their seeds
   (`src/simulations.py`).
3. **Predictions**: both models type every cell of that donor, the release step decides which calls to stand
   behind, and examples show where the model works and where it fails.
4. **Performance**: against scANVI and CellTypist on held-out donors: a benchmark, wrong training labels
   (Experiment 1), scarce training labels (Experiment 2) and changes tested to raise rare-type recall (Experiment 3).

The functions it calls are in `src/`: `model.py` (sample, models, predictions), `results.py` (the scored results in
`data/results/`), `simulations.py` (the simulated data) and `plots.py`. The Rarebit package is `src/rarebit`. It runs
in seconds on a laptop CPU.
""")
code("""
import sys
import time
import warnings
from pathlib import Path

START = time.time()
sys.path.insert(0, str(Path("src").resolve()))   # the rarebit package and this project's functions
import pandas as pd
import model
import plots
import results
import simulations

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)
""")

# --------------------------------------------------------------------------------------------------- the model
md("""
## 1. The model

| Step | What happens |
|---|---|
| Folds | Whole donors are held out: per fold, a test donor, a temperature donor (two with many donors), two threshold donors, and the development donors that train the members. |
| Members | Two generative CVAEs (negative-binomial counts) and four regularized MLPs (five seeds each) are trained on the development donors; rare donor-by-type groups are drawn more often. |
| Library | Greedy selection with replacement blends the members that best predict donors left out of training. |
| Calibration | One temperature, fitted on held-out donors, rescales the blend. |
| Release | A type's calls are released only where a one-sided 90% upper bound on that type's error is at most 10%; otherwise the parent group, otherwise review. |
| Novelty | A score of how unlike every training type a cell is; it does not change the release. |

Every cell is predicted by models, weights and thresholds that never saw its donor. The two saved models below are
Rarebit's for one held-out donor of the CITE-seq blood set (Experiment 1A), one trained with clean labels and one with
20% of training labels set to a random wrong type. For this fold the library chose a single member in each run (a
gated MLP), so each model is the mean of that member's five networks, with the run's temperature and release
thresholds.
""")
code("""
models = {run: model.load_model(run) for run in model.RUNS}
pd.DataFrame({model.RUNS[run]: model.describe_model(m) for run, m in models.items()})
""")
code("""
models["clean"].networks[0]   # one of the five networks: a soft gate on the 1,000 genes, then two 256-unit layers
""")

# ----------------------------------------------------------------------------------------------- the data sample
md("""
## 2. The data sample

All cells of one held-out donor (P1) of the CITE-seq blood set (Hao et al. 2021), as raw RNA counts, capped at 300
cells per label as in the experiment. For the three rare types (HSPC, pDC and plasmablasts) the truth is the authors'
label confirmed by surface protein; the other types keep the authors' label. The file also holds the calls of each
method in the scored runs, for comparison.

Only this sample is stored with the project (the course allows 5 MB of data). The full data of the larger sources are
referenced, not copied: the README's Data sets table gives each source's accession or reference.
""")
code("""
sample = model.load_sample()
model.describe_sample(sample).to_frame("donor P1")
""")
md("""
### The simulated data

Eight of the benchmark's confirmation sets, its 18 simulated development sets and Experiment 2A are simulated: six
cell types in 12 simulated subjects, two of them rare (Rare and UltraRare, about 2.5% and 0.5% of cells). Their counts
are not stored here: `src/simulations.py` holds the code of the two simulators that made them (G2 and SCV4) and
regenerates each set from its seed, cell for cell. One more benchmark set, `g2_nb_noise00_s21_lab10`
(`g2_nb_noise00_s21` with 90% of its labels hidden), also needs a label-hiding step that is not included here.
""")
code("""
results.simulated_sets()
""")
md("""
One confirmation set of the benchmark (Appendix Table A1), regenerated: G2 with negative-binomial counts and 20% of
training labels swapped to a neighboring type (`g2_nb_noise20_s21`). Each type has 35 marker genes of its own, but
Sibling's profile is 65% Common_A's and Rare's is 70% Sibling's. Rare cells express Common_A's markers more than their
own, and Sibling's almost as much; UltraRare keeps a distinct profile. Below, the mean expression (log1p of counts per
10,000) of each type's 35 marker genes in the cells of each type.
""")
code("""
sim = simulations.g2(21, noise=0.2)
print(f"{sim.name}: {len(sim.cells):,} cells, {len(sim.genes):,} genes, {sim.cells.subject.nunique()} subjects")
simulations.composition(sim)
""")
code("""
simulations.marker_programs(sim).round(2)
""")
md("""
Experiment 2A's simulations (G2, seeds 41 and 42) have 3,000 cells per subject. In every training subject the
titrated type, Common_A, keeps its training label on only 75, 30, 15, 8 or 3 cells; its other cells keep their counts
but lose the label, so no method trains on them, and test subjects are scored on the true type. The first subject of
seed 41:
""")
code("""
first = simulations.g2(41, cells_per_subject=3000, subjects=1)
simulations.titration(first)
""")

# --------------------------------------------------------------------------------------------------- predictions
md("""
## 3. Predictions on the held-out donor

Each model blends its networks' probabilities and calls the most probable type; the release step then decides, per
cell, whether to release the type, its parent group (for example "CD4 T") or nothing. The predictions are the same as
the scored runs' for every cell.
""")
code("""
probabilities = {run: model.predict(m, sample) for run, m in models.items()}
frames = {run: model.release(m, sample, probabilities[run]) for run, m in models.items()}
pd.DataFrame({model.RUNS[run]: pd.concat([model.matches_scored_run(models[run], sample, frames[run]),
                                          model.release_outcomes(frames[run])]) for run in models})
""")
md("""
With clean labels the release step stands behind most calls and sends most of the rest to a parent group. With 20%
wrong labels no type gets a release threshold in this fold, so every call is left for review: the thresholds count
errors against the calibration donors' training labels, 20% of which are wrong. The calls themselves change little
(below); what is lost is the release.

**How well the models do on this donor.** Recall, precision and F1 of the three rare types for Rarebit and the two
published tools, trained in the same fold with the same labels (CellTypist on all four development donors, scANVI on
the three that Rarebit's members fit; their calls are stored in the sample).
""")
code("""
all_calls = {run: model.all_calls(models[run], sample, probabilities[run]) for run in models}
scores = {model.RUNS[run]: model.rare_type_scores(sample, all_calls[run]) for run in models}
model.rare_type_table(scores)
""")
code("""
pd.DataFrame({model.RUNS[run]: model.macro_f1(sample, all_calls[run]) for run in models}).T.rename_axis(
    columns="macro-F1, all 31 types")
""")
code("""
plots.rare_type_f1(scores);
""")
md("""
### Where the model works and where it fails

The most confident correct calls of each rare type (clean labels), then every rare-type error of each model: rare
cells called something else (missed) and other cells called a rare type (false calls), with the runner-up type and the
release outcome. Probabilities are temperature-scaled. The stored_novelty columns are the scored run's novelty score
and 5% flag: the score needs the run's two CVAE members, which the saved models do not include.
""")
code("""
ranked = {run: model.ranked_calls(models[run], sample, frames[run]) for run in models}
model.confident_rare_calls(ranked["clean"])
""")
code("""
model.rare_type_errors(ranked["clean"])
""")
code("""
model.rare_type_errors(ranked["noisy"])
""")
code("""
model.changed_calls(sample, all_calls["clean"]["Rarebit"], all_calls["noisy"]["Rarebit"]).to_frame(
    "20% wrong labels against clean")
""")

# --------------------------------------------------------------------------------------------------- performance
md("""
## 4. Performance

Rarebit, scANVI and CellTypist were trained in the same donor folds with the same labels (CellTypist on all of a
fold's development donors, scANVI and Rarebit's final members without its checkpoint donor) and scored on donors held
out from training, under decision rules fixed before scoring; scores use each method's most probable type. The tables
are the experiments' scored outputs (`data/results/`).

### Benchmark

Macro-F1 (F1 averaged over cell types) on held-out subjects, as in the report's Appendix Table A1. Rarebit was
developed on the development sets and then scored once on 10 confirmation sets; rare-type F1 averages the types under
3% of cells.
""")
code("""
table = results.benchmark()
for row, r in table[table.best != "Rarebit"].iterrows():
    print(f"{r.best} ahead of Rarebit: {row}, by {r[r.best] - r.Rarebit:.4f}")
table.round(3)
""")
code("""
plots.benchmark(table);
""")
md("""
Appendix Table A1's simulations row is the mean macro-F1 of eight sets; set by set (rare-type F1: Rare and UltraRare):
""")
code("""
results.simulation_scores().round(3)
""")
md("""
The stored per-cell calls of these eight sets (`benchmark/simulation_calls.csv.gz`; Rarebit's are version 1.0.0's, as
scored) give the same scores, and show each rare type's F1 and where each method put the rare types' cells. Missed
Rare cells were mostly called Sibling, the type Rare's profile is built from (part 2).
""")
code("""
sim_calls = results.simulation_calls_scores()
check = sim_calls["check"]
print(f"Recomputed from the calls, macro-F1 and rare-type F1 equal the table in {int(check.equal.sum())} of "
      f"{len(check)} set-method pairs")
sim_calls["rare_f1"].round(3)
""")
code("""
sim_calls["rare_calls"].round(3)   # the Rare and UltraRare cells of all 8 sets: the share each method called each type
""")
md("""
### Experiment 1A and 1B: wrong training labels

Three rare blood types confirmed by surface protein (HSPC, pDC, plasmablasts), with 20% of training labels set to a
random wrong type: 1A caps each donor's cells at 300 per label; 1B at 1,000, in two draws of wrong labels. The preset
rule asked Rarebit's recall and F1 of each rare type to be at least the better tool's minus 0.02.
""")
code("""
wrong = results.wrong_labels()
print(f"HSPC calls in 1B ({wrong['hspc_calls'].attrs['true HSPC']} true HSPC):")
wrong["hspc_calls"]
""")
code("""
print("Rare-type precision with 20% wrong labels (lowest per method in the last row):")
wrong["precision"].round(3)
""")
code("""
wrong["macro_f1"].round(3)
""")
code("""
checks = wrong["rule_checks"]
print(f"Recall and F1 within 0.02 of the better tool's in {int(checks['within 0.02'].sum())} of {len(checks)} checks")
plots.wrong_labels(wrong);
""")
md("""
### Experiment 2: scarce training labels

**2A**: a simulated type whose training labels are cut from 75 to 3 per subject (2.5% to 0.1% of a subject's cells).
**2B**: the three rare blood types of Experiment 1, each keeping its training label on all or at most 10, 5, 2 or 1
cells per donor (two titration seeds). The same rule as Experiment 1 applied; the levels marked * (3 per subject, 1
per donor) were set outside it in advance and are reported only.
""")
code("""
scarce = results.scarce_labels()
rule = scarce["rule_2a"]
print(f"2A rule settings passed: {int(rule.passes.sum())} of {len(rule)}")
scarce["recall_2a"].round(3)
""")
code("""
pd.concat({"rare-type F1": scarce["rare_f1_2b"], "rare-type recall": scarce["recall_2b"],
           "macro-F1, all 31 types": scarce["macro_f1_2b"]}, axis=1).round(3)
""")
code("""
rule = scarce["rule_2b"]
low, high = scarce["precision_2b"]
print(f"2B rule checks passed: {int(rule.passes.sum())} of {len(rule)}; "
      f"Rarebit's rare-type precision {low:.3f} to {high:.3f}")
plots.scarce_labels(scarce);
""")
md("""
### Experiment 3: changes tested to raise rare-type recall

Each change was scored against the default model retrained in the same experiment (3B reused 3A's), over three
groups of sets (titration: 2A's simulated type; CITE-seq: the protein-confirmed types; natural rare types), each with
three sets of random seeds (the report's Figure 4 calls them seed roots). A change was kept only if its gain was at
least +0.020, positive with every seed set and not below -0.010 in any group, and if macro-F1 and rare-type precision
stayed within preset limits on every guard set. None was kept.
""")
code("""
changes = results.architecture_changes()
changes.style.format("{:+.4f}", subset=["titration", "CITE-seq", "natural", "rule gain", "lowest seed set",
                                        "highest seed set", "bar"])
""")
code("""
plots.architecture_changes(changes);
""")
code("""
results.other_changes().style.format({"gain in rare-type recall": "{:+.4f}"})
""")
md("""
### The release step

The share of cells the release step released as their type, and the error among them, under the default calibration
since 1.1.0 (part 1's upper bound, computed on the threshold donors and every development donor). With wrong training
labels it released almost nothing; on stimulated cells, after
training on unstimulated ones, its error rose above its 10% target.
""")
code("""
results.release().style.format("{:.1%}", na_rep="none released")
""")

# -------------------------------------------------------------------------------------------------------- summary
md("""
## 5. Summary

- **Benchmark**: Rarebit had the highest mean macro-F1 on the 10 confirmation sets (0.918, against 0.889 for scANVI
  and 0.842 for CellTypist) and the highest rare-type F1 (0.869, against 0.790 and 0.747); in the other rows of
  Appendix Table A1 it was highest in all but Parse, where scANVI was 0.0033 higher.
- **Wrong labels**: with clean or 20% wrong labels, its rare-type recall and F1 stayed within 0.02 of the better
  tool's in all 12 checks. With wrong labels its precision stayed at 0.973 or higher, while scANVI's fell to 0.640 and
  CellTypist's to 0.395; the tools over-called stem cells (up to 492 and 722 calls for 327 true HSPC).
- **Scarce labels**: on the simulated type it passed all 8 rule settings, with recall above both tools from 30 to 8
  labels per subject; on the rare blood types it had the highest macro-F1 over all 31 types at every label level, but
  its recall fell behind CellTypist at 2 labels per donor (17 of 21 checks passed), and at 1 label per donor, outside
  the rule, scANVI had the higher rare-type F1 and recall.
- **What did not work**: no architecture change met its rule; with 20% wrong labels the release step released almost
  nothing, and on a condition shift its error among released calls (12.0%) exceeded the 10% target.
""")
code("""
print(f"Total run time: {time.time() - START:.1f} s")
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = nbf.read(NOTEBOOK, as_version=4).metadata
nbf.write(nb, NOTEBOOK)
print(f"wrote {len(cells)} cells to {NOTEBOOK.name}")
