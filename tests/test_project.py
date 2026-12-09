"""The CS 284A project folder (project/): its saved models, run with this package, give the calls and release decisions
scored in the report for every cell of the sample; the notebook's functions give the report's headline results and
draw their plots; the report's figures draw from the tables; the comparator runner loads without the published
tools."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse


HERE = Path(__file__).resolve().parents[1] / "project"


def test_saved_models_give_the_scored_calls_and_release_decisions():
    """model.py (the notebook's functions) loads the two saved models and gives the scored run's call and release
    decision (label and level: NK is both a type and a parent group) for every cell of the sample."""
    model = _load("model")
    sample = model.load_sample()
    for run in model.RUNS:
        m = model.load_model(run)
        assert len(m.networks) == 5
        frame = model.release(m, sample, model.predict(m, sample))
        same = model.matches_scored_run(m, sample, frame)
        assert same["same call"] == same["same release decision"] == same["cells"] == len(sample.cells)


def test_notebook_results_and_plots():
    """results.py gives the report's headline numbers, and plots.py draws each figure from them."""
    import matplotlib

    matplotlib.use("Agg")
    results, plots = _load("results"), _load("plots")
    methods = ["Rarebit", "scANVI", "CellTypist"]
    table = results.benchmark()
    means = table.loc["Mean macro-F1, 10 confirmation sets", methods].astype(float).round(3)
    assert means.tolist() == [0.918, 0.889, 0.842]
    # Appendix Table A1: Rarebit highest in every row but Parse, where scANVI was 0.0033 higher
    assert table.index[table.best != "Rarebit"].tolist() == ["Parse blood cells (Oesinghaus 2025)"]
    parse = table.loc["Parse blood cells (Oesinghaus 2025)"]
    assert parse.best == "scANVI" and round(parse.scANVI - parse.Rarebit, 4) == 0.0033
    wrong = results.wrong_labels()
    assert wrong["hspc_calls"].loc["Rarebit"].tolist() == [326, 324, 328] and wrong["rule_checks"]["within 0.02"].all()
    scarce = results.scarce_labels()
    assert scarce["rule_2a"].passes.all() and len(scarce["rule_2a"]) == 8
    assert int(scarce["rule_2b"].passes.sum()) == 17 and len(scarce["rule_2b"]) == 21
    # 1 label per donor, outside the rule: scANVI ahead on rare-type F1 and recall, Rarebit on macro-F1 over all types
    assert scarce["rare_f1_2b"].loc["1"].idxmax() == "scANVI" and scarce["recall_2b"].loc["1"].idxmax() == "scANVI"
    assert (scarce["macro_f1_2b"].idxmax(axis=1) == "Rarebit").all()
    changes = results.architecture_changes()
    assert not changes.kept.any() and changes["rule gain"].round(3).tolist() == [0.002, 0.007, 0.008, 0.022]
    assert round(results.release().loc["CITE-seq, clean labels", "released as their type"], 3) == 0.880
    for fig in (plots.benchmark(table), plots.wrong_labels(wrong), plots.scarce_labels(scarce),
                plots.architecture_changes(changes)):
        assert fig.axes


def _load(name):
    spec = importlib.util.spec_from_file_location(f"project_{name}", HERE / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def test_report_figures_draw_from_the_tables(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setattr("sys.argv", ["figures.py", "--out", str(tmp_path)])
    figures = _load("figures")
    figures.main()
    for name in ("figure_1_pipeline.png", "figure_2_exp1.png", "figure_3_exp2B.png", "figure_4_exp3.png",
                 "figure_A1_benchmark.png", "figure_A2_exp1B.png", "figure_A3_exp1C.png", "figure_A4_exp2A.png",
                 "figure_A5_exp2B.png"):
        assert (tmp_path / name).stat().st_size > 10_000
    # every plotted value: per method, 3 HSPC counts and 7 macro-F1 values (Figure 2), Appendix Table A1's 11 rows
    # (A1) and 4 label levels in 2 panels (A5); per change of Experiment 3, 3 group gains and the rule gain's mean and
    # range (Figure 4)
    for name, n in (("figure_2_exp1", 30), ("figure_4_exp3", 24), ("figure_A1_benchmark", 33), ("figure_A5_exp2B", 24)):
        assert len(pd.read_csv(tmp_path / f"{name}_values.csv")) == n
    # a table whose method names do not match stops the figure instead of drawing it without that method
    for folder, figure in (("exp2B", figures.figure_3), ("exp2A", figures.figure_A4)):
        scores = pd.read_csv(HERE / "data" / "results" / folder / "scores.csv")
        (tmp_path / "src" / folder).mkdir(parents=True)
        scores.replace({"method": {"Rarebit": "rarebit"}}).to_csv(tmp_path / "src" / folder / "scores.csv", index=False)
        with pytest.raises(ValueError, match="no scores to draw for Rarebit"):
            figure(tmp_path / "src", tmp_path)
    with pytest.raises(KeyError, match="Rarebit"):
        figures.figure_A5(tmp_path / "src", tmp_path)


def test_comparator_runner_loads_without_the_published_tools():
    module = _load("comparators")  # celltypist and scvi-tools are imported only inside the arms
    assert module.ARMS == ["celltypist", "scanvi_panel", "scanvi_hvg2000"]
    assert module.ALIASES == {"scanvi_cvae_genes": "scanvi_panel"}
    with pytest.raises(SystemExit):
        module.main(["--contract", "c.json", "--run", "run", "--out", "out", "--arms", "logistic"])


def test_comparators_fit_both_tools_without_the_folds_excluded_cells(tmp_path, monkeypatch):
    """With --fold-exclusions in the run, CellTypist and scANVI both leave out the fold's excluded cells (the tools are
    replaced by stubs that record the cells they would train on)."""
    import sys
    import types

    pytest.importorskip("anndata")
    module = _load("comparators")

    class Stop(Exception):
        pass

    seen = {}

    def celltypist_train(ref, labels=None, **kw):
        seen["celltypist"] = ref.n_obs
        raise Stop

    def scvi_setup(ref, **kw):
        seen["scanvi"] = ref.n_obs
        raise Stop

    monkeypatch.setitem(sys.modules, "celltypist", types.SimpleNamespace(train=celltypist_train))
    monkeypatch.setitem(sys.modules, "scanpy", types.ModuleType("scanpy"))
    monkeypatch.setitem(sys.modules, "scvi", types.SimpleNamespace(
        settings=types.SimpleNamespace(seed=None),
        model=types.SimpleNamespace(SCVI=types.SimpleNamespace(setup_anndata=scvi_setup))))
    donors = np.repeat([f"d{i}" for i in range(8)], 10)   # 8 donors of 10 cells
    excluded = np.zeros(len(donors), bool)
    excluded[[0, 1, 2, 10, 11]] = True                    # 5 cells of d0 and d1, in both training sets
    data = dict(counts=sparse.csr_matrix(np.random.default_rng(0).poisson(3, (80, 400)).astype(np.float32)),
                genes=np.array([f"g{i}" for i in range(400)]), cells=np.array([f"c{i}" for i in range(80)]),
                donors=donors, y=np.tile([0, 1], 40), fit_eligible=np.ones(80, bool),
                readout_eligible=np.ones(80, bool),
                registry=types.SimpleNamespace(classes=["A", "B"]), fold_exclude={"fold_00": excluded})
    role = dict(outer="fold_00", test=["d7"], temperature=["d6"], threshold=["d5"], final_checkpoint=["d4"],
                development=["d0", "d1", "d2", "d3", "d4"], final_optimize=["d0", "d1", "d2", "d3"])
    (tmp_path / "fold_00").mkdir()
    (tmp_path / "donor_roles.json").write_text(json.dumps({"outer_folds": [role]}))
    (tmp_path / "fold_00" / "simple_baseline_fit.json").write_text(json.dumps({"gene_positions": list(range(300))}))
    monkeypatch.setattr(module, "load_run_data", lambda contract, run: data)
    for arm in ("celltypist", "scanvi_panel"):
        with pytest.raises(Stop):
            module.main(["--contract", "c.json", "--run", str(tmp_path), "--out", str(tmp_path / "out"), "--arms", arm])
    assert seen == {"celltypist": 45, "scanvi": 35}   # 50 development and 40 final_optimize cells, minus the 5


def _g2_script():
    """The experiment script the simulator was copied from, with its file writer replaced by a capture."""
    path = HERE / "src" / "experiments" / "exp1" / "sim_partA.py"
    spec = importlib.util.spec_from_file_location("project_sim_partA", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_simulations_regenerate_the_scored_sets():
    """src/simulations.py regenerates the benchmark's simulated sets: G2 gives the cells, counts and labels of the
    experiment script it was copied from (at the benchmark's 600 cells per subject), and both simulators give the
    cells, subjects, rare types and wrong-label shares that sets.csv measured on the scored data."""
    simulations = _load("simulations")
    script, made = _g2_script(), {}
    script.CELLS_PER_DONOR = 600
    script.simulate(lambda output, name, x, genes, obs, *a, **k: made.update(x=x, obs=obs), None, 21, "nb", 0.2)
    g2 = simulations.g2(21, noise=0.2)
    assert (g2.counts != sparse.csr_matrix(made["x"])).nnz == 0 and (g2.cells.index == made["obs"].index).all()
    assert (g2.cells.true_label.to_numpy() == made["obs"].reference_label.to_numpy()).all()
    assert (g2.cells.training_label.to_numpy() == made["obs"].observed_label.to_numpy()).all()
    sets = pd.read_csv(HERE / "data" / "results" / "benchmark" / "sets.csv").set_index("set")
    for sim in (g2, simulations.scv4(5501, "overlap_noise")):
        s, cells = sets.loc[sim.name], sim.cells
        share = cells.true_label.value_counts(normalize=True)
        assert (len(cells), cells.subject.nunique(), int((share < 0.03).sum())) == (s.cells, s.subjects, s.rare_types)
        assert round((cells.training_label != cells.true_label).mean(), 4) == s.wrong_label_share


def test_simulation_titration_keeps_the_planned_labels():
    """2A's levels: each training subject keeps exactly 75, 30, 15, 8 or 3 labels of Common_A; only those labels
    change; a set's first subject alone is the same as in the full set."""
    simulations = _load("simulations")
    two = simulations.g2(41, cells_per_subject=3000, subjects=2)
    one = simulations.g2(41, cells_per_subject=3000, subjects=1)
    assert (one.counts != two.counts[:3000]).nnz == 0 and one.cells.equals(two.cells.iloc[:3000])
    for keep in simulations.LEVELS.values():
        labels = simulations.titrate(two, keep)
        changed = labels != two.cells.training_label.to_numpy()
        assert set(two.cells.training_label[changed]) == {"Common_A"} and set(labels[changed]) == {simulations.EXCLUDED}
        assert pd.Series(labels == "Common_A").groupby(two.cells.subject.to_numpy()).sum().tolist() == [keep, keep]
        assert (simulations.titrate(one, keep) == labels[:3000]).all()


@pytest.mark.slow
def test_simulations_regenerate_experiment_2A_and_every_confirmation_set():
    """Experiment 2A's two sets hold the Common_A cells its scorer counted (exp2A/scores.csv), and every confirmation
    simulation has the cells, rare types and wrong-label share of sets.csv, and the cells, true types and subjects of
    the stored per-cell calls (simulation_calls.csv.gz)."""
    simulations, calls = _load("simulations"), _load("results").simulation_calls()
    scores = pd.read_csv(HERE / "data" / "results" / "exp2A" / "scores.csv")
    for seed in (41, 42):
        sim = simulations.g2(seed, cells_per_subject=3000)
        counted = scores[scores.setting.str.contains(f"_s{seed}_c3000__") & (scores.type == "Common_A")].n_true
        assert int((sim.cells.true_label == "Common_A").sum()) == counted.unique().item()
    sets = pd.read_csv(HERE / "data" / "results" / "benchmark" / "sets.csv").set_index("set")
    for name, s in sets[sets.role.eq("confirmation") & sets.source.eq("simulation, this work")].iterrows():
        if name.startswith("g2_"):
            generator, noise, seed = name.split("_")[1], int(name.split("_")[2][5:]) / 100, int(s.seed)
            sim = simulations.g2(seed, generator, noise)
        else:
            sim = simulations.scv4(int(s.seed), name[len("sim_"):-len(f"_{int(s.seed)}")])
        share = sim.cells.true_label.value_counts(normalize=True)
        assert sim.name == name and len(sim.cells) == s.cells and int((share < 0.03).sum()) == s.rare_types
        assert round((sim.cells.training_label != sim.cells.true_label).mean(), 4) == s.wrong_label_share
        stored = calls[calls.set == name]
        regenerated = sim.cells.loc[stored.cell]
        assert len(stored) == len(sim.cells)
        assert (regenerated.true_label.to_numpy() == stored.true_label.to_numpy()).all()
        assert (regenerated.subject.to_numpy() == stored.subject.to_numpy()).all()


def test_simulation_calls_give_the_stored_scores():
    """The stored per-cell calls of the 8 simulated confirmation sets give the benchmark table's scores: macro-F1,
    rare-type F1, accuracy and macro-F1 averaged over subjects, as the scorer computed and rounded them."""
    from sklearn.metrics import f1_score

    results = _load("results")
    check = results.simulation_calls_scores()["check"]
    assert len(check) == 24 and check.equal.all()
    calls, stored = results.simulation_calls(), results.benchmark_scores().set_index(["dataset", "method"])
    assert len(calls) == 8 * 7200 and not calls.duplicated(["set", "cell"]).any()
    for (name, method), s in check.iterrows():
        g, column = calls[calls.set == name], results.CALLS[method]
        accuracy = (g.true_label == g[column]).mean()
        per_subject = np.mean([f1_score(d.true_label, d[column], labels=sorted(set(d.true_label)), average="macro")
                               for _, d in g.groupby("subject")])
        expected = stored.loc[(name, method), ["accuracy", "donor_macro_f1"]].tolist()
        assert pd.Series([accuracy, per_subject]).round(4).tolist() == expected
