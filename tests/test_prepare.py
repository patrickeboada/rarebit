"""rarebit prepare and the loaded dataset: options, input checks, and names that look like numbers or missing values."""

import json
import pickle
import shutil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rarebit.errors import InputError, MissingInputError
from rarebit.prepare import EXCLUDED, hide_labels, prepare_dataset, read_mapping
from rarebit.stacked_cvae.datasets import DATASET_KEYS, Dataset, load_benchmark

from conftest import TRAIN_ARGS


# The dataset contract and loader, a moved dataset folder, changed counts, normalized values, the eight-donor minimum,
# small classes, subsets and renamed labels, marker programs and the gene regex.


def test_contract_and_loader(toy_adata, toy_contract):
    contract = json.loads(toy_contract.read_text())
    assert contract["classes"] == ["TypeA", "TypeB", "TypeC", "TypeD"]
    assert contract["counts_path"] == "counts.h5ad"  # relative: the folder can move
    assert contract["n_units"] == 8
    data = load_benchmark(toy_contract)
    unlabeled = toy_adata.obs["cell_type"].isna().to_numpy()
    assert unlabeled.any()
    # unlabeled cells are kept (and predicted) but never fitted
    assert (data["truth"][unlabeled] == EXCLUDED).all()
    assert not data["fit_eligible"][unlabeled].any() and data["fit_eligible"][~unlabeled].all()
    np.testing.assert_array_equal(data["counts"].toarray(), toy_adata.X)
    assert set(data["marker_programs"]) == set(toy_adata.uns["toy_markers"])


def test_dataset_folder_can_move(toy_contract, tmp_path):
    moved = tmp_path / "moved"
    shutil.copytree(toy_contract.parent, moved)
    assert len(load_benchmark(moved / "dataset_contract.json")["cells"]) > 0


def test_changed_counts_are_refused(toy_contract, tmp_path):
    moved = tmp_path / "moved"
    shutil.copytree(toy_contract.parent, moved)
    with open(moved / "counts.h5ad", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="checksum"):
        load_benchmark(moved / "dataset_contract.json")


def test_rejects_normalized_values(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.X = np.log1p(a.X.astype(float))
    with pytest.raises(ValueError, match="raw integer counts"):
        prepare_dataset(a, tmp_path / "x", label_key="cell_type", donor_key="donor")


def test_needs_eight_donors(toy_adata, tmp_path):
    a = toy_adata[toy_adata.obs["donor"].isin([f"donor_0{i}" for i in range(1, 8)])].copy()
    with pytest.raises(ValueError, match="at least 8"):
        prepare_dataset(a, tmp_path / "x", label_key="cell_type", donor_key="donor")


def test_small_classes_subset_and_rename(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.obs["cell_type"] = a.obs["cell_type"].astype(object)
    a.obs.loc[a.obs_names[:5], "cell_type"] = "Rare"
    a.obs["keep"] = np.where(a.obs["cell_type"] == "TypeD", "no", "yes")
    path = prepare_dataset(a, tmp_path / "x", label_key="cell_type", donor_key="donor", min_cells_per_class=20,
                           subset_key="keep", subset_values=["yes"], rename_labels={"TypeA": "Alpha"},
                           drop_genes_regex=r"^Gene000")
    c = json.loads(path.read_text())
    assert c["classes"] == ["Alpha", "TypeB", "TypeC"]  # Rare (5 cells) is excluded, TypeD subset away
    assert c["classes_below_min_cells"] == ["Rare"]
    assert c["n_genes"] == 140
    data = load_benchmark(path)
    assert (data["truth"][:5] == EXCLUDED).all()


def test_missing_donor_condition_or_weight_is_refused(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.obs["donor"] = a.obs["donor"].astype(object)
    a.obs.loc[a.obs_names[:3], "donor"] = np.nan  # would otherwise become a donor named "nan"
    with pytest.raises(ValueError, match=r"3 cells have no value in obs\['donor'\]"):
        prepare_dataset(a, tmp_path / "x", label_key="cell_type", donor_key="donor")
    b = toy_adata.copy()
    b.obs["batch"] = np.where(np.arange(b.n_obs) < 2, None, "b1")
    with pytest.raises(ValueError, match=r"2 cells have no value in obs\['batch'\]"):
        prepare_dataset(b, tmp_path / "y", label_key="cell_type", donor_key="donor", condition_key="batch")
    b.obs["w"] = 1.0
    b.obs.loc[b.obs_names[0], "w"] = np.nan
    with pytest.raises(ValueError, match="finite and non-negative"):
        prepare_dataset(b, tmp_path / "z", label_key="cell_type", donor_key="donor", sampling_weight_key="w")


def test_warns_when_no_marker_program_is_named_after_a_class(toy_adata, tmp_path):
    markers = {f"{c}_markers": g for c, g in toy_adata.uns["toy_markers"].items()}
    with pytest.warns(UserWarning, match="No marker program is named after a class"):
        prepare_dataset(toy_adata, tmp_path / "x", label_key="cell_type", donor_key="donor",
                        parent_by_class=toy_adata.uns["toy_parents"], marker_programs=markers)


def test_gene_regex_matches_anywhere_and_reserved_columns_are_refused(toy_adata, tmp_path):
    path = prepare_dataset(toy_adata, tmp_path / "x", label_key="cell_type", donor_key="donor",
                           drop_genes_regex=r"9$")  # genes ending in 9: 15 of 150
    assert json.loads(path.read_text())["n_genes"] == 135
    with pytest.raises(ValueError, match="columns that prepare writes itself"):
        prepare_dataset(toy_adata, tmp_path / "y", label_key="cell_type", donor_key="donor", keep_obs=["donor_id"])


# rarebit prepare from Python: list options, missing labels, unmatched keys, obs keys, layers and hide_labels.


KEYS = dict(label_key="cell_type", donor_key="donor")


def test_list_options_take_one_string(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.obs["keep"] = "yes"
    path = prepare_dataset(a, tmp_path / "x", exclude_labels="TypeD", subset_key="keep", subset_values="yes",
                           keep_obs="keep", **KEYS)
    assert json.loads(path.read_text())["classes"] == ["TypeA", "TypeB", "TypeC"]  # TypeD, not its letters
    assert (ad.read_h5ad(path.parent / "counts.h5ad").obs["keep"] == "yes").all()


def test_empty_and_blank_labels_are_missing(toy_adata, tmp_path):
    a = toy_adata.copy()
    labels = a.obs["cell_type"].astype(object)
    blank = labels.isna().to_numpy(copy=True)
    labels[blank] = ""  # unannotated cells as an empty string, as after fillna("") or some exports
    typed = (labels == "TypeA").to_numpy()
    blank[typed.nonzero()[0][:10]] = True
    labels[blank & typed] = "  "
    a.obs["cell_type"] = labels
    path = prepare_dataset(a, tmp_path / "x", min_cells_per_class=5, **KEYS)
    contract = json.loads(path.read_text())
    assert contract["classes"] == ["TypeA", "TypeB", "TypeC", "TypeD"] and contract["classes_below_min_cells"] == []
    data = load_benchmark(path)
    assert (data["truth"][blank] == EXCLUDED).all() and not data["fit_eligible"][blank].any()


def test_warns_when_an_exclude_or_rename_key_matches_no_label(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.obs["cell_type"] = a.obs["cell_type"].map({"TypeA": 0, "TypeB": 1, "TypeC": 2, "TypeD": 3}).astype(float)
    with pytest.warns(UserWarning, match=r"rename_labels keys \['0'\] match no label.*'0\.0', '1\.0'"):
        prepare_dataset(a, tmp_path / "x", rename_labels={"0": "zero"}, **KEYS)
    with pytest.warns(UserWarning, match=r"exclude_labels \['Doublet'\] match no label"):
        prepare_dataset(toy_adata, tmp_path / "y", exclude_labels=["Doublet", "TypeD"], **KEYS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepare_dataset(toy_adata, tmp_path / "z", rename_labels={"TypeA": "Alpha"}, exclude_labels=["TypeD"], **KEYS)
    assert not [w for w in caught if "match no label" in str(w.message)]


def test_missing_obs_keys_and_layers_are_named(toy_adata, tmp_path):
    columns = r"obs columns: \['cell_type', 'donor'\]"
    for options, message in [(dict(label_key="celltype"), "label_key 'celltype' is not an obs column; " + columns),
                             (dict(donor_key="patient"), "donor_key 'patient' is not an obs column"),
                             (dict(condition_key="stim"), "condition_key 'stim' is not an obs column"),
                             (dict(sampling_weight_key="w"), "sampling_weight_key 'w' is not an obs column"),
                             (dict(subset_key="compartment", subset_values=["immune"]), "subset_key 'compartment'"),
                             (dict(keep_obs=["batch"]), "keep_obs 'batch' is not an obs column"),
                             (dict(layer="counts"), r"layer 'counts' is not in the AnnData; its layers: \[\]")]:
        with pytest.raises(InputError, match=message):
            prepare_dataset(toy_adata, tmp_path / "x", **dict(KEYS, **options))
    assert not (tmp_path / "x").exists()


def test_subset_values_need_a_subset_key(toy_adata, tmp_path):
    with pytest.raises(InputError, match="subset_values needs subset_key"):
        prepare_dataset(toy_adata, tmp_path / "x", subset_values=["yes"], **KEYS)
    assert not (tmp_path / "x").exists()


def test_large_fractional_values_are_not_counts(toy_adata, tmp_path):
    from scipy import sparse

    from rarebit.bundle import check_counts

    with pytest.raises(InputError):
        check_counts(sparse.csr_matrix(np.array([[100000.6, 2.0]])))
    a = toy_adata.copy()
    x = np.asarray(a.X.toarray() if sparse.issparse(a.X) else a.X, dtype=float)
    x[0, 0] = 100000.6
    a.X = x
    with pytest.raises(InputError, match="raw integer counts"):
        prepare_dataset(a, tmp_path / "x", **KEYS)


def test_layer_and_use_raw_are_exclusive(toy_adata, tmp_path):
    a = toy_adata.copy()
    a.layers["counts"] = a.X.copy()
    a.raw = a.copy()
    with pytest.raises(InputError, match="Give layer or use_raw, not both"):
        prepare_dataset(a, tmp_path / "x", layer="counts", use_raw=True, **KEYS)  # use_raw used to win silently


def test_hide_labels_refuses_a_dataset_with_hidden_labels(toy_contract, tmp_path):
    half = hide_labels(toy_contract, tmp_path / "half", 0.5, seed=0)
    with pytest.raises(InputError, match="already has hidden labels; hide labels from the original dataset"):
        hide_labels(half, tmp_path / "quarter", 0.5, seed=0)
    # without the variant record, obs.anchor still shows the hidden labels
    shutil.copytree(half.parent, tmp_path / "bare")
    contract = json.loads(half.read_text())
    del contract["variant"]
    (tmp_path / "bare" / "dataset_contract.json").write_text(json.dumps(contract))
    with pytest.raises(InputError, match="already has hidden labels"):
        hide_labels(tmp_path / "bare" / "dataset_contract.json", tmp_path / "quarter", 0.5, seed=0)
    assert not (tmp_path / "quarter").exists()


def test_hide_labels_refuses_a_variant_that_hid_no_label(toy_contract, tmp_path):
    """Every donor x class group of the toy data keeps all its cells at 0.99 (round(0.99 n) = n), so obs.anchor
    is all True and only the contract's variant record shows that labels were hidden before."""
    every = hide_labels(toy_contract, tmp_path / "every", 0.99, seed=0)
    assert json.loads(every.read_text())["variant"]["unlabeled_cells"] == 0
    with pytest.raises(InputError, match="already has hidden labels; hide labels from the original dataset"):
        hide_labels(every, tmp_path / "again", 0.5, seed=0)
    assert not (tmp_path / "again").exists()


def test_read_mapping_problems(tmp_path):
    with pytest.raises(MissingInputError, match="no such file"):
        read_mapping(tmp_path / "parents.json")
    (tmp_path / "list.json").write_text('["TypeA"]')
    with pytest.raises(InputError, match="expected a JSON object"):
        read_mapping(tmp_path / "list.json")
    (tmp_path / "broken.json").write_text('{"TypeA": ')
    with pytest.raises(InputError, match="not valid JSON"):
        read_mapping(tmp_path / "broken.json")
    assert read_mapping(None) is None


# The loaded dataset: a dict with a fixed set of documented keys, also readable as attributes.


def test_loaded_dataset_is_a_dict_with_known_keys(toy_contract):
    data = load_benchmark(toy_contract)
    assert isinstance(data, dict) and set(data) <= DATASET_KEYS
    assert data.y is data["y"] and len(data.cells) == data.counts.shape[0]
    data.noise_calibration = True
    assert data["noise_calibration"] is True
    with pytest.raises(KeyError, match="noise_calbration"):
        data["noise_calbration"] = True  # a misspelled option is an error, not ignored
    with pytest.raises(KeyError):
        data.update(fold_exclusion={})
    with pytest.raises(AttributeError):
        data.semi_supervised  # an option no command has set
    assert "semi_supervised" not in data and data.get("fold_exclude", {}) == {}
    copy = {**data, "fit_eligible": ~data.fit_eligible}  # copies are plain dicts, as before
    assert type(copy) is dict and copy["y"] is data.y
    again = pickle.loads(pickle.dumps(data))
    assert type(again) is Dataset and np.array_equal(again.y, data.y) and again.noise_calibration


# Cell names that look like numbers ("0", "0001", AnnData's default obs names) or like a missing value ("NA") stay
# names.


@pytest.fixture(scope="module")
def numbered(toy_adata, tmp_path_factory):
    """The toy data with cell names "0000", "0001", ... and a one-fold run on it."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    root = tmp_path_factory.mktemp("numbered_cells")
    a = toy_adata.copy()
    a.obs_names = [f"{i:04d}" for i in range(a.n_obs)]
    contract = prepare_dataset(a, root / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    run = root / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run)] + TRAIN_ARGS)
    return contract, run


def _clean_calls(path):
    pred = pd.read_csv(path, dtype={"cell_barcode": str}, keep_default_na=False)
    return pred[(pred.method == "global_former_raw") & (pred.scenario == "clean")].cell_barcode


def test_vote_reads_numbered_cell_names(numbered):
    from rarebit.neighbors import vote_run

    _, run = numbered
    cells = _clean_calls(run / "fold_00" / "predictions.csv.gz").to_numpy()
    assert cells[0].startswith("0")
    # the run's pooled table keeps the names as written ("0240", not 240)
    assert sorted(_clean_calls(run / "predictions.csv.gz")) == sorted(cells)
    res = vote_run(run, np.random.default_rng(0).normal(size=(len(cells), 5)), cells)
    assert list(res.index) == list(cells) and res.label.notna().all()


def test_suspects_read_numbered_cell_names(numbered, tmp_path):
    from rarebit.noise import suspect_report
    from rarebit.stacked_cvae.datasets import load_benchmark

    contract, _ = numbered
    data = load_benchmark(contract)
    classes = list(data["registry"].classes)
    p = np.full((len(data["cells"]), len(classes)), 0.1 / (len(classes) - 1))
    p[np.arange(len(p)), data["y"]] = 0.9
    table = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    table.insert(0, "cell_barcode", data["cells"])
    table.to_csv(tmp_path / "held_out.csv", index=False)
    report, summary = suspect_report(contract, tmp_path / "held_out.csv")
    assert sorted(report.cell_barcode) == sorted(data["cells"][data["fit_eligible"]])
    assert summary["flagged"] == 0


def test_library_keeps_numbered_cell_names(numbered, tmp_path):
    from rarebit.library import select_library

    contract, run = numbered
    select_library(contract, {"a": run}, tmp_path / "lib", families=["former", "raw"])
    names = set(_clean_calls(run / "fold_00" / "predictions.csv.gz"))
    for path in ("combined/fold_00/predictions.csv.gz", "combined/predictions.csv.gz"):
        combined = pd.read_csv(tmp_path / "lib" / path, dtype={"cell_barcode": str})
        assert set(combined.cell_barcode) == names


def test_release_reads_a_cell_named_na(toy_adata, tmp_path):
    """A cell named "NA" (a word pandas reads as missing) stays a name in the probability tables of rarebit release."""
    from rarebit.prepare import prepare_dataset
    from rarebit.release import _load, table_to_rows

    a = toy_adata.copy()
    a.obs_names = ["NA"] + list(a.obs_names[1:])
    contract = prepare_dataset(a, tmp_path / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=a.uns["toy_parents"], marker_programs=a.uns["toy_markers"])
    data = _load(contract)
    classes = list(data["registry"].classes)
    assert data["cells"][0] == "NA"
    p = np.random.default_rng(0).dirichlet(np.ones(len(classes)), size=len(data["cells"]))
    table = pd.DataFrame(p, columns=classes)
    table.insert(0, "cell_barcode", data["cells"])
    table.to_csv(tmp_path / "final.csv.gz", index=False)
    got = table_to_rows(tmp_path / "final.csv.gz", data, classes, np.arange(len(p)), what="final")
    np.testing.assert_allclose(got, p, rtol=1e-12)


# Class, donor and cell names that read as missing values or numbers ("NA", "None", "null", "01") stay names when
# prediction and novelty tables are read back: summaries, the library's tables and its novelty columns keep them.


def test_summarize_keeps_class_and_donor_names(tmp_path):
    from rarebit.stacked_cvae.evaluation import prediction_tables, summarize

    classes, frames = ["NA", "None", "TypeC"], []
    for donor in ("01", "NA", "null", "d4"):
        truth = np.repeat(classes, 20)
        pred = truth.copy()
        pred[::10] = "TypeC"
        f = pd.DataFrame(dict(cell_barcode=[f"{donor}_{i}" for i in range(len(truth))], donor_id=donor,
                              condition="all", reference_label=truth, method="m", scenario="clean", prediction=pred,
                              core=True, strict_core=True, screen_set=pred, screen_size=1, latent_flag=False,
                              residual_flag=False, marker_flag=False, review=False, review_without_marker=False,
                              parent_correct=True, sampling_weight=1.0, resolution="broad_identity",
                              released_label=pred, parent_candidate="Group1"))
        for c in classes:
            f["p_" + c] = np.where(pred == c, 0.9, 0.05)
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)
    (tmp_path / "fold_00").mkdir()
    frame.to_csv(tmp_path / "fold_00" / "predictions.csv.gz", index=False)
    summarize(tmp_path, classes)
    groups, donors = prediction_tables(frame, classes)  # the same frame, never written
    text = dict(keep_default_na=False, dtype={"donor_id": str, "class_name": str})
    written = pd.read_csv(tmp_path / "class_donor_metrics.csv", **text)
    assert list(zip(written.donor_id, written.class_name, written.n_truth)) == list(
        zip(groups.donor_id, groups.class_name, groups.n_truth))
    assert sorted(set(written.donor_id)) == ["01", "NA", "d4", "null"] and (written.n_truth == 20).all()
    assert list(pd.read_csv(tmp_path / "donor_metrics.csv", **text).donor_id) == list(donors.donor_id)
    comparison = pd.read_csv(tmp_path / "method_comparison.csv")
    assert comparison.macro_f1[0] == pytest.approx(donors.macro_f1.mean())


@pytest.fixture(scope="module")
def na_names(toy_adata, tmp_path_factory):
    """The toy data with TypeA named "NA", donors named "01" to "08" and a cell named "NA" among the first fold's
    test cells, and a one-fold run on it; returns the contract, the run and the first fold's test donors."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset
    from rarebit.stacked_cvae.splits import grouped_roles

    root = tmp_path_factory.mktemp("na_names")
    a = toy_adata.copy()
    a.obs["donor"] = a.obs["donor"].astype(str).str.replace("donor_", "", regex=False)
    # categorical once another test has written the toy data; object keeps its unlabeled cells missing (not "nan")
    a.obs["cell_type"] = a.obs["cell_type"].astype(object)
    a.obs.loc[a.obs["cell_type"].eq("TypeA").to_numpy(), "cell_type"] = "NA"
    test = grouped_roles(a.obs["donor"])["outer_folds"][0]["test"]
    names = list(a.obs_names)
    names[np.flatnonzero(a.obs["donor"].isin(test).to_numpy())[0]] = "NA"
    a.obs_names = names

    def renamed(mapping):
        return {("NA" if k == "TypeA" else k): v for k, v in mapping.items()}

    contract = prepare_dataset(a, root / "data", label_key="cell_type", donor_key="donor",
                               parent_by_class=renamed(a.uns["toy_parents"]),
                               marker_programs=renamed(a.uns["toy_markers"]))
    run = root / "run"
    harness.main(["--dataset-contract", str(contract), "--output-dir", str(run)] + TRAIN_ARGS)
    return contract, run, test


def test_the_run_and_the_library_keep_names_that_read_as_missing(na_names, tmp_path):
    from rarebit.library import select_library

    contract, run, test = na_names
    text = dict(keep_default_na=False, dtype=str)
    groups = pd.read_csv(run / "class_donor_metrics.csv", **text)  # the run's summary
    na = groups[groups.class_name == "NA"]
    assert len(na) and (na.n_truth.astype(int) > 0).all() and set(groups.donor_id) == set(test)
    lib = select_library(contract, {"a": run}, tmp_path / "lib", families=["former", "raw"])
    own = pd.read_csv(tmp_path / "lib" / "combined" / "fold_00" / "predictions.csv.gz", **text)
    own = own[own.method == "global_former_raw"]  # the run's rows, read back and written again by the library
    assert "NA" in set(own.reference_label) and "NA" in set(own.prediction) and set(own.donor_id) == set(test)
    assert "NA" in pd.read_csv(tmp_path / "lib" / "per_class_f1.csv", index_col=0, **text).index
    pooled = pd.read_csv(tmp_path / "lib" / "pooled_metrics.csv").set_index("method")
    assert pooled.cells["rarebit_library_ensemble"] == pooled.cells["global_former_raw"] == len(lib) - (
        lib.reference_label == "Unassigned (excluded)").sum()
    # the novelty columns copied from the run's novelty.csv.gz, where the cell named "NA" is a name
    cell = lib.set_index("cell_barcode").loc["NA"]
    assert np.isfinite(cell.novelty_score) and np.isfinite(cell.novelty_within_type)
