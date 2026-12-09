"""Library selection, calibration, thresholds and the release step, also for other classifiers; noise-aware
calibration and the neighbor vote."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import t as student_t

from rarebit.errors import InputError, MismatchError, MissingInputError
from rarebit.library import greedy
from rarebit.neighbors import vote
from rarebit.noise import corrected_core_fit
from rarebit.stacked_cvae.calibration import RELEASE_OPTIONS, SUPPORT_BLOCKS, fit_calibration, pooled_core_fit
from rarebit.temperature import normalize_probabilities
from rarebit.thresholds import SCHEMA, empirical_core_fit

from conftest import TRAIN_ARGS, logged


# Where the library reads its members: --members folders, seed folders, --former-runs and partly trained members;
# export copies the same seeds and needs their weights.


def _quiet(*a, **k):
    pass


@pytest.fixture(scope="module")
def member_run(smoke_runs, toy_contract, tmp_path_factory):
    """A copy of smoke run a with the four MLP families (seed 1) trained into it, as rarebit run does."""
    from rarebit.mlp_members import MLP_FAMILIES, train_members

    run = tmp_path_factory.mktemp("library_members") / "run"
    shutil.copytree(smoke_runs["a"], run)
    train_members(toy_contract, run, None, families=MLP_FAMILIES, device="cpu", seeds=(1,), log=_quiet)
    return run


@pytest.fixture(scope="module")
def overlay(member_run, toy_contract):
    """A rarebit members folder for the run holding e7 with another seed (2), so its predictions differ."""
    from rarebit.mlp_members import train_members

    out = member_run.parent / "overlay"
    train_members(toy_contract, member_run, out, families=["e7"], device="cpu", seeds=(2,), log=_quiet)
    return out


def _role(run):
    return json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]


def test_members_folder_is_read_even_when_the_run_holds_the_family(toy_contract, member_run, overlay, tmp_path):
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library

    plain = select_library(toy_contract, {"a": member_run}, tmp_path / "plain", families=["e7"])
    with logged() as lines:
        lib = select_library(toy_contract, {"a": member_run}, tmp_path / "lib", families=["e7", "e8gate"],
                             members={"a": overlay})
    assert [line for line in lines if line.startswith("a:e7: reading") and "the run's own e7 members" in line]
    settings = json.loads((tmp_path / "lib" / "library_settings.json").read_text())
    assert settings["member_folders"] == {"a:e7": str(overlay.resolve()), "a:e8gate": str(member_run.resolve())}
    # e7 is the members folder's: the same library as from a run whose own e7 is the folder's
    swapped = tmp_path / "swapped"
    shutil.copytree(member_run, swapped)
    shutil.rmtree(swapped / "fold_00" / "e7")
    shutil.copytree(overlay / "fold_00" / "e7", swapped / "fold_00" / "e7")
    want = select_library(toy_contract, {"a": swapped}, tmp_path / "want", families=["e7", "e8gate"])
    pcols = [c for c in lib.columns if c.startswith("p_")]
    np.testing.assert_array_equal(lib[pcols].to_numpy(), want[pcols].to_numpy())
    only = select_library(toy_contract, {"a": member_run}, tmp_path / "only", families=["e7"], members={"a": overlay})
    assert not np.array_equal(only[pcols].to_numpy(), plain[pcols].to_numpy())
    # export reads the folders the library read
    for name in ("lib", "only"):
        report = export_bundle(toy_contract, {"a": member_run}, tmp_path / name, tmp_path / f"model_{name}",
                               members={"a": overlay}, log=_quiet)
        assert report["exported"] == ["fold_00"] and not report["refused"]
    members = {m["key"]: m for m in Bundle(tmp_path / "model_only").fold("fold_00")["members"]}
    assert members["a:e7"]["seeds"] == ["seed_2"]
    copied = tmp_path / "model_only" / "fold_00" / "members" / "a" / "e7" / "seed_2" / "weights.json"
    assert copied.read_bytes() == (overlay / "fold_00" / "e7" / "seed_2" / "final" / "weights.json").read_bytes()


def test_stale_seed_folders_are_not_averaged_in(toy_contract, member_run, tmp_path):
    from rarebit.bundle import Bundle, export_bundle
    from rarebit.library import select_library
    from rarebit.provenance import sha256

    run = tmp_path / "run"
    shutil.copytree(member_run, run)
    before = select_library(toy_contract, {"a": run}, tmp_path / "before", families=["e7"])
    # a seed folder left by an earlier training: not in the fit records, other predictions (and its own weights)
    family = run / "fold_00" / "e7"
    shutil.copytree(family / "seed_1", family / "seed_9")
    for path in (family / "seed_9").rglob("predictions.npz"):
        z = dict(np.load(path))
        z["probability"] = np.roll(z["probability"], 1, axis=1)
        np.savez_compressed(path, **z)
    meta = family / "seed_9" / "final" / "weights.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()),
                                    predictions_sha256=sha256(meta.parent / "predictions.npz"))))
    after = select_library(toy_contract, {"a": run}, tmp_path / "after", families=["e7"])
    pd.testing.assert_frame_equal(after, before, check_exact=True)

    from rarebit.library import member_final, member_oof, member_seeds

    role = _role(run)
    assert member_seeds(run, role, "e7") == [family / "seed_1"]
    # export copies the seeds the library averaged, and only those
    report = export_bundle(toy_contract, {"a": run}, tmp_path / "after", tmp_path / "model", log=_quiet)
    assert report["exported"] == ["fold_00"] and not report["refused"]
    members = {m["key"]: m for m in Bundle(tmp_path / "model").fold("fold_00")["members"]}
    assert members["a:e7"]["seeds"] == [sd.name for sd in member_seeds(run, role, "e7")]
    assert sorted(p.name for p in (tmp_path / "model" / "fold_00" / "members" / "a" / "e7").iterdir()) == ["seed_1"]
    # rarebit train's families keep using every seed folder (their layout has no per-family seed record)
    raw = run / "fold_00" / "raw"
    seed = next(raw.glob("seed_*"))
    shutil.copytree(seed, raw / "seed_9")
    assert member_seeds(run, role, "raw") == sorted([seed, raw / "seed_9"])
    # fit records that list different seeds, or a listed seed without its folder, are refused
    record = family / "complete" / "inner_1.json"
    rec = json.loads(record.read_text())
    record.write_text(json.dumps(dict(rec, seeds=[1, 9])))
    with pytest.raises(MismatchError, match="different seeds"):
        member_oof(run, role, "e7", 640)
    record.write_text(json.dumps(rec))
    shutil.rmtree(family / "seed_1")
    with pytest.raises(MismatchError, match=r"\['seed_1'\] are listed in the fit records but missing"):
        member_final(run, role, "e7", 640)


def test_export_needs_the_weights_of_every_selected_seed(toy_contract, member_run, tmp_path):
    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    run = tmp_path / "run"
    shutil.copytree(member_run, run)
    for name in ("weights.pt", "weights.json"):  # as rarebit members --weights none leaves the final fit
        (run / "fold_00" / "e7" / "seed_1" / "final" / name).unlink()
    select_library(toy_contract, {"a": run}, tmp_path / "lib", families=["e7"])
    with pytest.raises(MissingInputError, match=r"\['a:e7 fold_00 seed_1'\]; add them with rarebit members "
                                                "--recover-weights"):
        export_bundle(toy_contract, {"a": run}, tmp_path / "lib", tmp_path / "model", log=_quiet)
    assert not (tmp_path / "model").exists()


def test_former_runs_must_name_runs(toy_contract, smoke_runs, tmp_path):
    from rarebit.library import clean_folds, select_library

    with pytest.raises(InputError, match=r"\['A'\] match no run"):
        select_library(toy_contract, smoke_runs, tmp_path / "lib", former_runs=["A"])
    assert not (tmp_path / "lib").exists()
    with pytest.raises(InputError, match=r"\['A'\] match no run"):
        clean_folds(toy_contract, smoke_runs, former_runs=["a", "A"])
    # an empty list is a choice: no former member at all
    select_library(toy_contract, smoke_runs, tmp_path / "none", former_runs=[], families=["former", "raw"])
    settings = json.loads((tmp_path / "none" / "library_settings.json").read_text())
    assert sorted(settings["member_folders"]) == ["a:raw", "b:raw"]


def test_partly_trained_members_are_not_pooled(toy_contract, member_run, tmp_path):
    from rarebit.library import DEFAULT_POOL, FAMILIES, select_library

    select_library(toy_contract, {"a": member_run}, tmp_path / "whole")
    assert json.loads((tmp_path / "whole" / "library_pool.json").read_text())["families"] == list(DEFAULT_POOL)
    # rarebit members stopped before e8gate's final fit finished
    run = tmp_path / "run"
    shutil.copytree(member_run, run)
    (run / "fold_00" / "mlp_members_complete.json").unlink()
    (run / "fold_00" / "e8gate" / "complete" / "final.json").unlink()
    shutil.rmtree(run / "fold_00" / "e8gate" / "seed_1" / "final")
    with logged() as lines:
        lib = select_library(toy_contract, {"a": run}, tmp_path / "auto")
    assert json.loads((tmp_path / "auto" / "library_pool.json").read_text())["families"] == list(FAMILIES)
    assert [line for line in lines if "a:e8gate is not complete for fold_00" in line] and len(lib) > 0
    with pytest.raises(MissingInputError, match=r"a:e8gate fold_00: .*\['final'\] not finished"):
        select_library(toy_contract, {"a": run}, tmp_path / "given", families=["former", "e8gate"])
    assert not (tmp_path / "given").exists()


# Greedy library selection, the neighbor vote, and vote and suspects run from another folder.


def test_greedy_prefers_the_better_member():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 40)
    d = np.tile(np.repeat(["d1", "d2"], 20), 3)
    good = np.full((len(y), 3), 0.1)
    good[np.arange(len(y)), y] = 0.8
    noise = rng.dirichlet(np.ones(3), len(y))
    picks = greedy({"good": good, "noise": noise}, y, d, max_steps=20)
    assert picks == {"good": 1}


def test_greedy_blends_complementary_members():
    y = np.repeat([0, 1], 50)
    d = np.tile(["d1", "d2"], 50)
    a = np.where(y[:, None] == 0, [0.95, 0.05], [0.6, 0.4])  # sure on class 0, wrong on class 1
    b = np.where(y[:, None] == 1, [0.05, 0.95], [0.4, 0.6])  # the mirror image
    picks = greedy({"a": a, "b": b}, y, d)
    assert set(picks) == {"a", "b"}


def test_vote_fills_withheld_calls_under_the_parent():
    # cells 0-2 released; cell 3 withheld with neighbors 0, 1, 2
    W = sparse.csr_matrix(np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], float))
    released = np.array([True, True, True, False])
    call = np.array(["T", "T", "B", "NK"], dtype=object)
    parent = {"T": "Lymphoid", "B": "Lymphoid", "NK": "Lymphoid", "Mac": "Myeloid"}
    final, source = vote(W, released, call, np.array(["", "", "", "Lymphoid"], dtype=object), parent)
    assert list(final) == ["T", "T", "B", "T"]
    assert list(source) == ["released", "released", "released", "neighbor-supported"]
    # no released neighbor under the candidate parent: the model's top call stands
    final, source = vote(W, released, call, np.array(["", "", "", "Myeloid"], dtype=object), parent)
    assert final[3] == "NK" and source[3] == "model top call"


def test_cli_vote_and_suspects_from_another_folder(smoke_runs, toy_contract, tmp_path, monkeypatch):
    """Both commands read the run from any working directory and create their output folder."""
    import anndata as ad

    from rarebit.cli import main
    from rarebit.stacked_cvae.datasets import load_benchmark

    run = smoke_runs["a"]
    pred = pd.read_csv(run / "predictions.csv.gz", usecols=["cell_barcode", "method", "scenario"])
    cells = pred[(pred.method == "global_former_raw") & (pred.scenario == "clean")].cell_barcode.astype(str).unique()
    emb = ad.AnnData(np.zeros((len(cells), 1), np.float32), obs=pd.DataFrame(index=cells))
    emb.obsm["X_pca"] = np.random.default_rng(0).normal(size=(len(cells), 5))
    emb.write_h5ad(tmp_path / "embedding.h5ad")
    data = load_benchmark(toy_contract)
    classes = list(data["registry"].classes)
    p = np.full((len(data["cells"]), len(classes)), 0.1 / (len(classes) - 1))
    p[np.arange(len(p)), data["y"]] = 0.9
    table = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    table.insert(0, "cell_barcode", data["cells"])
    table.to_csv(tmp_path / "held_out.csv", index=False)
    monkeypatch.chdir(tmp_path)
    main(["vote", "--run", str(run), "--embedding", "embedding.h5ad", "--output", "new/vote.csv"])
    assert len(pd.read_csv(tmp_path / "new" / "vote.csv")) == len(cells)
    main(["suspects", "--contract", str(toy_contract), "--predictions", "held_out.csv", "--output", "other/s.csv"])
    assert (tmp_path / "other" / "s.csv").exists()
    assert json.loads((tmp_path / "other" / "s_summary.json").read_text())["flagged"] >= 0


# Every-donor calibration: pooled release rules and the library switch.


def _donor_calls(error_by_donor, calls_by_donor, k=2, cls=0):
    """Calls of class ``cls`` at one confidence (0.95): per donor, ``calls`` cells, a share ``error`` truly class 1."""
    p, y, d = [], [], []
    for i, (err, n) in enumerate(zip(error_by_donor, calls_by_donor)):
        wrong = int(round(err * n))
        prob = np.full((n, k), 0.05 / (k - 1))
        prob[:, cls] = 0.95
        p.append(prob)
        y += [1 - cls] * wrong + [cls] * (n - wrong)
        d += [f"d{i}"] * n
    p = np.concatenate(p)
    return p / p.sum(1, keepdims=True), np.asarray(y), np.asarray(d)


def test_cluster_bound_releases_a_clean_class_and_blocks_a_noisy_one():
    p, y, d = _donor_calls([0.02] * 10, [50] * 10)
    assert pooled_core_fit(p, y, d, rule="cluster_bound")["class_fits"][0] is not None
    p, y, d = _donor_calls([0.3] * 10, [50] * 10)
    assert pooled_core_fit(p, y, d, rule="cluster_bound")["class_fits"][0] is None


def test_cluster_bound_needs_three_donors_and_widens_with_donor_spread():
    p, y, d = _donor_calls([0.0, 0.0], [100, 100])
    assert pooled_core_fit(p, y, d, rule="cluster_bound")["class_fits"][0] is None
    # same pooled error (6%), once spread evenly and once concentrated in two donors
    even = pooled_core_fit(*_donor_calls([0.06] * 6, [50] * 6), rule="cluster_bound")["class_fits"][0]
    lumpy = pooled_core_fit(*_donor_calls([0.0, 0.0, 0.0, 0.0, 0.18, 0.18], [50] * 6),
                            rule="cluster_bound")["class_fits"][0]
    assert even is not None and lumpy is None


def test_donor_floor_skips_small_donors_but_keeps_the_worst_large_one():
    p, y, d = _donor_calls([0.0, 0.0, 0.0, 1.0], [40, 40, 40, 5])
    assert pooled_core_fit(p, y, d, rule="donor_floor")["class_fits"][0] is not None
    p, y, d = _donor_calls([0.0, 0.0, 0.2], [40, 40, 40])
    assert pooled_core_fit(p, y, d, rule="donor_floor")["class_fits"][0] is None


def test_unknown_rule_is_refused():
    p, y, d = _donor_calls([0.0] * 3, [20] * 3)
    with pytest.raises(ValueError):
        pooled_core_fit(p, y, d, rule="mean")


def test_library_every_donor_calibration_keeps_calls_and_uses_more_donors(toy_contract, smoke_runs, tmp_path):
    from rarebit.library import select_library

    base = select_library(toy_contract, smoke_runs, tmp_path / "held_out", calibration="held_out")
    default = select_library(toy_contract, smoke_runs, tmp_path / "default")
    explicit = select_library(toy_contract, smoke_runs, tmp_path / "explicit", calibration="every_donor_bound")
    pd.testing.assert_frame_equal(default, explicit)
    for mode in ["every_donor_floor", "every_donor_bound"]:
        lib = select_library(toy_contract, smoke_runs, tmp_path / mode, calibration=mode)
        assert (lib.prediction.to_numpy() == base.prediction.to_numpy()).all()
        sel = pd.read_csv(tmp_path / mode / "selected_members_per_fold.csv")
        ref = pd.read_csv(tmp_path / "held_out" / "selected_members_per_fold.csv")
        assert (sel.threshold_donors > ref.threshold_donors).all()
        assert (sel.members.map(json.loads) == ref.members.map(json.loads)).all()
    with pytest.raises(ValueError):
        select_library(toy_contract, smoke_runs, tmp_path / "bad", calibration="every_donor_bound",
                       noise_aware_calibration=True)


def test_default_calibration_and_the_toy_config():
    # the shipped config leaves the calibration at the default
    from pathlib import Path

    from rarebit.library import DEFAULT_CALIBRATION

    assert DEFAULT_CALIBRATION == "every_donor_bound"
    root = Path(__file__).resolve().parents[1] / "configs"
    assert "calibration" not in json.loads((root / "toy.json").read_text())


# The release thresholds: the fast fits give exactly what the straightforward loop over thresholds and donors gives.


def _loop_fit(probability, labels, donors, *, target_error=.1, minimum_calls=12, minimum_donors=2,
              minimum_calls_per_donor=0, donor_error_aggregation="mean", transition=None):
    """The original loop: every threshold, every donor, full-length masks."""
    p = normalize_probabilities(probability)
    if transition is not None:
        p = np.clip(np.asarray(probability, float), 1e-12, None)
        p = p / p.sum(1, keepdims=True)
    y, d = np.asarray(labels, int), np.asarray(donors, str)
    prediction, confidence = p.argmax(axis=1), p.max(axis=1)
    k = p.shape[1]
    fits = []
    for c in range(k):
        if transition is not None:
            t = np.asarray(transition, float)
            rho = 1.0 - t[c, c]
            tbar = float(np.max(np.delete(t[:, c], c))) if k > 1 else 0.0
            denom = max(1.0 - rho - tbar, 1e-6)
        rows = []
        for threshold in np.linspace(.5, .995, 100):
            selected = (prediction == c) & (confidence >= threshold)
            ds = sorted(set(d[selected]))
            if selected.sum() < minimum_calls or len(ds) < minimum_donors:
                continue
            if min(int((selected & (d == dn)).sum()) for dn in ds) < minimum_calls_per_donor:
                continue
            raw = [float((prediction[selected & (d == dn)] != y[selected & (d == dn)]).mean()) for dn in ds]
            errors = raw if transition is None else [float(np.clip((r - rho) / denom, 0.0, 1.0)) for r in raw]
            error = float(np.max(errors) if donor_error_aggregation == "worst" else np.mean(errors))
            row = dict(threshold=float(threshold), calls=int(selected.sum()), donor_count=len(ds), error=error,
                       mean_donor_error=float(np.mean(errors)), worst_donor_error=float(np.max(errors)))
            if transition is not None:
                row["observed_label_error"] = float(np.max(raw) if donor_error_aggregation == "worst" else np.mean(raw))
            rows.append(row)
        feasible = [r for r in rows if r["error"] <= target_error]
        fits.append(max(feasible, key=lambda r: (r["calls"], -r["error"])) if feasible else None)
    return fits


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("per_donor,aggregation", [(0, "mean"), (12, "worst"), (3, "mean")])
def test_fast_threshold_fits_equal_the_loop(seed, per_donor, aggregation):
    rng = np.random.default_rng(seed)
    n, k = 6000, 6
    y = rng.integers(0, k, n)
    donors = rng.choice([f"d{i}" for i in range(7)], n, p=[.25, .2, .15, .15, .1, .1, .05])
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += rng.uniform(1, 5, n)
    p = np.round(np.exp(logits) / np.exp(logits).sum(1, keepdims=True), 2)  # rounding makes ties at thresholds
    p = np.clip(p, 1e-3, None)
    fast = empirical_core_fit(p, y, donors, minimum_calls_per_donor=per_donor, donor_error_aggregation=aggregation)
    assert fast["schema"] == SCHEMA and sum(f is not None for f in fast["class_fits"]) >= 2  # real fits
    assert fast["class_fits"] == _loop_fit(p, y, donors, minimum_calls_per_donor=per_donor,
                                           donor_error_aggregation=aggregation)
    t = np.full((k, k), 0.02) + np.eye(k) * 0.88
    noisy = corrected_core_fit(p, y, donors, t, minimum_calls_per_donor=per_donor,
                               donor_error_aggregation=aggregation)
    assert noisy["class_fits"] == _loop_fit(p, y, donors, minimum_calls_per_donor=per_donor,
                                            donor_error_aggregation=aggregation, transition=t)


def test_a_class_is_released_only_under_its_own_parent():
    """At an exact tie between parent groups, the top class is not released under the other group."""
    from rarebit.thresholds import hierarchical_release

    p = np.array([[0.5, 0.25, 0.25], [0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
    ok = np.ones(3, bool)
    r = hierarchical_release(p, ["A", "B", "C"], {"A": "Y", "B": "X", "C": "X"}, ok, ok, ~ok)
    assert list(r["resolution"]) == ["parent_only", "broad_identity", "broad_identity"]
    assert list(r["identity"]) == ["X", "A", "B"]


# Release for any classifier (rarebit.release): the library's release step, model-agnostic.


CALS = ["held_out", "every_donor_floor", "every_donor_bound"]
CATEGORICAL = ["cell_barcode", "donor_id", "reference_label", "prediction", "core", "strict_core", "review",
               "resolution", "released_label", "parent_candidate"]


def logistic_fit_predict(data, fit, query, classes, fold):
    """A small deterministic classifier that also checks it never sees a query donor."""
    from sklearn.linear_model import LogisticRegression

    assert not set(data["donors"][fit]) & set(data["donors"][query]), fold
    x = data["counts"]
    x = np.log1p(np.asarray(x.multiply(1e4 / np.maximum(np.asarray(x.sum(1)), 1)).todense()))
    m = LogisticRegression(max_iter=300).fit(x[fit], data["y"][fit])
    p = np.full((len(query), len(classes)), 1e-8)
    p[:, m.classes_] = m.predict_proba(x[query])
    return p / p.sum(1, keepdims=True)


def _cat(df):
    c = df[CATEGORICAL].astype(object)
    return c.where(c.notna(), "<NA>").astype(str)


def same_frames(a, b, rtol=0.0, atol=0.0):
    """Calls and release identical; probabilities within rtol/atol (tables read back are renormalized, which moves
    probabilities near 1e-17 by a few units in the last place)."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    pcols = [c for c in a.columns if c.startswith("p_")]
    assert list(a.columns) == list(b.columns)
    pd.testing.assert_frame_equal(_cat(a), _cat(b))
    np.testing.assert_allclose(a[pcols].to_numpy(float), b[pcols].to_numpy(float), rtol=rtol, atol=atol)


@pytest.fixture(scope="module")
def certified(toy_contract, tmp_path_factory):
    from rarebit.release import certify

    root = tmp_path_factory.mktemp("certify")
    return {cal: (certify(toy_contract, logistic_fit_predict, root / cal, calibration=cal), root / cal)
            for cal in CALS}


def test_release_fold_is_the_libraries_calibration(toy_contract, smoke_runs):
    """release_fold equals the pre-1.2 library code (fit_calibration + calibrated_prediction_frame) on the library's
    own blended probabilities, under each calibration."""
    from rarebit.library import fold_library, norm
    from rarebit.release import CALIBRATIONS, release_fold
    from rarebit.stacked_cvae.calibration import calibrated_prediction_frame, fit_calibration
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import indices

    data = load_benchmark(toy_contract)
    data["noise_calibration"] = False
    classes = list(data["registry"].classes)
    role = json.loads((smoke_runs["a"] / "donor_roles.json").read_text())["outer_folds"][0]
    temp = indices(data, role["temperature"])
    temp = temp[data["readout_eligible"][temp]]
    thr = indices(data, role["threshold"])
    thr = thr[data["readout_eligible"][thr]]
    test = indices(data, role["test"])
    need = np.concatenate([temp, thr, test])
    dev, counts, oof, fin = fold_library(data, {k: v for k, v in smoke_runs.items()}, role,
                                         former_runs=list(smoke_runs), need=need)
    p = np.full((len(data["y"]), len(classes)), 1.0 / len(classes))
    p[need] = norm(sum(fin[k][need] * c for k, c in counts.items()) / sum(counts.values()))
    blend = norm(sum(oof[k] * c for k, c in counts.items()) / sum(counts.values()))
    for cal in CALS:
        if cal == "held_out":
            ref = fit_calibration(p, data, temp, thr, classes)
        else:
            pc = p.copy()
            pc[dev] = blend
            extra = dev[data["readout_eligible"][dev]]
            ref = fit_calibration(pc, data, np.concatenate([temp, extra]), np.concatenate([thr, extra]), classes,
                                  release_rule=CALIBRATIONS[cal])
        want = calibrated_prediction_frame(data, test, "m", "clean", p[test], ref, classes)
        got, cal_fit, _, _ = release_fold(data, dict(temperature=temp, threshold=thr, test=test, development=dev),
                                          p, None if cal == "held_out" else blend, classes, calibration=cal,
                                          method="m")
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        assert cal_fit["temperature"] == ref["temperature"]


def test_table_path_round_trips_the_librarys_probabilities(toy_contract, smoke_runs, tmp_path):
    """The library's own calibrated probabilities, read back through the table path, are unchanged."""
    from rarebit.library import select_library
    from rarebit.release import _load, fold_rows, read_roles, release_frames, table_to_rows

    lib = select_library(toy_contract, smoke_runs, tmp_path / "lib", calibration="held_out")
    pcols = [c for c in lib.columns if c.startswith("p_")]
    table = lib[["cell_barcode"] + pcols].rename(columns=lambda c: c[2:] if c.startswith("p_") else c)
    data = _load(toy_contract)
    classes = list(data["registry"].classes)
    one = read_roles(smoke_runs["a"] / "donor_roles.json")[:1]
    rows = fold_rows(data, one[0])
    arr = table_to_rows(table, data, classes, rows["test"], what="library")
    want = lib.set_index("cell_barcode").loc[data["cells"][rows["test"]], pcols].to_numpy(float)
    np.testing.assert_allclose(arr[rows["test"]], want, rtol=1e-12)
    with pytest.raises(ValueError, match="no final probabilities"):
        release_frames(toy_contract, one, {}, None, calibration="held_out")


def test_tables_and_arrays_release_identically(toy_contract, smoke_runs):
    """A probability table and the same values as an array give the same release with zero tolerance, under each
    calibration. Column-major input (what pandas gives) is renormalized exactly as row-major."""
    from rarebit.library import fold_library, norm
    from rarebit.release import _load, check_probabilities, fold_rows, read_roles, release_fold, release_frames

    x = np.random.default_rng(0).dirichlet(np.ones(25), size=500)
    names = [str(i) for i in range(25)]
    np.testing.assert_array_equal(check_probabilities(np.asfortranarray(x), names), check_probabilities(x, names))

    data = _load(toy_contract)
    classes = list(data["registry"].classes)
    role = read_roles(smoke_runs["a"] / "donor_roles.json")[0]
    rows = fold_rows(data, role)
    need = np.concatenate([rows["temperature"], rows["threshold"], rows["test"]])
    dev, counts, oof, fin = fold_library(data, dict(smoke_runs), role, former_runs=list(smoke_runs), need=need)
    np.testing.assert_array_equal(dev, rows["development"])
    p_need = norm(sum(fin[k][need] * c for k, c in counts.items()) / sum(counts.values()))
    blend = norm(sum(oof[k] * c for k, c in counts.items()) / sum(counts.values()))

    def table(values, cells):
        return pd.DataFrame(values, columns=classes).assign(cell_barcode=data["cells"][cells].astype(str))[
            ["cell_barcode"] + classes]

    p = np.full((len(data["y"]), len(classes)), 1.0 / len(classes))
    p[need] = check_probabilities(p_need, classes)
    for cal in CALS:
        dp = None if cal == "held_out" else check_probabilities(blend, classes)
        want = release_fold(data, rows, p, dp, classes, calibration=cal, method="m")[0]
        got = release_frames(toy_contract, [role], {role["outer"]: table(p_need, need)},
                             None if cal == "held_out" else {role["outer"]: table(blend, dev)},
                             calibration=cal, method="m")
        same_frames(got, want[got.columns])  # zero tolerance
        pd.testing.assert_frame_equal(got.reset_index(drop=True).astype(str),  # every column, exact text
                                      want[got.columns].reset_index(drop=True).astype(str))


def test_certify_equals_the_same_computation_by_hand(toy_contract, certified):
    from rarebit.release import _load, fold_rows, release_fold
    from rarebit.stacked_cvae.splits import grouped_roles, indices

    data = _load(toy_contract)
    classes = list(data["registry"].classes)
    roles = grouped_roles(data["donors"])["outer_folds"]
    el = data["fit_eligible"]
    for cal in CALS:
        frames = []
        for role in roles:
            rows = fold_rows(data, role)
            need = np.concatenate([rows["temperature"], rows["threshold"], rows["test"]])
            fit = indices(data, role["development"])
            p = np.full((len(data["y"]), len(classes)), 1.0 / len(classes))
            p[need] = logistic_fit_predict(data, fit[el[fit]], need, classes, None)
            dp = None
            if cal != "held_out":
                dev = rows["development"]
                o = np.full((len(data["y"]), len(classes)), np.nan)
                for inn in role["inner"]:
                    f = indices(data, inn["optimize"] + inn["checkpoint"])
                    q = dev[np.isin(data["donors"][dev], inn["assess"])]
                    o[q] = logistic_fit_predict(data, f[el[f]], q, classes, None)
                dp = o[dev]
            frames.append(release_fold(data, rows, p, dp, classes, calibration=cal)[0])
        want = pd.concat(frames, ignore_index=True)
        got = certified[cal][0]
        same_frames(got, want[got.columns], rtol=1e-12)
    assert len(certified["every_donor_bound"][0]) == len(data["y"])  # every cell released exactly once


def test_tables_written_by_certify_release_again_and_cli(toy_contract, certified, tmp_path):
    from rarebit import cli
    from rarebit.release import release_frames

    got, out = certified["every_donor_bound"]
    roles = tmp_path / "roles.json"
    cli.main(["roles", "--contract", str(toy_contract), "--output", str(roles)])
    names = [r["outer"] for r in json.loads(roles.read_text())["outer_folds"]]
    again = release_frames(toy_contract, roles, {o: out / o / "final.csv.gz" for o in names},
                           {o: out / o / "oof.csv.gz" for o in names})
    same_frames(again, got, rtol=1e-12, atol=1e-15)
    cli.main(["release", "--contract", str(toy_contract), "--roles", str(roles), "--predictions", str(out),
              "--output-dir", str(tmp_path / "cli")])
    same_frames(pd.read_csv(tmp_path / "cli" / "release_predictions.csv.gz", dtype={"cell_barcode": str}), got,
                rtol=1e-12, atol=1e-15)
    folds = pd.read_csv(tmp_path / "cli" / "release_folds.csv")
    assert len(folds) == len(names) and (folds.threshold_donors > 2).all()


def test_roles_equal_what_train_writes(toy_contract, smoke_runs, tmp_path):
    from rarebit.release import write_roles

    write_roles(toy_contract, tmp_path / "roles.json")
    assert (tmp_path / "roles.json").read_bytes() == (smoke_runs["a"] / "donor_roles.json").read_bytes()


def test_release_fails_fast_and_names_the_problem(toy_contract, certified):
    from rarebit.release import release_frames

    from rarebit.release import _load
    from rarebit.stacked_cvae.splits import grouped_roles

    _, out = certified["every_donor_bound"]
    data = _load(toy_contract)
    folds = grouped_roles(data["donors"])["outer_folds"][:1]
    o = folds[0]["outer"]
    fin = pd.read_csv(out / o / "final.csv.gz", dtype={"cell_barcode": str})
    oof = pd.read_csv(out / o / "oof.csv.gz", dtype={"cell_barcode": str})
    cls = [c for c in fin.columns if c != "cell_barcode"]

    def run(f=fin, d=oof, **kw):
        return release_frames(toy_contract, folds, {o: f}, {o: d}, **kw)

    run()  # the unmodified tables release
    with pytest.raises(ValueError, match=r"missing \['"):
        run(f=fin.drop(columns=cls[0]))
    with pytest.raises(ValueError, match=r"extra \['Other'\]"):
        run(f=fin.assign(Other=0.0))
    with pytest.raises(ValueError, match="negative"):
        run(f=fin.assign(**{cls[0]: -fin[cls[0]]}))
    with pytest.raises(ValueError, match="non-finite"):
        run(f=fin.assign(**{cls[0]: np.nan}))
    with pytest.raises(ValueError, match="summing outside"):
        run(f=fin.assign(**{cls[0]: fin[cls[0]] + 0.1}))
    with pytest.raises(ValueError, match="needed cells have no row"):
        run(f=fin.iloc[1:])
    with pytest.raises(ValueError, match="development.*needed cells have no row"):
        run(d=oof.iloc[1:])
    with pytest.raises(ValueError, match="not in the contract"):
        run(f=pd.concat([fin, fin.iloc[:1].assign(cell_barcode="no_such_cell")]))
    with pytest.raises(ValueError, match="duplicated"):
        run(f=pd.concat([fin, fin.iloc[:1]]))
    with pytest.raises(ValueError, match="no development"):
        release_frames(toy_contract, folds, {o: fin}, None)
    with pytest.raises(ValueError, match="calibration must be one of"):
        run(calibration="mean")


# Opt-in release settings for rare types: exposed settings and the per-type support report.
# Everything here is off by default; the first tests pin that the defaults give the default release.


DEFAULT_KEYS = {"schema", "class_fits", "target_error", "calibration_donors", "finite_sample_risk_guarantee",
                "authority", "release_rule", "minimum_calls_per_donor", "level", "infeasible_policy"}
ROW_KEYS = {"threshold", "calls", "donor_count", "error", "bound"}


def _calls(calls, errors, donors, confidence=0.99):
    """calls calls of class 0 at one confidence, dealt to donors donors in turn, the first errors wrong."""
    p = np.tile([confidence, 1 - confidence], (calls, 1))
    y = np.zeros(calls, int)
    y[:errors] = 1
    return p, y, np.array([f"d{i % donors:02d}" for i in range(calls)])


def _stack(*parts):
    return tuple(np.concatenate(x) for x in zip(*parts))


def _reference_fit(p, y, d, target=0.1, level=0.9):
    """The default cluster_bound rule, written out independently for one class (class 0)."""
    pred, conf = p.argmax(1), p.max(1)
    names, codes = np.unique(d, return_inverse=True)
    best = None
    for thr in np.linspace(0.5, 0.995, 100):
        sel = (pred == 0) & (conf >= thr)
        n = int(sel.sum())
        if n < 12:
            continue
        nd = np.bincount(codes[sel], minlength=len(names)).astype(float)
        wd = np.bincount(codes[sel], weights=(y[sel] != 0).astype(float), minlength=len(names))
        k = int((nd > 0).sum())
        if k < 3:
            continue
        e = wd.sum() / n
        cluster = np.sqrt(k / (k - 1) * np.sum((wd[nd > 0] - e * nd[nd > 0]) ** 2)) / n
        q = (wd.sum() + 0.5) / (n + 1.0)
        bound = e + student_t.ppf(level, k - 1) * max(cluster, np.sqrt(q * (1 - q) / n))
        if bound <= target and (best is None or (n, -bound) > (best[1], -best[2])):
            best = (float(thr), n, float(bound))
    return best


def test_defaults_keep_the_schema_and_rule():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n, k = int(rng.integers(5, 400)), int(rng.integers(2, 12))
        conf = rng.uniform(0.5, 1.0, n)
        p = np.column_stack([conf, 1 - conf])
        y = (rng.random(n) < rng.uniform(0.0, 0.25)).astype(int)
        d = rng.integers(0, k, n).astype(str)
        fit = pooled_core_fit(p, y, d, rule="cluster_bound")
        assert set(fit) == DEFAULT_KEYS
        row, ref = fit["class_fits"][0], _reference_fit(p, y, d)
        assert (row is None) == (ref is None)
        if row is not None:
            assert set(row) == ROW_KEYS
            assert (row["threshold"], row["calls"]) == ref[:2] and row["bound"] == pytest.approx(ref[2], abs=1e-12)
        explicit = pooled_core_fit(p, y, d, rule="cluster_bound", target_error=0.1, minimum_calls=12, level=0.9,
                                   minimum_donors=3, support=False)
        assert explicit == fit


def test_default_small_count_behavior_is_pinned():
    """The default rule's small-count thresholds: with no errors it releases from 12 calls (13 with 3 donors); the
    exact binomial limit would need 22. This is the default; stricter settings are opt-in."""
    assert pooled_core_fit(*_calls(12, 0, 6), rule="cluster_bound")["class_fits"][0] is not None
    assert pooled_core_fit(*_calls(12, 0, 3), rule="cluster_bound")["class_fits"][0] is None
    assert pooled_core_fit(*_calls(13, 0, 3), rule="cluster_bound")["class_fits"][0] is not None
    row = pooled_core_fit(*_calls(12, 0, 33), rule="cluster_bound")["class_fits"][0]
    assert row["donor_count"] == 12  # donors with calls, not all calibration donors, set the t quantile
    assert row["bound"] == pytest.approx(student_t.ppf(0.9, 11) * np.sqrt((0.5 / 13) * (12.5 / 13) / 12))
    assert pooled_core_fit(*_calls(30, 1, 6), rule="cluster_bound")["class_fits"][0] is not None
    # a user who wants the zero-error case to need 22 calls can ask for it
    assert pooled_core_fit(*_calls(21, 0, 6), rule="cluster_bound", minimum_calls=22)["class_fits"][0] is None
    assert pooled_core_fit(*_calls(22, 0, 6), rule="cluster_bound", minimum_calls=22)["class_fits"][0] is not None


def test_settings_reach_the_rule():
    p, y, d = _calls(40, 3, 6)  # 7.5% error
    assert pooled_core_fit(p, y, d, rule="cluster_bound")["class_fits"][0] is None
    loose = pooled_core_fit(p, y, d, rule="cluster_bound", target_error=0.2)
    assert loose["class_fits"][0] is not None and loose["target_error"] == 0.2
    lower = pooled_core_fit(p, y, d, rule="cluster_bound", level=0.6)
    assert lower["level"] == 0.6
    assert lower["class_fits"][0]["bound"] < loose["class_fits"][0]["bound"]
    # minimum calls and donors
    assert pooled_core_fit(*_calls(8, 0, 4), rule="cluster_bound")["class_fits"][0] is None
    small = pooled_core_fit(*_calls(8, 0, 4), rule="cluster_bound", minimum_calls=8, target_error=0.2)
    assert small["class_fits"][0] is not None and small["minimum_calls"] == 8
    assert pooled_core_fit(*_calls(40, 0, 2), rule="cluster_bound")["class_fits"][0] is None
    two = pooled_core_fit(*_calls(40, 0, 2), rule="cluster_bound", minimum_donors=2)
    assert two["class_fits"][0] is not None and two["minimum_donors"] == 2
    assert pooled_core_fit(*_calls(40, 0, 4), rule="cluster_bound", minimum_donors=5)["class_fits"][0] is None
    with pytest.raises(ValueError, match="minimum_donors"):
        pooled_core_fit(p, y, d, rule="cluster_bound", minimum_donors=1)
    with pytest.raises(TypeError):
        # an exact-limit floor was tested and not adopted
        pooled_core_fit(p, y, d, rule="cluster_bound", exact_floor=True)


def test_support_names_the_blocking_requirement():
    # four classes: released, too few calls, too few donors, bound above target
    def block(cls, calls, errors, donors, k=4):
        p = np.full((calls, k), 0.01 / (k - 1))
        p[:, cls] = 0.99
        y = np.full(calls, cls)
        y[:errors] = (cls + 1) % k
        return p, y, np.array([f"d{i % donors:02d}" for i in range(calls)])

    p, y, d = _stack(block(0, 60, 1, 6), block(1, 5, 0, 5), block(2, 30, 0, 2), block(3, 60, 20, 6))
    fit = pooled_core_fit(p, y, d, rule="cluster_bound", support=True)
    assert set(fit) == DEFAULT_KEYS | {"class_support"}
    s = fit["class_support"]
    assert [r["blocked_by"] for r in s] == ["", "calls", "donors", "bound"]
    assert set(r["blocked_by"] for r in s[1:]) <= set(SUPPORT_BLOCKS)
    assert [r["released"] for r in s] == [True, False, False, False]
    assert s[0]["calls_at_threshold"] == 60 and s[0]["errors_at_threshold"] == 1 and s[0]["donors_at_threshold"] == 6
    assert s[0]["bound_at_threshold"] == fit["class_fits"][0]["bound"]
    assert (s[1]["calls"], s[1]["donors_with_calls"], s[1]["smallest_bound"]) == (5, 5, None)
    assert (s[2]["calls"], s[2]["donors_with_calls"], s[2]["smallest_bound"]) == (30, 2, None)
    assert s[3]["smallest_bound"] > 0.1 and s[3]["smallest_bound_calls"] == 60 and s[3]["smallest_bound_errors"] == 20
    # class 0 holds its 59 right cells plus the 20 wrong calls of class 3 (labeled (3 + 1) % 4 = 0)
    assert s[0]["cells"] == 79 and s[1]["cells"] == 6 and s[3]["cells"] == 40
    # the fits themselves are those of a run without the report
    plain = pooled_core_fit(p, y, d, rule="cluster_bound")
    assert plain["class_fits"] == fit["class_fits"]
    # a stricter level shows a larger bound for the same threshold
    strict = pooled_core_fit(p, y, d, rule="cluster_bound", support=True, level=0.95)["class_support"]
    assert strict[0]["bound_at_threshold"] > s[0]["bound_at_threshold"]


def test_release_options_are_checked():
    assert set(RELEASE_OPTIONS) == {"target_error", "level", "minimum_calls", "minimum_donors", "support"}
    with pytest.raises(ValueError, match="unknown release options"):
        fit_calibration(None, {}, None, None, None, release_rule="cluster_bound", release_options={"alpha": 0.1})
    with pytest.raises(ValueError, match="unknown release options"):
        fit_calibration(None, {}, None, None, None, release_rule="cluster_bound",
                        release_options={"exact_floor": True})
    with pytest.raises(ValueError, match="not to held_out"):
        fit_calibration(None, {}, None, None, None, release_options={"level": 0.95})
    with pytest.raises(ValueError, match="not to held_out"):
        fit_calibration(None, {}, None, None, None, release_options={"support": []})


def test_library_options_and_support(toy_contract, smoke_runs, tmp_path):
    from rarebit import cli
    from rarebit.library import select_library
    from rarebit.stacked_cvae.datasets import load_benchmark

    base = select_library(toy_contract, smoke_runs, tmp_path / "base")
    # no options, and options that state the defaults, change nothing
    for name, options in {"none": None, "empty": {}, "defaults": dict(target_error=0.1, level=0.9, minimum_calls=12,
                                                                      minimum_donors=3)}.items():
        again = select_library(toy_contract, smoke_runs, tmp_path / name, release_options=options)
        pd.testing.assert_frame_equal(again, base, check_exact=True)
    sink = []
    strict = select_library(toy_contract, smoke_runs, tmp_path / "strict",
                           release_options=dict(level=0.99, minimum_calls=22, support=sink))
    assert (strict.prediction.to_numpy() == base.prediction.to_numpy()).all()
    released, released_base = strict.resolution.eq("broad_identity"), base.resolution.eq("broad_identity")
    assert not (released & ~released_base).any()  # stricter settings never release a cell the default does not
    pcols = [c for c in base.columns if c.startswith("p_")]
    np.testing.assert_array_equal(strict[pcols].to_numpy(), base[pcols].to_numpy())  # same temperature
    data = load_benchmark(toy_contract)
    classes = list(data["registry"].classes)
    parents = sorted(set(data["contract"]["parent_by_class"].values()))
    folds = pd.read_csv(tmp_path / "strict" / "selected_members_per_fold.csv")
    assert len(sink) == len(folds)
    for table in sink:
        t = pd.DataFrame(table)
        assert t[t.level == "type"].name.tolist() == classes
        assert sorted(t[t.level == "parent"].name) == parents
        assert (t.released == t.blocked_by.eq("")).all()
        assert t.calibration_donors.nunique() == 1 and (t.calibration_donors > 2).all()
        assert (t.calls <= t.calls_any_confidence).all()
    # a looser target releases at least as much; held_out refuses the settings
    loose = select_library(toy_contract, smoke_runs, tmp_path / "loose", release_options=dict(target_error=0.3))
    assert loose.resolution.eq("broad_identity").sum() >= released_base.sum()
    with pytest.raises(ValueError, match="not to held_out"):
        select_library(toy_contract, smoke_runs, tmp_path / "bad", calibration="held_out",
                       release_options=dict(level=0.95))
    # command line: the same library, plus release_support.csv
    def run_cli(out, *extra):
        args = ["library", "--contract", str(toy_contract), "--output-dir", str(out)]
        for name, run in smoke_runs.items():
            args += ["--run", f"{name}={run}"]
        cli.main(args + list(extra))

    run_cli(tmp_path / "cli", "--release-level", "0.99", "--release-min-calls", "22", "--release-support")
    with pytest.raises(SystemExit):
        run_cli(tmp_path / "cli_bad", "--release-strict-floor")  # the flag does not exist
    got = pd.read_csv(tmp_path / "cli" / "library_predictions.csv.gz", dtype={"cell_barcode": str})
    assert (got.resolution.to_numpy() == strict.resolution.to_numpy()).all()
    report = pd.read_csv(tmp_path / "cli" / "release_support.csv", keep_default_na=False)
    assert report.outer.tolist() == [o for o, table in zip(folds.outer, sink) for _ in table]
    assert report.name.tolist() == [r["name"] for table in sink for r in table]
    assert set(report.blocked_by) <= {"", "calls", "donors", "bound"}
    run_cli(tmp_path / "cli_plain")
    assert not (tmp_path / "cli_plain" / "release_support.csv").exists()
    plain = pd.read_csv(tmp_path / "cli_plain" / "library_predictions.csv.gz", dtype={"cell_barcode": str})
    assert (plain.resolution.to_numpy() == base.resolution.to_numpy()).all()
    # export recomputes each fold with the settings the library recorded
    from rarebit.bundle import export_bundle

    report = export_bundle(toy_contract, smoke_runs, tmp_path / "strict", tmp_path / "model", log=lambda *a: None)
    assert report["exported"] and not report["refused"]


def test_release_for_any_classifier_takes_the_same_options(toy_contract, tmp_path):
    from rarebit import cli
    from rarebit.release import certify

    base = certify(toy_contract, logistic_fit_predict, tmp_path / "base")
    sink = []
    strict = certify(toy_contract, logistic_fit_predict, tmp_path / "strict",
                    release_options=dict(level=0.99, minimum_calls=22, support=sink))
    assert (strict.prediction.to_numpy() == base.prediction.to_numpy()).all()
    assert not (strict.resolution.eq("broad_identity") & ~base.resolution.eq("broad_identity")).any()
    folds = pd.read_csv(tmp_path / "strict" / "release_folds.csv")
    assert len(sink) == len(folds)
    roles = tmp_path / "roles.json"
    cli.main(["roles", "--contract", str(toy_contract), "--output", str(roles)])
    cli.main(["release", "--contract", str(toy_contract), "--roles", str(roles), "--predictions",
              str(tmp_path / "base"), "--output-dir", str(tmp_path / "cli"), "--release-level", "0.99",
              "--release-min-calls", "22", "--release-support"])
    got = pd.read_csv(tmp_path / "cli" / "release_predictions.csv.gz", dtype={"cell_barcode": str})
    assert (got.resolution.to_numpy() == strict.resolution.to_numpy()).all()
    report = pd.read_csv(tmp_path / "cli" / "release_support.csv", keep_default_na=False)
    assert len(report) == sum(len(t) for t in sink) and report.outer.nunique() == len(folds)
    with pytest.raises(ValueError, match="not to held_out"):
        certify(toy_contract, logistic_fit_predict, calibration="held_out", release_options=dict(level=0.8))


# Release settings are checked wherever they enter; folds without test or calibration cells are named before any
# work.


def _near_truth(calls):
    """A fit_predict that records each call and returns confident probabilities of the label."""
    def fit_predict(data, fit, query, classes, fold):
        calls.append(fold)
        p = np.full((len(query), len(classes)), 0.05)
        p[np.arange(len(query)), data["y"][query]] = 0.85
        return p / p.sum(1, keepdims=True)
    return fit_predict


def test_pooled_fit_checks_its_settings():
    from rarebit.stacked_cvae.calibration import pooled_core_fit

    p, y, d = _calls(60, 0, 3)
    # donor_floor does not use level or minimum_donors: it refused nothing and recorded minimum_donors
    for kw in ({"minimum_donors": 5}, {"level": 0.95}, {"level": 0.9, "minimum_donors": 2}):
        with pytest.raises(InputError, match="only the cluster_bound rule"):
            pooled_core_fit(p, y, d, rule="donor_floor", **kw)
    fit = pooled_core_fit(p, y, d, rule="donor_floor", level=0.9, minimum_donors=3)  # the defaults pass
    assert fit == pooled_core_fit(p, y, d, rule="donor_floor") and "minimum_donors" not in fit
    for kw, name in [({"target_error": 0}, "target_error"), ({"target_error": 1}, "target_error"),
                     ({"target_error": 10}, "target_error"), ({"target_error": -0.1}, "target_error"),
                     ({"level": 0.4}, "level"), ({"level": 1.0}, "level"), ({"level": 90}, "level"),
                     ({"level": float("nan")}, "level"), ({"minimum_calls": 0}, "minimum_calls"),
                     ({"minimum_calls_per_donor": 0}, "minimum_calls_per_donor"),
                     ({"minimum_donors": 1}, "minimum_donors")]:
        for rule in ("cluster_bound", "donor_floor"):
            if rule == "donor_floor" and set(kw) & {"level", "minimum_donors"}:
                continue
            with pytest.raises(InputError, match=name):
                pooled_core_fit(p, y, d, rule=rule, **kw)
    # the ends of the ranges pass
    assert pooled_core_fit(p, y, d, rule="cluster_bound", target_error=0.999, level=0.5, minimum_calls=1,
                           minimum_calls_per_donor=1, minimum_donors=2)["class_fits"][0] is not None


def test_release_options_are_checked_before_any_work(toy_contract, smoke_runs, tmp_path):
    from rarebit.library import select_library
    from rarebit.release import certify, read_roles, release_frames

    with pytest.raises(InputError, match="target_error"):
        select_library(toy_contract, smoke_runs, tmp_path / "percent", release_options={"target_error": 10})
    with pytest.raises(InputError, match="only the cluster_bound rule"):
        select_library(toy_contract, smoke_runs, tmp_path / "floor", calibration="every_donor_floor",
                       release_options={"minimum_donors": 5})
    assert not (tmp_path / "percent").exists() and not (tmp_path / "floor").exists()
    calls = []
    with pytest.raises(InputError, match="level"):
        certify(toy_contract, _near_truth(calls), release_options={"level": 90})
    with pytest.raises(InputError, match="only the cluster_bound rule"):
        certify(toy_contract, _near_truth(calls), calibration="every_donor_floor", release_options={"level": 0.95})
    assert not calls
    roles = read_roles(smoke_runs["a"] / "donor_roles.json")[:1]
    with pytest.raises(InputError, match="minimum_calls"):  # before the tables are read
        release_frames(toy_contract, roles, {}, {}, release_options={"minimum_calls": 0})


def test_export_checks_the_settings_a_library_recorded(toy_contract, smoke_runs, tmp_path):
    """A library written before these checks may record settings that were never applied; export refuses them
    before recomputing anything."""
    import shutil

    from rarebit.bundle import export_bundle
    from rarebit.library import select_library

    select_library(toy_contract, smoke_runs, tmp_path / "lib", families=["former", "raw"])
    for name, change in {"floor": dict(calibration="every_donor_floor", release_options={"minimum_donors": 5}),
                         "level": dict(release_options={"level": 90})}.items():
        lib = tmp_path / f"lib_{name}"
        shutil.copytree(tmp_path / "lib", lib)
        settings = json.loads((lib / "library_settings.json").read_text())
        settings.update(change)
        (lib / "library_settings.json").write_text(json.dumps(settings))
        with pytest.raises(InputError, match="only the cluster_bound rule" if name == "floor" else "level"):
            export_bundle(toy_contract, smoke_runs, lib, tmp_path / f"model_{name}", log=lambda *a: None)
        assert not (tmp_path / f"model_{name}").exists()


@pytest.fixture(scope="module")
def condition_contract(toy_adata, tmp_path_factory):
    """The toy data with condition B in half the cells of four donors, A everywhere else."""
    from rarebit.prepare import prepare_dataset

    a = toy_adata.copy()
    some = a.obs["donor"].isin(["donor_01", "donor_02", "donor_03", "donor_04"]).to_numpy()
    a.obs["stim"] = np.where(some & (np.arange(a.n_obs) % 2 == 0), "B", "A")
    return prepare_dataset(a, tmp_path_factory.mktemp("conditions") / "data", label_key="cell_type",
                           donor_key="donor", condition_key="stim", parent_by_class=a.uns["toy_parents"],
                           marker_programs=a.uns["toy_markers"])


def test_folds_without_test_or_calibration_cells_are_named_first(condition_contract, toy_contract, smoke_runs,
                                                                 tmp_path):
    from rarebit.library import select_library
    from rarebit.release import certify, read_roles, release_frames

    calls = []
    fit_predict = _near_truth(calls)
    with pytest.raises(InputError, match=r"fold_\d\d: no test cells of test condition 'B' \(test donors"):
        certify(condition_contract, fit_predict, test_condition="B")
    with pytest.raises(InputError, match=r"fold_\d\d: no labeled cells of training condition 'B' to fit the "
                                         r"(temperature|threshold) on \((temperature|threshold) donors \[.*\]\)$"):
        certify(condition_contract, fit_predict, training_condition="B", calibration="held_out")
    with pytest.raises(InputError, match="fold_00: no labeled cells of training condition 'C' to fit the "
                                         "temperature on .* or development donors"):
        certify(condition_contract, fit_predict, training_condition="C")
    assert not calls  # nothing was fitted
    certify(condition_contract, fit_predict, test_condition="A")  # every test donor has A cells
    roles = read_roles(smoke_runs["a"] / "donor_roles.json")
    with pytest.raises(InputError, match="fold_00: no test cells of test condition 'X'"):
        release_frames(toy_contract, roles, {r["outer"]: "unread.csv" for r in roles},
                       {r["outer"]: "unread.csv" for r in roles}, test_condition="X")
    with pytest.raises(InputError, match="fold_00: no test cells of test condition 'X'"):
        select_library(toy_contract, smoke_runs, tmp_path / "lib", test_condition="X")
    assert not (tmp_path / "lib").exists()


# Label-noise estimation, noise-aware calibration and in-fold cleaning (CPU, seconds).


def _simulated(n_per_class=400, k=4, noise=0.2, sharp=0.85, seed=0):
    """True labels, observed labels with uniform flips, and well-calibrated predictions of the true labels."""
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(k), n_per_class)
    observed = truth.copy()
    flip = rng.random(len(truth)) < noise
    observed[flip] = (truth[flip] + rng.integers(1, k, flip.sum())) % k
    p = np.full((len(truth), k), (1 - sharp) / (k - 1))
    p[np.arange(len(truth)), truth] = sharp
    p = p * rng.uniform(0.8, 1.2, p.shape)
    return truth, observed, p / p.sum(1, keepdims=True)


def test_confident_learning_recovers_noise_rate_and_flags():
    from rarebit.noise import noise_model

    truth, observed, p = _simulated()
    m = noise_model(p, observed, 4)
    wrong = observed != truth
    assert abs(m["rate"] - wrong.mean()) < 0.03
    assert wrong[m["flags"]].mean() > 0.95 and m["flags"][wrong].mean() > 0.9
    np.testing.assert_allclose(m["transition"].sum(1), 1, atol=1e-9)
    assert np.all(np.diag(m["transition"]) > 0.7)


def test_no_noise_means_identity_and_no_flags():
    from rarebit.noise import noise_model

    truth, _, p = _simulated(noise=0.0)
    m = noise_model(p, truth, 4)
    assert m["rate"] < 1e-9 and not m["flags"].any()
    np.testing.assert_allclose(m["transition"], np.eye(4), atol=1e-9)


def test_corrected_core_equals_classic_with_identity_transition():
    from rarebit.noise import corrected_core_fit
    from rarebit.thresholds import empirical_core_fit

    truth, observed, p = _simulated(noise=0.05)
    donors = np.tile(["d1", "d2", "d3"], len(truth) // 3 + 1)[: len(truth)]
    a = empirical_core_fit(p, observed, donors)
    b = corrected_core_fit(p, observed, donors, np.eye(4))
    assert [r and r["threshold"] for r in a["class_fits"]] == [r and r["threshold"] for r in b["class_fits"]]


def test_correction_restores_release_under_noise():
    from rarebit.noise import corrected_core_fit, noise_model
    from rarebit.thresholds import empirical_core_fit

    truth, observed, p = _simulated(noise=0.2)
    donors = np.tile(["d1", "d2", "d3"], len(truth) // 3 + 1)[: len(truth)]
    classic = empirical_core_fit(p, observed, donors)
    assert all(r is None for r in classic["class_fits"])  # 20% label noise: no threshold reaches 10% error
    fixed = corrected_core_fit(p, observed, donors, noise_model(p, observed, 4)["transition"])
    assert all(r is not None for r in fixed["class_fits"])


def test_noise_aware_temperature_is_sharper_than_classic_under_noise():
    from rarebit.noise import fit_noise_aware_temperature, noise_model
    from rarebit.temperature import fit_temperature_scaling

    truth, observed, p = _simulated(noise=0.2, sharp=0.97)
    donors = np.tile(["d1", "d2"], len(truth) // 2)
    classic = fit_temperature_scaling(p, observed, donors)["temperature"]
    aware = fit_noise_aware_temperature(p, observed, donors, noise_model(p, observed, 4)["transition"])
    assert aware["temperature"] < classic  # the classic fit flattens probabilities to match the noise


def test_guard_keeps_classic_calibration_on_clean_labels():
    from rarebit.stacked_cvae.calibration import fit_calibration

    truth, _, p = _simulated(noise=0.0)
    donors = np.tile(["d1", "d2", "d3", "d4"], len(truth) // 4)
    data = dict(y=truth, donors=donors, contract=dict(parent_by_class={"0": "A", "1": "A", "2": "B", "3": "B"}))
    temp, thr = np.arange(0, len(truth), 2), np.arange(1, len(truth), 2)
    classes = ["0", "1", "2", "3"]
    classic = fit_calibration(p, data, temp, thr, classes)
    guarded = fit_calibration(p, {**data, "noise_calibration": True}, temp, thr, classes)
    assert guarded["noise"]["noise_aware"] is False
    assert guarded["temperature"] == classic["temperature"] and guarded["core"] == classic["core"]


def test_clean_then_train_with_fold_exclusions(smoke_runs, toy_contract, tmp_path):
    from rarebit import harness
    from rarebit.library import clean_folds, select_library

    payload = clean_folds(toy_contract, smoke_runs, guard=0.0)  # guard off: the toy labels are clean
    fold = payload["folds"]["fold_00"]
    assert fold["cleaning_applied"] and len(fold["excluded"]) == fold["flagged"]
    path = tmp_path / "exclusions.json"
    path.write_text(json.dumps(payload))
    run = tmp_path / "pass2"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions", str(path),
                  "--noise-aware-calibration"] + TRAIN_ARGS)
    audit = json.loads((run / "fold_00" / "role_cell_audit.json").read_text())
    first = json.loads((smoke_runs["a"] / "fold_00" / "role_cell_audit.json").read_text())
    assert audit["development_cells"] == first["development_cells"] - fold["flagged"]
    lib = select_library(toy_contract, {"a": run}, tmp_path / "lib", fold_exclusions=path,
                         noise_aware_calibration=True)
    assert lib.cell_barcode.is_unique and len(lib) > 0
    sel = pd.read_csv(tmp_path / "lib" / "selected_members_per_fold.csv")
    assert sel.development_cells[0] == audit["development_cells"]
    # the MLP members leave out the same cells as the run's own members
    from rarebit.mlp_members import train_members

    train_members(toy_contract, run, tmp_path / "m", families=["e7"], device="cpu", seeds=(1,), log=lambda *a: None)
    done = json.loads((tmp_path / "m" / "fold_00" / "e7" / "complete" / "final.json").read_text())
    assert done["n_train"] == audit["optimizer_cells"]
    # every-donor calibration keeps the excluded cells: they are left out of training and selection only
    select_library(toy_contract, {"a": run}, tmp_path / "every", fold_exclusions=path)
    select_library(toy_contract, {"a": run}, tmp_path / "plain")
    every = pd.read_csv(tmp_path / "every" / "selected_members_per_fold.csv")
    plain = pd.read_csv(tmp_path / "plain" / "selected_members_per_fold.csv")
    assert every.calibration[0] == "every_donor_bound"
    assert (every.temperature_cells[0], every.threshold_cells[0]) == (plain.temperature_cells[0],
                                                                      plain.threshold_cells[0])
    assert every.development_cells[0] == plain.development_cells[0] - fold["flagged"]


def test_suspect_report(toy_contract, tmp_path):
    from rarebit.noise import suspect_report
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract)
    classes = list(data["registry"].classes)
    y = data["y"].copy()
    k = len(classes)
    suspect = np.arange(0, len(y), 25)  # predictions confidently disagree with these labels
    target = (y + 1) % k
    target[~np.isin(np.arange(len(y)), suspect)] = y[~np.isin(np.arange(len(y)), suspect)]
    p = np.full((len(y), k), 0.1 / (k - 1))
    p[np.arange(len(y)), target] = 0.9
    frame = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    frame.insert(0, "cell_barcode", data["cells"])
    path = tmp_path / "pred.csv"
    frame.to_csv(path, index=False)
    table, summary = suspect_report(toy_contract, path)
    flagged = set(table[table.flagged].cell_barcode)
    expected = set(data["cells"][suspect[data["fit_eligible"][suspect]]])  # unlabeled toy cells are not reported
    assert flagged == expected and len(table) == data["fit_eligible"].sum()
    assert summary["flagged"] == len(expected) and summary["estimated_noise_rate"] > 0


def test_suspect_report_leaves_out_a_withheld_class(toy_contract, tmp_path):
    from rarebit.noise import suspect_report
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract, withheld_class="TypeD")
    classes = list(data["registry"].classes)
    p = np.full((len(data["cells"]), len(classes)), 0.05)
    p[np.arange(len(p)), data["y"]] = 0.9
    table = pd.DataFrame(p, columns=[f"p_{c}" for c in classes])
    table.insert(0, "cell_barcode", data["cells"])
    table.to_csv(tmp_path / "held_out.csv", index=False)  # no p_TypeD: trained without it
    report, summary = suspect_report(toy_contract, tmp_path / "held_out.csv")
    assert summary["withheld_class"] == "TypeD" and set(report.observed_label) <= set(classes)


# rarebit vote's options and inputs, a moved dataset, and rarebit release without --method-name (no training).


@pytest.fixture
def embedding(smoke_runs, tmp_path):
    """An embedding (obsm X_pca) of smoke run "a"'s predicted cells."""
    import anndata as ad

    pred = pd.read_csv(smoke_runs["a"] / "predictions.csv.gz", usecols=["cell_barcode", "method", "scenario"],
                       converters={"cell_barcode": str})
    cells = pred[(pred.method == "global_former_raw") & (pred.scenario == "clean")].cell_barcode.unique()
    emb = ad.AnnData(np.zeros((len(cells), 1), np.float32), obs=pd.DataFrame(index=cells))
    emb.obsm["X_pca"] = np.random.default_rng(0).normal(size=(len(cells), 5))
    emb.write_h5ad(tmp_path / "embedding.h5ad")
    return tmp_path / "embedding.h5ad"


def test_vote_names_what_is_wrong(smoke_runs, embedding, tmp_path, capsys):
    from rarebit import cli

    base = ["vote", "--run", str(smoke_runs["a"]), "--output", str(tmp_path / "vote.csv")]
    for extra, message in [(["--method", "global_former_rwa"],
                            r"method 'global_former_rwa' is not in .*predictions.csv.gz; its methods: \[.*"
                            r"'global_former_raw'"),
                           (["--obsm", "X_umap"], r"--obsm 'X_umap' is not in .*embedding.h5ad; its obsm keys: "
                                                  r"\['X_pca'\]"),
                           (["--embedding", str(tmp_path / "none.h5ad")], "--embedding .*none.h5ad: no such file"),
                           (["--run", str(tmp_path / "no_run")], "--run .*no_run: no donor_roles.json")]:
        with pytest.raises(SystemExit, match="rarebit vote: " + message):
            cli.main(base + ["--embedding", str(embedding)] + extra)
    with pytest.raises(MissingInputError, match="--embedding"):
        cli._vote(base[1:] + ["--embedding", str(tmp_path / "none.h5ad")])
    for n in ("0", "-3"):
        with pytest.raises(SystemExit) as stop:
            cli.main(base + ["--embedding", str(embedding), "--n-neighbors", n])
        assert stop.value.code == 2 and "--n-neighbors must be at least 1" in capsys.readouterr().err
    assert not (tmp_path / "vote.csv").exists()


def test_vote_takes_the_contract_after_the_dataset_moved(smoke_runs, toy_adata, toy_contract, embedding, tmp_path):
    from rarebit import cli
    from rarebit.neighbors import vote_run
    from rarebit.prepare import prepare_dataset

    run = tmp_path / "run"
    shutil.copytree(smoke_runs["a"], run)
    settings = json.loads((run / "run_contract.json").read_text())
    settings["dataset_contract"] = str(tmp_path / "moved" / "dataset_contract.json")
    (run / "run_contract.json").write_text(json.dumps(settings))
    out = tmp_path / "vote.csv"
    base = ["vote", "--run", str(run), "--embedding", str(embedding), "--output", str(out)]
    with pytest.raises(SystemExit, match=r"rarebit vote: .*moved/dataset_contract.json, the dataset contract .*"
                                         r"run_contract.json records, does not exist: if the dataset was moved, give "
                                         r"its new location \(--contract\)"):
        cli.main(base)
    with pytest.raises(SystemExit, match="--contract .*none.json: no such file"):
        cli.main(base + ["--contract", str(tmp_path / "none.json")])
    cli.main(base + ["--contract", str(toy_contract)])
    expected = vote_run(smoke_runs["a"], *_embedding(embedding))
    got = pd.read_csv(out, dtype={"cell_barcode": str}, keep_default_na=False).set_index("cell_barcode")
    assert list(got.index) == list(expected.index) and (got.label == expected.label).all()
    # a contract with other parent groups is not the run's
    other = prepare_dataset(toy_adata, tmp_path / "other", label_key="cell_type", donor_key="donor",
                            parent_by_class={c: "Group1" if c == "TypeA" else "Group2"
                                             for c in toy_adata.obs["cell_type"].unique()})
    with pytest.raises(MismatchError, match="differ from those .* was trained with"):
        vote_run(run, *_embedding(embedding), contract=other)


def _embedding(path):
    import anndata as ad

    emb = ad.read_h5ad(path)
    return emb.obsm["X_pca"], emb.obs_names


def test_release_has_no_method_name_option(capsys, tmp_path):
    """--method-name changed nothing: the output has the columns of library_predictions.csv.gz, which has no method
    column. It is no longer an option."""
    from rarebit import cli

    with pytest.raises(SystemExit) as stop:
        cli.main(["release", "--contract", str(tmp_path / "c.json"), "--roles", str(tmp_path / "roles.json"),
                  "--predictions", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--method-name", "lr"])
    assert stop.value.code == 2 and "unrecognized arguments: --method-name lr" in capsys.readouterr().err
