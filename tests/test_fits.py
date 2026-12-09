"""The CVAE member fits: what a finished fit may be reused for, the cells the losses select, semi-supervised fits."""

import json
import shutil

import numpy as np
import pytest
import torch

from rarebit import InputError, MismatchError
from rarebit.count_cvae import (
    GroupDroWeights,
    PureCvaeConfig,
    PureCvaeIdentityModel,
    hierarchical_supervised_contrastive_loss,
    perturb_counts,
    pure_batch_rows,
    pure_cvae_loss,
)
from rarebit.nb_cvae import (
    GeneralizedCvaeConfig,
    GeneralizedCvaeModel,
    build_class_registry,
    generalized_cvae_loss,
    perturb_counts as generalized_perturb_counts,
)

from conftest import TRAIN_ARGS


# Member fits: what a finished fit may be reused for, the fold exclusions a run is tied to, the donors each fit is
# audited against, and the encoder member's loss.


class Stop(Exception):
    pass


def stop(*args, **kwargs):
    raise Stop


def options(out):
    from rarebit.stacked_cvae.options import TrainingOptions

    return TrainingOptions(output_dir=out, source_sha256="s", code_hash="c", device="cpu", epochs=1, batch_size=64,
                           gene_budget=100)


def encoder_fit(data, out, **kwargs):
    """One small fit of the encoder member (the fastest family) on the first donors."""
    from rarebit.stacked_cvae.models import configurations
    from rarebit.stacked_cvae.training import fit_member

    donors = sorted(set(data["donors"]))
    o = options(out)
    cfg = configurations(["encoder"], o, 2718)["encoder"]
    return fit_member(data, o, "fold_00", "encoder", cfg, donors[:4], donors[4:5], donors[5:6], out / "fit", **kwargs)


def exclusions(path, folds):
    """A fold-exclusion file as rarebit clean writes it (the fields the run reads)."""
    path.write_text(json.dumps({"folds": folds, "excluded_sha256": "x"}))
    return path


def first_fold(toy_contract):
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.splits import grouped_roles

    data = load_benchmark(toy_contract)
    roles = grouped_roles(data["donors"])["outer_folds"]
    return data, roles


# ------------------------------------------------------------------------------------------------- reuse of fits
def test_reuse_needs_the_same_dataset_contract(smoke_runs, toy_adata, toy_contract, tmp_path):
    """--reuse-nonformer-from refuses fits made under another dataset contract, whose counts.h5ad can be identical
    (here only the marker programs differ), and fits of a run that does not record its contract."""
    from rarebit import harness
    from rarebit.prepare import prepare_dataset

    markers = dict(toy_adata.uns["toy_markers"])
    markers.pop(sorted(markers)[0])
    other = prepare_dataset(toy_adata, tmp_path / "other", label_key="cell_type", donor_key="donor",
                            parent_by_class=toy_adata.uns["toy_parents"], marker_programs=markers)
    assert json.loads(other.read_text())["counts_sha256"] == json.loads(toy_contract.read_text())["counts_sha256"]
    with pytest.raises(MismatchError, match="differs from this run in dataset contract$"):
        harness.main(["--dataset-contract", str(other), "--output-dir", str(tmp_path / "run"),
                      "--reuse-nonformer-from", str(smoke_runs["a"])] + TRAIN_ARGS)
    source = tmp_path / "unrecorded"
    shutil.copytree(smoke_runs["a"], source)
    settings = json.loads((source / "run_contract.json").read_text())
    settings.pop("contract_hash")
    (source / "run_contract.json").write_text(json.dumps(settings))
    with pytest.raises(MismatchError, match="differs from this run in dataset contract$"):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path / "run2"),
                      "--reuse-nonformer-from", str(source)] + TRAIN_ARGS)


def test_a_finished_fit_is_not_taken_for_other_cells_or_another_contract(toy_contract, tmp_path):
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract)
    first = encoder_fit(data, tmp_path)
    np.testing.assert_array_equal(encoder_fit(data, tmp_path)["probability"], first["probability"])  # the same fit
    donors = sorted(set(data["donors"]))
    for donor in (donors[0], donors[4]):  # an optimizer donor, then the checkpoint donor
        fewer = data["fit_eligible"].copy()
        fewer[np.flatnonzero((data["donors"] == donor) & fewer)[:5]] = False
        with pytest.raises(MismatchError, match="a finished fit with other settings"):
            encoder_fit(type(data)(data, fit_eligible=fewer), tmp_path)
    contract = dict(data["contract"], marker_programs={})
    with pytest.raises(MismatchError, match="a finished fit with other settings"):
        encoder_fit(type(data)(data, contract=contract), tmp_path)
    from rarebit.stacked_cvae.datasets import contract_hash

    started = json.loads((tmp_path / "fit" / "started.json").read_text())
    assert started["contract_hash"] == contract_hash(data["contract"])
    assert started["optimization_cell_hash"] == first["receipt"]["fit_record"]["optimization_cell_hash"]
    assert started["checkpoint_cell_hash"] == first["receipt"]["fit_record"]["checkpoint_cell_hash"]


# -------------------------------------------------------------------------------------------------- fold exclusions
def test_fold_exclusions_name_cells_of_the_dataset(toy_contract, tmp_path):
    from rarebit.stacked_cvae.datasets import load_fold_exclusions

    data, _ = first_fold(toy_contract)
    path = exclusions(tmp_path / "other.json",
                      {"fold_00": {"excluded": [str(data["cells"][0]), "cell_from_elsewhere"]}})
    with pytest.raises(InputError,
                       match=r"fold_00 excludes 1 cell\(s\) that are not in the dataset \('cell_from_elsewhere'\)"):
        load_fold_exclusions(path, data)


def test_fold_exclusions_must_be_made_for_the_run_folds(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)
    data, roles = first_fold(toy_contract)
    dev = np.flatnonzero(np.isin(data["donors"], roles[0]["development"]) & data["fit_eligible"])
    cells = data["cells"][dev[:5]].tolist()
    for name, folds, message in [
            ("other_test", {"fold_00": {"test": roles[1]["test"], "excluded": cells}}, "was made with test donors"),
            ("other_fold", {"fold_99": {"test": roles[0]["test"], "excluded": cells}}, "fold_99 is not an outer fold")]:
        run = tmp_path / name
        with pytest.raises(MismatchError, match=f"{message}.*another fold layout"):
            harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions",
                          str(exclusions(tmp_path / f"{name}.json", folds))] + TRAIN_ARGS)
        assert not run.exists()
    with pytest.raises(Stop):  # the fold's own test donors: accepted
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(tmp_path / "right"),
                      "--fold-exclusions", str(exclusions(tmp_path / "right.json", {
                          "fold_00": {"test": roles[0]["test"], "excluded": cells}}))] + TRAIN_ARGS)


def test_exclusions_that_empty_a_role_stop_before_the_run_folder(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    monkeypatch.setattr(harness, "run_fold", stop)
    data, roles = first_fold(toy_contract)
    role = roles[0]
    checkpoint = np.flatnonzero(np.isin(data["donors"], role["final_checkpoint"]) & data["fit_eligible"])
    path = exclusions(tmp_path / "empty.json", {"fold_00": {"test": role["test"],
                                                           "excluded": data["cells"][checkpoint].tolist()}})
    run = tmp_path / "run"
    with pytest.raises(InputError,
                       match=r"fold_00: its --fold-exclusions leave no labeled training cells for the final checkpoint "
                             r"donors .*Fold exclusions must leave labeled cells in every role"):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions",
                      str(path)] + TRAIN_ARGS)
    assert not run.exists()


def test_later_commands_read_the_exclusions_the_run_was_trained_with(toy_contract, tmp_path, monkeypatch):
    """members, novelty, library and export load a run's data with load_run_data: the exclusion file at the recorded
    path must still be the one the run was trained with, and must match the run's folds."""
    from rarebit import harness
    from rarebit.stacked_cvae.artifacts import digest
    from rarebit.stacked_cvae.datasets import load_run_data

    monkeypatch.setattr(harness, "run_fold", stop)
    data, roles = first_fold(toy_contract)
    dev = np.flatnonzero(np.isin(data["donors"], roles[0]["development"]) & data["fit_eligible"])
    path = exclusions(tmp_path / "clean.json", {"fold_00": {"test": roles[0]["test"],
                                                           "excluded": data["cells"][dev[:5]].tolist()}})
    run = tmp_path / "run"
    with pytest.raises(Stop):
        harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions",
                      str(path)] + TRAIN_ARGS)
    assert load_run_data(toy_contract, run)["fold_exclude"]["fold_00"].sum() == 5
    recorded = digest(path)
    # rarebit clean written again to the same path (for example with another --guard)
    exclusions(path, {"fold_00": {"test": roles[0]["test"], "excluded": data["cells"][dev[:20]].tolist()}})
    with pytest.raises(MismatchError, match="have changed since"):
        load_run_data(toy_contract, run)
    settings = json.loads((run / "run_contract.json").read_text())
    assert settings["fold_exclusions_file_sha256"] == recorded
    # a run that does not record the checksum (trained before it was recorded) reads the file as it is now, but the
    # file must still be made for the run's folds
    settings.pop("fold_exclusions_file_sha256")
    (run / "run_contract.json").write_text(json.dumps(settings))
    assert load_run_data(toy_contract, run)["fold_exclude"]["fold_00"].sum() == 20
    exclusions(path, {"fold_00": {"test": roles[1]["test"], "excluded": data["cells"][dev[:5]].tolist()}})
    with pytest.raises(MismatchError, match="another fold layout"):
        load_run_data(toy_contract, run)


# ----------------------------------------------------------------------------------------------- the donor audit
def test_fit_member_audits_the_held_out_donors(toy_contract, tmp_path):
    from rarebit.stacked_cvae.datasets import load_benchmark

    data = load_benchmark(toy_contract)
    optimizer = sorted(set(data["donors"]))[1]
    with pytest.raises(ValueError, match=f"Upstream donor exposure: \\['{optimizer}'\\]"):
        encoder_fit(data, tmp_path, forbidden_donors=["donor_99", optimizer])
    assert not (tmp_path / "fit" / "complete.json").exists()


def test_a_refused_donor_overlap_leaves_no_partial_fit(toy_contract, tmp_path, monkeypatch):
    """Overlapping training and checkpoint donors are refused before the fit folder starts, so the corrected call is not
    taken for a partial fit (it reaches the gene panel, stubbed here)."""
    from rarebit.stacked_cvae import training
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.models import configurations

    data, o, fit = load_benchmark(toy_contract), options(tmp_path), tmp_path / "fit"
    donors, config = sorted(set(data["donors"])), configurations(["encoder"], o, 2718)["encoder"]
    with pytest.raises(ValueError, match="Checkpoint donors overlap"):
        training.fit_member(data, o, "fold_00", "encoder", config, donors[:4], donors[3:4], donors[5:6], fit)
    assert not (fit / "started.json").exists()
    monkeypatch.setattr(training, "prepare_panel", stop)
    with pytest.raises(Stop):
        training.fit_member(data, o, "fold_00", "encoder", config, donors[:4], donors[4:5], donors[5:6], fit)


def test_rarebit_train_audits_every_fit_against_the_fold_held_out_donors(toy_contract, tmp_path, monkeypatch):
    from rarebit import harness

    real, seen = harness.fit_member, []

    def spy(*args, **kwargs):
        seen.append(kwargs.get("forbidden_donors"))
        return real(*args, **kwargs)

    monkeypatch.setattr(harness, "fit_member", spy)
    run = tmp_path / "run"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run)] + TRAIN_ARGS)
    role = json.loads((run / "donor_roles.json").read_text())["outer_folds"][0]
    held_out = sorted(role["test"] + role["temperature"] + role["threshold"])
    assert len(seen) == 12 and all(donors is not None and sorted(donors) == held_out for donors in seen)


# ------------------------------------------------------------------------------------------ the encoder's loss
def test_the_encoder_member_ignores_anchor_weight(toy_contract, tmp_path):
    from rarebit.stacked_cvae.datasets import Dataset, load_benchmark

    doc = " ".join(Dataset.__doc__.split())
    assert "the encoder member (mlp_plain) and the MLP members of rarebit members ignore it" in doc
    data = load_benchmark(toy_contract)
    weights = np.where(np.random.default_rng(0).random(len(data["y"])) < 0.5, 0.0, 1.0).astype(np.float32)
    plain = encoder_fit(data, tmp_path / "plain")
    weighted = encoder_fit(type(data)(data, anchor_weight=weights), tmp_path / "weighted")
    np.testing.assert_array_equal(plain["probability"], weighted["probability"])


# The CVAE losses select cells by positions found on the host: the same values and gradients as the boolean masks they
# replace, and a nonfinite batch loss still stops the fit.


CLASSES = ["a", "b", "c", "d", "e"]
PARENTS = {"a": "P", "b": "P", "c": "Q", "d": "R", "e": "Q"}  # d is alone under its parent


def _pure_model():
    torch.manual_seed(0)
    return PureCvaeIdentityModel(120, PureCvaeConfig(n_top_genes=120, hidden_dim=32), classes=CLASSES,
                                 parent_by_class=PARENTS)


def _generalized_model():
    torch.manual_seed(0)
    registry = build_class_registry(CLASSES, target_variable="label", parent_by_class=PARENTS)
    k = len(CLASSES)
    graph = dict(label_features=np.eye(k, 4, dtype="float32"), adjacency=np.eye(k, k, 1, dtype="float32"),
                 community_ids=np.full(k, -1), class_support=np.arange(1, k + 1, dtype="float32"))
    config = GeneralizedCvaeConfig(n_top_genes=120, hidden_dim=32, supervision_mode="partial_elbo",
                                   prior_distribution="lowrank_gaussian", use_shrinkage=True)
    return GeneralizedCvaeModel(120, registry, graph, config)


def _mask_objective(dro, losses, group_ids, supported, retain_unsupported):
    """The original Group DRO objective: one mask per group."""
    group_losses, present = [], []
    for group in range(len(dro.weights)):
        mask = (group_ids == group) & supported
        if mask.any():
            group_losses.append(losses[mask].mean())
            present.append(group)
    if not present:
        return losses.mean()
    indices = torch.tensor(present, dtype=torch.long)
    values = torch.stack(group_losses)
    with torch.no_grad():
        dro.weights[indices] *= torch.exp(dro.eta * values.detach().clamp(max=20.0))
        dro.weights = dro.weights / dro.weights.sum().clamp_min(1.0e-12)
        dro.weights = (1.0 - dro.smoothing) * dro.weights + dro.smoothing / len(dro.weights)
    local = dro.weights[indices]
    robust = (local / local.sum().clamp_min(1.0e-12) * values).sum()
    if retain_unsupported and (~supported).any():
        return robust * supported.float().mean() + losses[~supported].sum() / len(losses)
    return robust


@pytest.mark.parametrize("retain", [False, True])
def test_group_dro_positions_match_masks(retain):
    g = torch.Generator().manual_seed(0)
    group_ids = torch.randint(0, 9, (300,), generator=g)  # groups 9 to 11 are absent
    supported = torch.rand(300, generator=g) > 0.2
    base = torch.rand(300, generator=g)
    out = []
    for objective in (_mask_objective, None):
        losses = base.clone().requires_grad_(True)
        dro = GroupDroWeights(12, eta=0.05, smoothing=0.05, device="cpu")
        for _ in range(2):  # the group weights carry over between batches
            value = (objective(dro, losses, group_ids, supported, retain) if objective
                     else dro.objective(losses, group_ids, supported, retain_unsupported=retain))
        value.backward()
        out.append((value.detach(), losses.grad, dro.weights))
    for a, b in zip(*out):
        assert torch.equal(a, b)


def test_contrastive_partner_positions_match_masks():
    model = _pure_model()
    labels = torch.tensor([0, 0, 1, 3, 2, 2, 4, 1, 0])  # the one cell of class d has no partner
    host = dict(labels=labels.numpy(), anchor=np.ones(9, bool), groups=np.zeros(9, int), supported=np.ones(9, bool))
    rows = pure_batch_rows(model, host, 1, "cpu")
    assert rows["valid"].tolist() == [0, 1, 2, 4, 5, 6, 7, 8]
    base = torch.randn(9, 6, generator=torch.Generator().manual_seed(1))
    out = []
    for valid_rows in ("masks", None, rows["valid"]):
        identity = base.clone().requires_grad_(True)
        if valid_rows == "masks":  # the original computation
            normalized = torch.nn.functional.normalize(identity, dim=-1)
            similarity = normalized @ normalized.T / 0.15
            eye = torch.eye(9, dtype=torch.bool)
            same_class = labels[:, None].eq(labels[None]) & ~eye
            parents = model.parent_index[labels]
            same_parent = parents[:, None].eq(parents[None]) & ~same_class & ~eye
            weight = same_class.float() + 0.25 * same_parent.float()
            log_prob = similarity - torch.logsumexp(similarity.masked_fill(eye, -torch.inf), dim=1, keepdim=True)
            valid = weight.sum(dim=1) > 0
            weighted = (log_prob.masked_fill(eye, 0.0) * weight).sum(dim=1)
            value = -(weighted[valid] / weight.sum(dim=1)[valid]).mean()
        else:
            value = hierarchical_supervised_contrastive_loss(identity, labels, model.parent_index,
                                                             valid_rows=valid_rows)
        value.backward()
        out.append((value.detach(), identity.grad))
    for other in out[1:]:
        assert all(torch.equal(a, b) for a, b in zip(out[0], other))


@pytest.mark.parametrize("make_model", [_pure_model, _generalized_model])
def test_parent_probabilities_match_masks(make_model):
    model = make_model()
    base = torch.randn(16, len(CLASSES), generator=torch.Generator().manual_seed(2))
    out = []
    for use_masks in (True, False):
        logits = base.clone().requires_grad_(True)
        if use_masks:
            log_p = torch.nn.functional.log_softmax(logits, dim=-1)
            value = torch.stack([torch.logsumexp(log_p[:, model.parent_index == p], dim=-1)
                                 for p in range(int(model.parent_index.max()) + 1)], dim=-1)
        else:
            value = model.parent_log_probabilities(logits)
        (value * torch.arange(value.shape[1])).sum().backward()
        out.append((value.detach(), logits.grad))
    assert all(torch.equal(a, b) for a, b in zip(*out))
    assert "parent_members" not in model.state_dict()


@pytest.mark.parametrize("thin", [perturb_counts, generalized_perturb_counts])
def test_thinned_out_cells_keep_their_counts(thin):
    counts = torch.tensor([[1.0, 0, 0, 0], [5, 7, 3, 9], [0, 1, 0, 0], [2, 0, 0, 1]])
    config = PureCvaeConfig(thinning_keep_probability=0.3, gene_dropout_probability=0.5)
    torch.manual_seed(0)
    thinned = torch.binomial(counts, torch.full_like(counts, 0.3)) * (torch.rand_like(counts) >= 0.5)
    empty = thinned.sum(dim=1) == 0
    assert empty.any() and not empty.all()
    thinned[empty] = counts[empty]  # the original in-place form
    torch.manual_seed(0)
    assert torch.equal(thin(counts, config), thinned)


def test_distribution_checks_only_outside_training():
    model = _generalized_model()
    with torch.no_grad():
        model.energy_head.prototypes.fill_(float("nan"))
    counts = torch.poisson(torch.full((8, 120), 2.0), generator=torch.Generator().manual_seed(5))
    assert torch.isnan(model.train().forward_identity(counts)["class_logits"]).all()
    with pytest.raises(ValueError, match="invalid values"):
        model.eval().forward_identity(counts)


def test_losses_are_the_same_with_host_copies():
    g = torch.Generator().manual_seed(3)
    counts = torch.poisson(torch.full((40, 120), 2.0), generator=g)
    labels = torch.randint(0, len(CLASSES), (40,), generator=g)
    anchor = torch.rand(40, generator=g) > 0.3
    groups = torch.randint(0, 6, (40,), generator=g)
    supported = torch.rand(40, generator=g) > 0.2
    weight = torch.rand(40, generator=g)
    for make_model in (_pure_model, _generalized_model):
        out = []
        for with_host in (False, True):
            model = make_model()
            torch.manual_seed(4)
            if make_model is _pure_model:
                host = dict(labels=labels.numpy(), anchor=anchor.numpy(), groups=groups.numpy(),
                            supported=supported.numpy()) if with_host else None
                dro = GroupDroWeights(6, eta=0.05, smoothing=0.05, device="cpu")
                loss, parts = pure_cvae_loss(model, counts, labels, anchor, groups, supported, dro, epoch=1,
                                             anchor_weight=weight, host=host)
            else:
                candidates = torch.nn.functional.one_hot(labels, len(CLASSES)).bool() | ~anchor[:, None]
                bundle = generalized_cvae_loss(model, counts, labels, anchor, candidates, groups, None, epoch=1,
                                               anchor_weight=weight,
                                               host=dict(anchor=anchor.numpy()) if with_host else None)
                loss, parts = bundle.total, bundle.parts
                assert bundle.counts["trusted_anchor_cells"] == int(anchor.sum())
            loss.backward()
            out.append([loss.detach(), *parts.values(), *(p.grad for p in model.parameters() if p.grad is not None)])
        assert len(out[0]) == len(out[1]) and all(torch.equal(a, b) for a, b in zip(*out))


@pytest.mark.parametrize("family,then_fail", [("former", False), ("former", True), ("raw", False)])
def test_nonfinite_loss_stops_the_fit(toy_contract, tmp_path, monkeypatch, family, then_fail):
    from rarebit.stacked_cvae import training
    from rarebit.stacked_cvae.datasets import load_benchmark
    from rarebit.stacked_cvae.models import configurations
    from rarebit.stacked_cvae.options import TrainingOptions
    from rarebit.stacked_cvae.splits import grouped_roles

    data = load_benchmark(toy_contract)
    inner = grouped_roles(data["donors"])["outer_folds"][0]["inner"][0]
    options = TrainingOptions(output_dir=tmp_path, source_sha256="s", code_hash="c", device="cpu", epochs=2,
                              batch_size=32, gene_budget=100)
    config = configurations([family], options, 2718)[family]
    name = "pure_cvae_loss" if family == "former" else "generalized_cvae_loss"
    real, calls = getattr(training, name), []

    def broken(*args, **kwargs):
        # the second batch's loss is NaN (the parameters then become NaN); with then_fail the third batch raises
        calls.append(1)
        if then_fail and len(calls) == 3:
            raise RuntimeError("a later error")
        out = real(*args, **kwargs)
        if len(calls) != 2:
            return out
        if family == "former":
            return out[0] * float("nan"), out[1]
        out.total = out.total * float("nan")
        return out

    monkeypatch.setattr(training, name, broken)
    with pytest.raises(ValueError, match="Nonfinite training loss in .*, epoch 0"):
        training.fit_member(data, options, "fold_00", family, config, inner["optimize"], inner["checkpoint"],
                            inner["assess"], tmp_path / "fit")
    assert len(calls) >= 3


# Semi-supervised members: unlabeled cells enter only partial-ELBO generalized fits (CPU, seconds).


SSL = ["--member-override", "supervision_mode=partial_elbo", "--member-override",
       "nonanchor_prior_objective=joint_variational", "--member-override", "class_prior_mode=training_support"]


def _fit(run, family, seed="seed_2718", fit="final"):
    folder = run / "fold_00" / family / seed / fit
    return json.loads((folder / "complete.json").read_text()), np.load(folder / "predictions.npz")


@pytest.fixture(scope="module")
def half_labeled(toy_contract, tmp_path_factory):
    from rarebit.prepare import hide_labels

    return hide_labels(toy_contract, tmp_path_factory.mktemp("half") / "toy_half", 0.5, seed=3)


def test_hide_labels(half_labeled, toy_contract):
    from rarebit.stacked_cvae.datasets import load_benchmark

    full, half = load_benchmark(toy_contract), load_benchmark(half_labeled)
    assert half["unlabeled"].any() and not full["unlabeled"].any()
    assert not (half["fit_eligible"] & half["unlabeled"]).any()
    assert (half["fit_eligible"] | half["unlabeled"]).sum() == full["fit_eligible"].sum()
    assert np.array_equal(half["truth"], full["truth"])
    assert half["candidates"][half["unlabeled"]].all() and not half["anchor"][half["unlabeled"]].any()


def test_partial_elbo_settings_change_nothing_when_every_cell_is_labeled(smoke_runs, toy_contract, tmp_path):
    from rarebit import harness

    run = tmp_path / "ssl_settings"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run)] + TRAIN_ARGS + SSL)
    for fit in ["final", "inner_0"]:
        _, a = _fit(smoke_runs["a"], "raw", fit=fit)
        _, b = _fit(run, "raw", fit=fit)
        np.testing.assert_array_equal(a["probability"], b["probability"])


def test_semi_supervised_needs_partial_elbo(half_labeled, tmp_path):
    from rarebit import harness

    with pytest.raises(ValueError, match="partial_elbo"):
        harness.main(["--dataset-contract", str(half_labeled), "--output-dir", str(tmp_path / "x"),
                      "--semi-supervised"] + TRAIN_ARGS)


def test_semi_supervised_uses_unlabeled_cells_only_in_generalized_fits(half_labeled, tmp_path):
    from rarebit import harness
    from rarebit.stacked_cvae.datasets import load_benchmark

    plain, semi = tmp_path / "plain", tmp_path / "semi"
    harness.main(["--dataset-contract", str(half_labeled), "--output-dir", str(plain)] + TRAIN_ARGS + SSL)
    harness.main(["--dataset-contract", str(half_labeled), "--output-dir", str(semi), "--semi-supervised"]
                 + TRAIN_ARGS + SSL)
    data = load_benchmark(half_labeled)
    roles = json.loads((semi / "donor_roles.json").read_text())["outer_folds"][0]
    expected = int(np.isin(data["donors"], roles["final_optimize"])[data["unlabeled"]].sum())
    rp, _ = _fit(plain, "raw")
    rs, ps = _fit(semi, "raw")
    assert rs["unlabeled_optimization_cells"] == expected > 0
    assert rs["optimization_cells"] == rp["optimization_cells"] and "unlabeled_optimization_cells" not in rp
    for family in ["former", "encoder"]:
        assert "unlabeled_optimization_cells" not in _fit(semi, family)[0]
    panel = lambda run: json.loads((run / "fold_00" / "raw" / "seed_2718" / "final" / "gene_panel.json").read_text())
    assert panel(plain)["panel_sha256"] == panel(semi)["panel_sha256"]
    _, pp = _fit(plain, "raw")
    assert not np.array_equal(pp["probability"], ps["probability"])
    assert (semi / "predictions.csv.gz").exists()


def test_semi_supervised_demotes_fold_exclusions(smoke_runs, toy_contract, tmp_path):
    from rarebit import harness
    from rarebit.library import clean_folds

    payload = clean_folds(toy_contract, smoke_runs, guard=0.0)
    path = tmp_path / "exclusions.json"
    path.write_text(json.dumps(payload))
    run = tmp_path / "demoted"
    harness.main(["--dataset-contract", str(toy_contract), "--output-dir", str(run), "--fold-exclusions", str(path),
                  "--semi-supervised"] + TRAIN_ARGS + SSL)
    receipt, _ = _fit(run, "raw")
    first, _ = _fit(smoke_runs["a"], "raw")
    demoted = receipt["unlabeled_optimization_cells"]
    assert 0 < demoted <= payload["folds"]["fold_00"]["flagged"]
    assert receipt["optimization_cells"] + demoted == first["optimization_cells"]


# The NB-CVAE members' memory and configuration checks.


def test_centroid_distances_equal_the_broadcast_form():
    """The nearest-centroid probabilities compute their distances one class at a time (the broadcast form builds a
    cells x classes x genes array); the values are the same bit for bit, in float32 and float64."""
    from rarebit.nb_cvae import mean_squared_distances

    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        rows = rng.normal(size=(257, 131)).astype(dtype)
        centroids = rng.normal(size=(9, 131)).astype(dtype)
        got = mean_squared_distances(rows, centroids)
        assert got.dtype == dtype
        assert np.array_equal(got, ((rows[:, None, :] - centroids[None]) ** 2).mean(axis=2))


def test_generalized_config_checks_rates_probabilities_and_seed():
    from rarebit.nb_cvae import PureCvaeError

    GeneralizedCvaeConfig().validate()
    for field, value in [("dropout_rate", 1.5), ("gene_dropout_probability", 2.0), ("thinning_keep_probability", 1.5),
                         ("thinning_keep_probability", 0.0), ("learning_rate", -1e-3), ("learning_rate", float("nan")),
                         ("weight_decay", -0.1), ("seed", -1), ("seed", 2 ** 32)]:
        with pytest.raises(PureCvaeError, match=field.split("_")[0]):
            GeneralizedCvaeConfig(**{field: value}).validate()


def test_member_configs_refuse_weights_that_are_not_finite_or_negative():
    from rarebit.nb_cvae import PureCvaeError

    for config, field in [(GeneralizedCvaeConfig, "identity_kl_weight"), (GeneralizedCvaeConfig, "rare_focal_gamma"),
                          (GeneralizedCvaeConfig, "shrinkage_strength"), (PureCvaeConfig, "kl_weight")]:
        for value in (float("nan"), float("inf"), -1.0):
            with pytest.raises(PureCvaeError, match=field):
                config(**{field: value}).validate()
    for config in (GeneralizedCvaeConfig, PureCvaeConfig):
        for value in (float("nan"), float("inf"), 0.0):
            with pytest.raises(PureCvaeError, match="head_lr_multiplier"):
                config(head_lr_multiplier=value).validate()
