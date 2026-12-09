"""Gene panels, member fitting and checkpoint selection."""

from __future__ import annotations
import dataclasses
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from rarebit.devices import resolve_device
from rarebit.errors import InputError, MismatchError
from rarebit.nb_cvae import (
    GeneralizedCvaeModel,
    average_state_dicts,
    build_train_only_label_graph,
    generalized_cvae_loss,
)
from rarebit.count_cvae import (
    GroupDroWeights,
    PureCvaeIdentityModel,
    pure_cvae_loss,
    select_train_only_genes,
    set_deterministic_seed,
)
from rarebit.genes import select_gene_panel
from rarebit.provenance import audit_fit_genealogy, fit_record, stable_hash
from rarebit.stacked_cvae.artifacts import digest, log, write_json
from rarebit.stacked_cvae.datasets import contract_hash
from rarebit.stacked_cvae.inference import predict
from rarebit.stacked_cvae.models import SupervisedEncoder
from rarebit.stacked_cvae.options import TrainingOptions
from rarebit.stacked_cvae.splits import indices
from rarebit.temperature import donor_class_weights


def selection_score(p, y, donors):
    """Checkpoint score from per-donor class recall and F1 (groups of 12 or more cells) and weighted log loss."""
    pred = p.argmax(axis=1)
    recalls = []
    f1 = []
    for d in sorted(set(donors)):
        for c in sorted(set(y[donors == d])):
            true = (donors == d) & (y == c)
            calls = (donors == d) & (pred == c)
            if true.sum() < 12:
                continue
            tp = int((true & calls).sum())
            recalls.append(tp / true.sum())
            f1.append(2 * tp / max(true.sum() + calls.sum(), 1))
    w = donor_class_weights(y, donors)
    ll = float(np.sum(w * -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))))
    if not recalls:
        return -ll
    return float(
        np.mean(recalls)
        + 0.25 * np.mean(f1)
        + 0.1 * np.quantile(recalls, 0.1)
        - 0.02 * ll
    )


def prepare_panel(data, train, kind, args, cache_root):
    """Select and cache a gene panel using only the training rows."""
    from rarebit.nb_cvae import (
        select_boundary_aware_genes,
        select_global_deviance_genes,
    )

    key = stable_hash(
        dict(
            train=data["cells"][train].tolist(),
            kind=kind,
            budget=args.gene_budget,
            source=args.source_sha256,
            marker_programs=data.get("marker_programs"),
            forbidden_genes=data.get("forbidden_genes", []),
        )
    )
    path = cache_root / key
    if (path / "receipt.json").exists():
        archive = np.load(path / "panel.npz")
        selected = archive["selected"]
        receipt = json.loads((path / "receipt.json").read_text())
        return selected, receipt
    path.mkdir(parents=True, exist_ok=True)
    if kind == "raw":
        selected, receipt = select_gene_panel(
            data["counts"],
            data["genes"],
            train,
            data["y"],
            data["donors"],
            data["registry"].classes,
            budget=args.gene_budget,
            preserve_markers=True,
            marker_programs=data.get("marker_programs"),
            allowed=~np.isin(data["genes"], data.get("forbidden_genes", [])),
        )
    else:
        available = np.flatnonzero(
            data["current"] & ~np.isin(data["genes"], data.get("forbidden_genes", []))
        )
        sub = data["counts"][:, available]
        if kind == "former":
            local = select_train_only_genes(sub, train, args.gene_budget)
        else:
            local, _ = select_global_deviance_genes(sub, train, args.gene_budget)
            g = build_train_only_label_graph(
                sub[:, local],
                data["y"],
                data["donor_ids"],
                train,
                data["registry"],
                allow_sparse_fallback=data.get("graph_sparse_fallback", False),
            )
            local, _ = select_boundary_aware_genes(
                sub,
                train,
                data["y"],
                data["donor_ids"],
                data["registry"],
                args.gene_budget,
                label_graph=g["adjacency"],
            )
        selected = available[local]
        receipt = dict(
            selection=f"frozen_{kind}_selector_refit_train_only",
            input_genes=int(data["current"].sum()),
            selected_genes=len(selected),
            train_donors=sorted(set(data["donors"][train])),
            panel_sha256=hashlib.sha256(
                "\n".join(data["genes"][selected]).encode()
            ).hexdigest(),
        )
    np.savez_compressed(path / "panel.npz", selected=selected)
    write_json(path / "receipt.json", receipt)
    return selected, receipt


def _any_nonfinite(losses):
    """Whether any batch loss (detached 0-dim tensors) is NaN or infinite; False when they cannot be read."""
    try:
        return bool(losses) and not bool(torch.isfinite(torch.stack(losses)).all())
    except Exception:  # noqa: BLE001 - the device may be unusable after the error being handled
        return False


def build_optimizer(model, config, family):
    """AdamW over all parameters; the CVAE members' class-density head (energy_head) can get its own learning
    rate (config.head_lr_multiplier). The default multiplier 1 gives one parameter group."""
    multiplier = float(getattr(config, "head_lr_multiplier", 1.0))
    if family == "encoder" or multiplier == 1.0:
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    named = list(model.named_parameters())
    head = [p for n, p in named if n.startswith("energy_head.")]
    rest = [p for n, p in named if not n.startswith("energy_head.")]
    if not head:
        raise ValueError(f"{family}: head_lr_multiplier set but the model has no energy_head parameters")
    return torch.optim.AdamW([{"params": rest}, {"params": head, "lr": config.learning_rate * multiplier}],
                             lr=config.learning_rate, weight_decay=config.weight_decay)


def fit_member(
    data,
    args: TrainingOptions,
    outer,
    family,
    config,
    train_names,
    checkpoint_names,
    evaluate_names,
    folder,
    *,
    final=False,
    forbidden_donors=None,
):
    """Fit one member, or reuse a finished fit with the same signature (settings, donors, cells and dataset
    contract). forbidden_donors are donors the fit must not use (rarebit train passes the outer fold's test,
    temperature and threshold donors); the fit's donors are audited against them before training."""
    started = time.time()
    train = indices(data, train_names)
    validation = indices(data, checkpoint_names)
    if "fit_eligible" in data:
        train = train[data["fit_eligible"][train]]
        validation = validation[data["fit_eligible"][validation]]
        if not len(train) or not len(validation):
            raise ValueError("Empty fit partition after identity exclusion.")
    # semi-supervised fits: unlabeled cells of the training donors join the training draw (likelihood and class
    # prior only); gene panel, label graph, sampling balance and checkpoint selection still use labeled cells
    unlabeled_rows = np.array([], dtype=np.int64)
    if data.get("semi_supervised") and family not in {"former", "encoder"}:
        if config.supervision_mode != "partial_elbo":
            raise InputError("Semi-supervised fits need supervision_mode='partial_elbo'.")
        if config.factorization_mode != "global_covariance" or config.donor_generalization != "none" \
                or config.use_distillation:
            raise InputError("Semi-supervised fits support global_covariance, no donor penalty, no distillation.")
        pool = indices(data, train_names)
        unlabeled_rows = pool[data["unlabeled"][pool]]
    evaluate = np.arange(len(data["y"])) if final else indices(data, evaluate_names)
    fit_names = sorted(set(train_names) | set(checkpoint_names))
    optimization_cell_hash = stable_hash(data["cells"][train].tolist())
    checkpoint_cell_hash = stable_hash(data["cells"][validation].tolist())
    contract = dict(
        outer=outer,
        family=family,
        config=dataclasses.asdict(config),
        train=sorted(train_names),
        checkpoint=sorted(checkpoint_names),
        evaluate=sorted(evaluate_names),
        source=args.source_sha256,
        code=args.code_hash,
        fit_eligibility_policy=data.get(
            "fit_eligibility_policy", "all_declared_fit_donor_cells"
        ),
        # classes, parent groups and marker programs, and the cells fitted: a finished fit made under another
        # dataset contract or with other cells of the same donors is not reused
        contract_hash=contract_hash(data["contract"]) if data.get("contract") is not None else None,
        optimization_cell_hash=optimization_cell_hash,
        checkpoint_cell_hash=checkpoint_cell_hash,
    )
    if len(unlabeled_rows):
        contract["unlabeled_optimization_cells"] = stable_hash(data["cells"][unlabeled_rows].tolist())
    signature = stable_hash(contract)
    if (folder / "complete.json").exists():
        receipt = json.loads((folder / "complete.json").read_text())
        if receipt["signature"] != signature:
            raise MismatchError(f"{folder}: a finished fit with other settings is there; refusing to reuse it.")
        ar = np.load(folder / "predictions.npz")
        return dict(
            probability=ar["probability"],
            latent=ar["latent"],
            rows=ar["rows"],
            receipt=receipt,
        )
    if set(train_names) & set(checkpoint_names):
        raise ValueError("Checkpoint donors overlap optimizer donors.")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "started.json").exists() and not args.resume:
        raise ValueError("Partial fit requires explicit resume.")
    write_json(folder / "started.json", contract)
    panel_kind = family if family in {"former", "restricted"} else "raw"
    selected, panel = prepare_panel(
        data, train, panel_kind, args, args.output_dir / "feature_cache"
    )
    feature_record = fit_record(
        "features", train_names, panel_hash=panel["panel_sha256"]
    )
    record = fit_record(
        "member_checkpoint",
        fit_names,
        parents=[feature_record],
        optimization_donors=sorted(train_names),
        checkpoint_donors=sorted(checkpoint_names),
        signature=signature,
        optimization_cell_hash=optimization_cell_hash,
        checkpoint_cell_hash=checkpoint_cell_hash,
        fit_eligibility_policy=contract["fit_eligibility_policy"],
    )
    audit_fit_genealogy(outer, [record], forbidden_donors=forbidden_donors or ())
    matrix_np = data["counts"][:, selected].toarray().astype(np.float32)
    graph = None
    if family not in {"former", "encoder"}:
        graph = build_train_only_label_graph(
            matrix_np,
            data["y"],
            data["donor_ids"],
            train,
            data["registry"],
            allow_sparse_fallback=data.get("graph_sparse_fallback", False),
        )
    set_deterministic_seed(config.seed)
    device = torch.device(resolve_device(args.device))
    matrix = torch.as_tensor(matrix_np, device=device)
    del matrix_np
    y = torch.as_tensor(data["y"], device=device)
    donor = torch.as_tensor(data["donor_ids"], device=device)
    anchor = torch.as_tensor(data["anchor"], device=device)
    candidate = torch.as_tensor(data["candidates"], device=device)
    anchor_weight = torch.as_tensor(
        data.get("anchor_weight", np.ones(len(data["y"]), dtype=np.float32)),
        device=device, dtype=torch.float32,
    )
    if family == "former":
        model = PureCvaeIdentityModel(
            len(selected),
            config,
            classes=data["registry"].classes,
            parent_by_class=dict(
                zip(data["registry"].classes, data["registry"].parent_by_class)
            ),
        ).to(device)
    elif family == "encoder":
        model = SupervisedEncoder(
            len(selected), len(data["registry"].classes), config
        ).to(device)
    else:
        model = GeneralizedCvaeModel(len(selected), data["registry"], graph, config).to(
            device
        )
    optimizer = build_optimizer(model, config, family)
    optimizer_donors = sorted(set(data["donor_ids"][train]))
    optimizer_map = {donor: i for i, donor in enumerate(optimizer_donors)}
    groups = np.zeros(len(data["y"]), dtype=np.int64)
    groups[train] = (
        np.asarray([optimizer_map[d] for d in data["donor_ids"][train]])
        * len(data["registry"].classes)
        + data["y"][train]
    )
    group_counts = np.bincount(
        groups[train], minlength=len(optimizer_donors) * len(data["registry"].classes)
    )
    exponent = {"natural_sampling": 0.0, "balanced_sampling": 1.0}.get(family, 0.5)
    # group-size floor of 12 is fixed here (``min_group_size`` / --min-group-size does not reach the sampler)
    weight = 1 / np.maximum(group_counts[groups[train]], 12) ** exponent
    fit_rows = train
    if len(unlabeled_rows):
        # labeled cells keep their donor-class balance and their total share; unlabeled cells are drawn uniformly
        weight = np.concatenate([weight * len(train) / weight.sum(), np.ones(len(unlabeled_rows))])
        fit_rows = np.concatenate([train, unlabeled_rows])
    sampler = torch.as_tensor(weight, device=device, dtype=torch.float32)
    train_tensor = torch.as_tensor(fit_rows, device=device)
    supported_np = np.zeros(len(groups), bool)
    supported_np[train] = group_counts[groups[train]] >= 12
    gt = torch.as_tensor(groups, device=device)
    supported = torch.as_tensor(supported_np, device=device)
    dro = (
        GroupDroWeights(len(group_counts), eta=0.05, smoothing=0.05, device=device)
        if family == "former"
        else None
    )
    # host copies of the per-cell values the loss functions select cells by, so that no batch waits for the GPU
    anchor_host = np.asarray(data["anchor"], dtype=bool)
    best = -float("inf")
    states = []
    history = []
    stale = 0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        draw = train_tensor[torch.multinomial(sampler, len(fit_rows), replacement=True)]
        drawn = draw.cpu().numpy()  # the epoch's rows on the host (one read-back per epoch)
        losses = []
        try:
            for start in range(0, len(draw), args.batch_size):
                batch = draw[start : start + args.batch_size]
                rows = drawn[start : start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                if family == "former":
                    loss, _ = pure_cvae_loss(
                        model,
                        matrix[batch],
                        y[batch],
                        anchor[batch],
                        gt[batch],
                        supported[batch],
                        dro,
                        epoch=epoch,
                        anchor_weight=anchor_weight[batch],
                        host=dict(labels=data["y"][rows], anchor=anchor_host[rows], groups=groups[rows],
                                  supported=supported_np[rows]),
                    )
                elif family == "encoder":
                    # unweighted: the encoder member (mlp_plain) ignores anchor_weight, which only the CVAE losses read
                    loss = torch.nn.functional.cross_entropy(
                        model(matrix[batch])["class_logits"], y[batch]
                    )
                else:
                    loss = generalized_cvae_loss(
                        model,
                        matrix[batch],
                        y[batch],
                        anchor[batch],
                        candidate[batch],
                        donor[batch],
                        None,
                        epoch=epoch,
                        anchor_weight=anchor_weight[batch],
                        host=dict(anchor=anchor_host[rows]),
                    ).total
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                losses.append(loss.detach())
        except Exception:
            # report an earlier nonfinite loss, not the error it caused
            if _any_nonfinite(losses):
                raise ValueError(f"Nonfinite training loss in {folder}, epoch {epoch}.")
            raise
        # the batch losses are read and checked once per epoch; reading them per batch would make the GPU wait
        losses = torch.stack(losses).tolist()
        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite training loss in {folder}, epoch {epoch}.")
        probability, _ = predict(model, matrix, validation, args.batch_size)
        score = selection_score(
            probability, data["y"][validation], data["donors"][validation]
        )
        history.append(
            dict(epoch=epoch + 1, loss=float(np.mean(losses)), checkpoint_score=score)
        )
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        states = sorted(states + [(score, state)], key=lambda x: x[0], reverse=True)[:3]
        if score > best + 1e-4:
            best = score
            best_state = state
            stale = 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    choice = "best_checkpoint"
    if family not in {"former", "encoder"} and config.use_top_checkpoint_average and len(states) > 1:
        averaged = average_state_dicts([s for _, s in states])
        model.load_state_dict(averaged)
        p, _ = predict(model, matrix, validation, args.batch_size)
        if (
            selection_score(p, data["y"][validation], data["donors"][validation])
            >= best
        ):
            best_state = averaged
            choice = "top_checkpoint_average"
        else:
            model.load_state_dict(best_state)
    probability, latent = predict(model, matrix, evaluate, args.batch_size)
    payload = dict(
        state_dict=best_state,
        family=family,
        config=dataclasses.asdict(config),
        genes=data["genes"][selected].tolist(),
        gene_positions=selected,
        registry=data["registry"].payload(),
        graph=graph,
        fit_record=record,
        signature=signature,
    )
    torch.save(payload, folder / "checkpoint.pt")
    reloaded = torch.load(
        folder / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(reloaded["state_dict"])
    parity, _ = predict(
        model, matrix, evaluate[: min(256, len(evaluate))], args.batch_size
    )
    maximum = float(np.abs(parity - probability[: len(parity)]).max())
    if maximum > 1e-5:
        raise ValueError(f"Reload mismatch {maximum}.")
    np.savez_compressed(
        folder / "predictions.npz",
        probability=probability,
        latent=latent,
        rows=evaluate,
    )
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    write_json(folder / "gene_panel.json", panel)
    receipt = dict(
        signature=signature,
        fit_record=record,
        checkpoint_sha256=digest(folder / "checkpoint.pt"),
        reload_max_abs_difference=maximum,
        epochs=len(history),
        checkpoint_choice=choice,
        elapsed_seconds=time.time() - started,
        n_parameters=sum(p.numel() for p in model.parameters()),
        n_genes=len(selected),
        optimization_cells=len(train),
        checkpoint_cells=len(validation),
        **({"unlabeled_optimization_cells": int(len(unlabeled_rows))} if len(unlabeled_rows) else {}),
    )
    write_json(folder / "complete.json", receipt)
    log(
        "member_complete",
        outer=outer,
        family=family,
        fit=folder.name,
        seconds=round(receipt["elapsed_seconds"], 2),
        epochs=len(history),
    )
    del model, matrix, y, donor, anchor, candidate, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(probability=probability, latent=latent, rows=evaluate, receipt=receipt)
