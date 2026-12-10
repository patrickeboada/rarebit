"""Regularized MLP members, trained into a finished rarebit train run (rarebit members).

Four recipes of one network (two 256-wide LayerNorm/SiLU blocks on log1p counts per 10,000; dropout 0.3, AdamW with
learning rate 1e-3 and weight decay 0.1, batch 512, up to 60 epochs, patience 10, count augmentation, sampling weight
1/sqrt(n) per donor-by-class group of n cells, n at least 12), five seeds each. The names used in the docs are in
brackets:

- e7 (mlp_smooth): label smoothing 0.1.
- e8 (mlp): no label smoothing; the checkpoint cannot come from the first four epochs.
- gate (mlp_gate_smooth): e7 with a learned gene gate on the input, and 0.05 times the mean gate added to the loss.
- e8gate (mlp_gate): e8 with the gate.

Each fit uses the run's donor roles and the gene panel of the run's encoder member, so it sees the same cells
and genes as the run's own members (load_fit checks the cells against the encoder fit's record). Members are written
into the run (one folder per fold, family, seed and fit), where rarebit library pools them with former and raw
(DEFAULT_POOL), or into a separate folder passed to rarebit library with --members.

Each fit's record notes its seeds, device and CPU thread count; check_finished says which finished fits a resume
accepts.

Each final fit also saves weights.pt (tensors only) and weights.json; the reloaded network must reproduce the
fit's probabilities exactly. recover_weights adds weights to finished fits by exact refitting.

The network, the training loop (Trainer), predict, the fold and fit iteration (outer_folds, load_fit) and the
records are shared with the development arms in member_variants.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rarebit.devices import AUTO, resolve_device
from rarebit.errors import InputError, MismatchError
from rarebit.logs import LOGGER
from rarebit.provenance import stable_hash
from rarebit.stacked_cvae.datasets import check_fold_names, fold_fit_eligible, load_run_data
from rarebit.stacked_cvae.splits import indices
from rarebit.stacked_cvae.training import selection_score

SEEDS = (2718, 16180, 31415, 27182, 14142)
BASE = dict(dropout=0.3, wd=0.1, batch=512, epochs=60, patience=10, exponent=0.5)
RECIPES = {
    "e7": dict(BASE, ls=0.1, min_epochs=1, gate=False),
    "e8": dict(BASE, ls=0.0, min_epochs=5, gate=False),
    "gate": dict(BASE, ls=0.1, min_epochs=1, gate=True),
    "e8gate": dict(BASE, ls=0.0, min_epochs=5, gate=True),
}
MLP_FAMILIES = tuple(RECIPES)
DEFAULT_POOL = ("former", "raw") + MLP_FAMILIES
MARKER = "mlp_members_complete.json"
GATE_HIDDEN, GATE_L1 = 64, 0.05
WEIGHTS, WEIGHTS_META = "weights.pt", "weights.json"
WEIGHT_MODES = ("final", "none")
RECOVERY = "weights_recovery.json"
RELOAD_ROWS = 256
PREDICT_BATCH = 8192  # cells per forward pass when predicting


def lognorm(counts):
    return torch.log1p(counts / counts.sum(1, keepdim=True).clamp_min(1) * 1e4)


class GatedMLP(torch.nn.Module):
    """LayerNorm/SiLU hidden blocks on the log-normalized input (two of width 256 for the members); gate=True adds a
    learned gene gate. n_extra more inputs join the gated genes at the first block (member_variants)."""

    def __init__(self, n_genes: int, k: int, dropout: float, gate: bool, *, width: int = 256, blocks: int = 2,
                 n_extra: int = 0):
        super().__init__()
        self.gate = None
        if gate:
            self.gate = torch.nn.Sequential(torch.nn.Linear(n_genes, GATE_HIDDEN), torch.nn.SiLU(),
                                            torch.nn.Linear(GATE_HIDDEN, n_genes))
            torch.nn.init.constant_(self.gate[2].bias, 2.0)
        layers, d = [], n_genes + n_extra
        for _ in range(blocks):
            layers += [torch.nn.Linear(d, width), torch.nn.LayerNorm(width), torch.nn.SiLU(), torch.nn.Dropout(dropout)]
            d = width
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(width, k)

    def gated(self, x):
        """The gated input and the gate's values (x itself and None without a gate)."""
        g = torch.sigmoid(self.gate(x)) if self.gate is not None else None
        return (x * g if g is not None else x), g

    def forward(self, counts, return_gate=False):
        x, g = self.gated(lognorm(counts))
        out = self.head(self.body(x))
        return (out, g) if return_gate else out


def augment(x):
    keep = torch.empty(len(x), 1, device=x.device).uniform_(0.5, 1.0).expand_as(x)
    x = torch.distributions.Binomial(total_count=x, probs=keep).sample()
    return x * (torch.rand_like(x) > 0.1)


@torch.no_grad()
def predict(model, X, rows, chunk=PREDICT_BATCH, probability=None):
    """Class probabilities of rows, chunk cells per forward pass. probability(b), when given, replaces the network's
    softmax for the cells b (member_variants)."""
    model.eval()
    rows = torch.as_tensor(rows, device=X.device)
    prob = probability or (lambda b: F.softmax(model(X[b]), 1))
    return np.concatenate([prob(rows[i:i + chunk]).cpu().numpy() for i in range(0, len(rows), chunk)])


class Trainer:
    """A member recipe's training: fit (one seed) returns the network at its best eligible checkpoint and that epoch.

    member_variants.VariantTrainer overrides the hooks for its arms: network; start (once the network is built,
    before the optimizer); inputs (extra network inputs for the training batch b, made before b is augmented; may
    set the learning rate for optimizer step number step); augment (the training batch's counts); stepped (after
    each optimizer step); scored (the network a checkpoint scores and keeps); predict (the checkpoint cells'
    probabilities). With early_stop False, no checkpoint is scored: fit trains every epoch of the recipe and keeps
    the last epoch's network.
    """

    lr = 1e-3  # AdamW learning rate
    gate_l1 = GATE_L1  # weight of the mean gate value in the loss
    early_stop = True  # pick the checkpoint on the checkpoint donors (False: the last epoch, arms Z5 and Z8)

    def __init__(self, recipe):
        self.recipe = recipe

    def network(self, n_genes, k):
        return GatedMLP(n_genes, k, self.recipe["dropout"], self.recipe["gate"])

    def start(self, model, X, train):
        pass

    def augment(self, x):
        return augment(x)

    def inputs(self, model, X, b, opt, step):
        return {}

    def stepped(self, model):
        pass

    def scored(self, model, step):
        return model

    def predict(self, model, X, rows, seed):
        return predict(model, X, rows)

    def fit(self, X, y, donor_codes, donors, train, ckpt, k, seed):
        recipe = self.recipe
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = X.device
        model = self.network(X.shape[1], k).to(dev)
        self.start(model, X, train)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=recipe["wd"])
        groups = donor_codes[train] * k + y[train]
        counts = np.bincount(groups)
        w = torch.as_tensor(1 / np.maximum(counts[groups], 12) ** recipe["exponent"], device=dev, dtype=torch.float32)
        tr = torch.as_tensor(train, device=dev)
        yt = torch.as_tensor(y, device=dev)
        best, best_state, best_epoch, stale, step = -np.inf, None, 0, 0, 0
        for epoch in range(recipe["epochs"]):
            model.train()
            draw = tr[torch.multinomial(w, len(train), replacement=True)]
            for s in range(0, len(draw), recipe["batch"]):
                b = draw[s:s + recipe["batch"]]
                extra = self.inputs(model, X, b, opt, step)
                out, g = model(self.augment(X[b]), return_gate=True, **extra)
                loss = F.cross_entropy(out, yt[b], label_smoothing=recipe["ls"])
                if g is not None:
                    loss = loss + self.gate_l1 * g.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                step += 1
                self.stepped(model)
            if epoch + 1 < recipe["min_epochs"] or not self.early_stop:
                continue
            scored = self.scored(model, step)
            score = selection_score(self.predict(scored, X, ckpt, seed), y[ckpt], donors[ckpt])
            if score > best + 1e-4:
                best, best_epoch, stale = score, epoch + 1, 0
                best_state = {n: v.detach().clone() for n, v in scored.state_dict().items()}
            else:
                stale += 1
                if stale >= recipe["patience"]:
                    break
        if not self.early_stop:  # no checkpoint selection: the network after the last epoch
            best_epoch = recipe["epochs"]
            best_state = {n: v.detach().clone() for n, v in self.scored(model, step).state_dict().items()}
        model.load_state_dict(best_state)
        return model, best_epoch


def load_weights(folder, device="cpu"):
    """The network saved in folder (weights.pt + weights.json), in eval mode, and its metadata."""
    folder = Path(folder)
    meta = json.loads((folder / WEIGHTS_META).read_text())
    recipe = meta["recipe"]
    with torch.random.fork_rng(devices=[]):
        model = GatedMLP(int(meta["n_genes"]), len(meta["classes"]), recipe["dropout"], recipe["gate"])
    model.load_state_dict(torch.load(folder / WEIGHTS, map_location="cpu", weights_only=True))
    return model.to(device).eval(), meta


def save_weights(model, folder, X, rows, *, family, seed, best_epoch, classes, genes):
    """Write weights.pt and weights.json next to folder/predictions.npz; check the reload.

    The reloaded network must give exactly the probabilities the fitted one gives on the fit's first
    RELOAD_ROWS rows, on the same device. The weights are written under a temporary name and take the name
    weights.pt only once the check passes; weights.json is written last, so a fit has weights only when
    weights.json matches its files (has_weights).
    """
    from rarebit.provenance import provenance, sha256

    folder = Path(folder)
    state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
    # saved under its own name in a temporary folder: torch names the archive inside the file after it
    staging = folder / ".weights_partial"
    staging.mkdir(exist_ok=True)
    partial = staging / WEIGHTS
    torch.save(state, partial)
    first = np.asarray(rows)[:RELOAD_ROWS]
    own = predict(model, X, first)
    recipe = RECIPES[family]
    with torch.random.fork_rng(devices=[]):  # building the network must not move the global random state
        again = GatedMLP(X.shape[1], len(classes), recipe["dropout"], recipe["gate"])
    again.load_state_dict(torch.load(partial, map_location="cpu", weights_only=True))
    reloaded = predict(again.to(X.device), X, first)
    if not np.array_equal(own, reloaded):
        shutil.rmtree(staging)
        raise ValueError(f"{folder}: reloaded weights differ from the fitted network "
                         f"({float(np.abs(own - reloaded).max()):.3g})")
    partial.replace(folder / WEIGHTS)
    staging.rmdir()
    meta = dict(schema="rarebit.mlp_weights.v1", family=family, recipe=recipe, seed=int(seed),
                best_epoch=int(best_epoch), classes=[str(c) for c in classes], genes=[str(g) for g in genes],
                n_genes=int(X.shape[1]), weights_sha256=sha256(folder / WEIGHTS),
                predictions_sha256=sha256(folder / "predictions.npz"),
                reload_check=dict(rows=int(len(first)), device=str(X.device), equal=True), provenance=provenance())
    text = folder / (WEIGHTS_META + ".partial")
    text.write_text(json.dumps(meta, indent=1) + "\n")
    text.replace(folder / WEIGHTS_META)
    return meta


def has_weights(folder):
    """Whether a final fit's folder holds its weights: a weights.json whose checksums match weights.pt and
    predictions.npz. A weights.pt alone (an interrupted save) or weights of other predictions do not count."""
    from rarebit.provenance import sha256

    folder = Path(folder)
    try:
        meta = json.loads((folder / WEIGHTS_META).read_text())
        return (meta["weights_sha256"] == sha256(folder / WEIGHTS)
                and meta["predictions_sha256"] == sha256(folder / "predictions.npz"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


# ------------------------------------------------------------------------------------- folds, fits and records
def check_families(families, known=MLP_FAMILIES):
    unknown = set(families) - set(known)
    if unknown:
        raise InputError(f"unknown member families {sorted(unknown)}; choose from {list(known)}")


def whole_seeds(seeds):
    """The member seeds as Python ints (numpy integers too), as the records and folder names use them."""
    try:
        return [int(s) for s in seeds]
    except (TypeError, ValueError):
        raise InputError(f"seeds must be whole numbers, not {seeds!r}") from None


def runtime(device):
    """The device (a torch device) and the CPU thread count of the fits, as their records and markers note them."""
    return dict(device=str(device), torch_threads=int(torch.get_num_threads()))


def run_cells(contract, run, training_condition=None):
    """The data as the run's own members were fitted (the run's withheld class, training condition and fold
    exclusions), the donors as strings and their codes."""
    data = load_run_data(contract, run, training_condition=training_condition)
    donors = data["donors"].astype(str)
    return data, donors, pd.Categorical(donors).codes.astype(np.int64)


def outer_folds(run, folds=None, *, trained=True):
    """(role, fits) for each outer fold of the run, or for those in folds (names of the run's folds); fits are (name,
    optimize, checkpoint, assess), the inner fits first and final last (assess None: every cell is predicted).
    trained=True leaves out the folds the run has not trained (unfinished, or not in a --smoke run)."""
    run = Path(run)
    roles = json.loads((run / "donor_roles.json").read_text())["outer_folds"]
    check_fold_names(folds, roles, run)
    for role in roles:
        if folds is not None and role["outer"] not in set(folds):
            continue
        fits = [(i["fold"], i["optimize"], i["checkpoint"], i["assess"]) for i in role["inner"]]
        fits.append(("final", role["final_optimize"], role["final_checkpoint"], None))
        encoder = run / role["outer"] / "encoder" / "seed_2718"
        if trained and not all((encoder / name / "checkpoint.pt").exists() for name, *_ in fits):
            continue
        yield role, fits


@dataclass
class MemberFit:
    """One fit of one outer fold, as the run's own members saw it (load_fit)."""

    outer: str
    name: str  # inner_0, inner_1, inner_2 or final
    panel: np.ndarray  # gene positions of the run's encoder fit
    train: np.ndarray  # rows fitted: the fold's fit-eligible cells of the optimize donors
    ckpt: np.ndarray  # rows scored for the checkpoint: the fold's fit-eligible cells of the checkpoint donors
    rows: np.ndarray  # rows predicted: the cells of the assessed donors, every cell for final
    X: torch.Tensor  # counts of every cell on the panel, float32 on the device

    def record(self, family, seeds, best_epochs, seconds):
        return dict(outer=self.outer, fit=self.name, family=family, n_genes=int(len(self.panel)),
                    n_train=int(len(self.train)), n_checkpoint=int(len(self.ckpt)), n_rows=int(len(self.rows)),
                    seeds=list(seeds), best_epochs=best_epochs, seconds=round(seconds, 1))


def load_fit(data, run, outer, spec, device):
    """The fit spec = (name, optimize, checkpoint, assess) of one outer fold of the run, with its counts on device.

    The cells fitted and scored must be the ones the run's own encoder fit used (check_cells).
    """
    name, optimize, checkpoint, assess = spec
    folder = Path(run) / outer / "encoder" / "seed_2718" / name
    ck = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
    panel = np.asarray(ck["gene_positions"])
    elig = fold_fit_eligible(data, outer)

    def among(names):
        r = indices(data, names)
        return r[elig[r]]

    train, ckpt = among(optimize), among(checkpoint)
    check_cells(data, folder, ck, train, ckpt)
    rows = np.arange(len(data["y"])) if assess is None else indices(data, assess)
    X = torch.as_tensor(data["counts"][:, panel].toarray(), device=device, dtype=torch.float32)
    return MemberFit(outer, name, panel, train, ckpt, rows, X)


def check_cells(data, folder, checkpoint, train, ckpt):
    """Refuse member cells that differ from those of the run's encoder fit in folder.

    The fit record (complete.json, else the one saved in checkpoint) holds the hashes of the optimization and
    checkpoint cells, made as stacked_cvae.training.fit_member makes them. They differ when the run's
    --fold-exclusions file or dataset changed since training, or with another --training-condition than the run's.
    A record without the hashes is not checked.
    """
    complete = Path(folder) / "complete.json"
    record = (json.loads(complete.read_text()).get("fit_record") if complete.exists()
              else checkpoint.get("fit_record")) or {}
    differ = [what for what, rows in (("optimization", train), ("checkpoint", ckpt))
              if record.get(f"{what}_cell_hash") not in (None, stable_hash(data["cells"][rows].tolist()))]
    if differ:
        raise MismatchError(f"{folder}: the members would fit other {' and '.join(differ)} cells than this fit of the "
                            "run; the run's --fold-exclusions file or dataset changed since training, or "
                            "--training-condition differs from the run's")


def done_path(out, outer, family, name):
    """The record of a family's fit; it is written last, so it marks the fit as finished."""
    return Path(out) / outer / family / "complete" / f"{name}.json"


def write_record(out, record):
    """Write a fit's record (it names its outer fold, fit and family) to its done_path under out."""
    path = done_path(out, record["outer"], record["family"], record["fit"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def save_predictions(folder, probability, rows):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "predictions.npz", probability=probability.astype(np.float32), rows=rows)


def mark_complete(out, outer, fits, families, seeds, *, trained=True, **extra):
    """Write out/<outer>/MARKER once every family has finished every fit of the fold. A fold that trained no fit in
    this call (trained False) keeps the marker it has, which notes the device and threads of its fits."""
    marker = Path(out) / outer / MARKER
    if not trained and marker.exists():
        return
    if all(done_path(out, outer, f, name).exists() for f in families for name, *_ in fits):
        marker.write_text(json.dumps(dict(families=list(families), seeds=list(seeds), **extra)))


def _trained_by(arm):
    return "the default members (or arm B0)" if arm is None else f"arm {arm}"


def any_pending(out, roles, families):
    """Whether a fit of the requested folds (roles, as outer_folds gives them) and families has no record in out."""
    return any(not done_path(out, role["outer"], f, name).exists()
               for role, fits in roles for name, *_ in fits for f in families)


def check_finished(out, roles, families, seeds, device, *, arm=None, weights=None, pending=None):
    """Refuse to resume into out when its finished fits do not match the request; nothing is written.

    Every finished fit in out must come from the same arm (None: the default members), and every finished fit of the
    requested folds (roles, as outer_folds gives them), fits and families must have the same seeds. When a fit is
    left to train (pending; by default, whether one of the requested fits has no record in out), every finished fit
    in out must also come from device and from the current CPU thread count (records without them
    are not checked), and with weights="final" every requested finished final fit must have its weights
    (has_weights). When nothing is left to train, nothing new can mix with the finished fits: final fits without
    weights are only logged.
    """
    out = Path(out)
    if pending is None:
        pending = any_pending(out, roles, families)
    threads = torch.get_num_threads()
    unweighted = []  # finished final fits without weights, when nothing is left to train
    for path in sorted(out.glob("*/*/complete/*.json")):
        rec = json.loads(path.read_text())
        where, name, had = path.parent.parent, rec.get("fit", path.stem), rec.get("device")
        if rec.get("arm") != arm:
            raise MismatchError(f"{where}: the {name} fit was trained by {_trained_by(rec.get('arm'))}, not "
                                f"{_trained_by(arm)}; use another output folder")
        if not pending:
            continue
        if had is not None and had != device:
            raise MismatchError(f"{where}: the {name} fit was trained on {had}, not {device}; resume with --device "
                                f"{had}, or use another output folder")
        if rec.get("torch_threads") not in (None, threads):
            raise MismatchError(f"{where}: the {name} fit was trained with {rec['torch_threads']} CPU threads, not "
                                f"{threads}; resume with RAREBIT_TORCH_THREADS={rec['torch_threads']}, or use another "
                                "output folder")
    for role, fits in roles:
        for name, *_ in fits:
            for f in families:
                done = done_path(out, role["outer"], f, name)
                if not done.exists():
                    continue
                rec, where = json.loads(done.read_text()), out / role["outer"] / f
                # a finished fit counts only for the seeds it was trained with (the library averages every seed)
                had = [int(s) for s in rec.get("seeds", [])]
                if had != list(seeds):
                    raise MismatchError(f"{where}: the {name} fit was trained with seeds {had}, not {list(seeds)}; "
                                        "use the same seeds or another output folder")
                if weights == "final" and name == "final":
                    missing = [s for s in had if not has_weights(where / f"seed_{s}" / name)]
                    if missing and pending:
                        raise MismatchError(f"{where}: the final fit has no weights for seeds {missing}; add them with "
                                            "rarebit members --recover-weights, or train predictions only with "
                                            "--weights none")
                    unweighted += [f"{role['outer']}/{f}/seed_{s}" for s in missing]
    if unweighted:
        LOGGER.warning(f"{out}: {len(unweighted)} final fits have no weights, e.g. {unweighted[:5]}; rarebit export "
                       "needs them: add them with rarebit members --recover-weights")


def train_members(contract, run_dir, output_dir=None, *, families: Sequence[str] = MLP_FAMILIES, device=AUTO,
                  seeds: Sequence[int] = SEEDS, folds: Sequence[str] | None = None, log=LOGGER.info,
                  training_condition: str | None = None, weights: str = "final"):
    """Train the MLP members for every trained outer fold of a run; resumable (finished fits are skipped).

    contract must be the dataset contract the run was trained with, and folds (default: all) names of its folds.
    output_dir defaults to the run itself. training_condition defaults to the run's own
    (rarebit train --training-condition): only cells of that condition are fitted. weights="final" (the
    default) saves each final fit's weights (save_weights); "none" saves predictions only. device None means
    auto. A resume refuses finished fits of other seeds or of an arm; with fits left to train, it also refuses
    finished fits from another device or CPU thread count, and with weights="final" finished final fits without
    weights (check_finished).
    """
    check_families(families)
    if weights not in WEIGHT_MODES:
        raise InputError(f"weights must be one of {WEIGHT_MODES}")
    seeds = whole_seeds(seeds)
    run = Path(run_dir)
    out = run if output_dir is None else Path(output_dir)
    dev = torch.device(resolve_device(device))
    roles = list(outer_folds(run, folds))
    check_finished(out, roles, families, seeds, str(dev), weights=weights)
    # loaded first: a run trained with another dataset contract is refused before anything is written
    data, donors, codes = run_cells(contract, run, training_condition)
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != run.resolve():
        shutil.copyfile(run / "donor_roles.json", out / "donor_roles.json")
    classes = list(data["registry"].classes)
    for role, fits in roles:
        outer, trained = role["outer"], False
        for spec in fits:
            name = spec[0]
            pending = [f for f in families if not done_path(out, outer, f, name).exists()]
            if not pending:
                continue
            trained = True
            m = load_fit(data, run, outer, spec, dev)
            for fam in pending:
                t0, epochs, trainer = time.time(), [], Trainer(RECIPES[fam])
                for seed in seeds:
                    model, e = trainer.fit(m.X, data["y"], codes, donors, m.train, m.ckpt, len(classes), seed)
                    folder = out / outer / fam / f"seed_{seed}" / name
                    save_predictions(folder, predict(model, m.X, m.rows), m.rows)
                    if name == "final" and weights == "final":
                        save_weights(model, folder, m.X, m.rows, family=fam, seed=seed, best_epoch=e, classes=classes,
                                     genes=np.asarray(data["genes"])[m.panel])
                    epochs.append(e)
                write_record(out, dict(m.record(fam, seeds, epochs, time.time() - t0), **runtime(dev)))
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        mark_complete(out, outer, fits, families, seeds, trained=trained, **runtime(dev))
        log(json.dumps(dict(outer=outer, families=list(families), t=time.strftime("%H:%M:%S"))))


def recover_weights(contract, run_dir, output_dir=None, *, families: Sequence[str] = MLP_FAMILIES, device=None,
                    folds: Sequence[str] | None = None, log=LOGGER.info, training_condition: str | None = None):
    """Add weights to final fits that finished without them (rarebit members --recover-weights).

    A fit has weights when has_weights says so. Any other final fit (also one with a stray weights.pt) is refitted
    with the cells, panel and seed train_members used, in the order it used them; the weights are written only
    when the refit's probabilities equal the stored predictions.npz exactly on every row (and the rows are the
    same). Every refit is recorded in <output_dir>/weights_recovery.json; a fit that differs gets no weights.
    Exact refits need the device, GPU type and software the members were trained with: with device None (the
    default) each fit is refitted on the device it was trained on (fit_device); a device given is used for every fit.
    Each refit also uses the CPU thread count its record notes (records of older code: the current one), which the
    report records too.
    """
    check_families(families)
    run = Path(run_dir)
    out = run if output_dir is None else Path(output_dir)
    data, donors, codes = run_cells(contract, run, training_condition)
    classes = list(data["registry"].classes)
    given = None if device is None else torch.device(resolve_device(device))
    report_path = out / RECOVERY
    report = json.loads(report_path.read_text()) if report_path.exists() else dict(schema="rarebit.weights_recovery.v1",
                                                                                   fits=[])
    for role, fits in outer_folds(run, folds, trained=False):  # a refit reads only the final fit's checkpoint
        outer = role["outer"]
        pending = {}  # per device: (family, seed, stored best epoch, recorded thread count) of each fit to refit there
        for fam in families:
            complete = done_path(out, outer, fam, "final")
            if not complete.exists():
                continue
            rec = json.loads(complete.read_text())
            for seed, stored_epoch in zip(rec["seeds"], rec["best_epochs"]):
                folder = out / outer / fam / f"seed_{seed}" / "final"
                if not has_weights(folder):
                    on = given if given is not None else fit_device(rec, folder)
                    pending.setdefault(str(on), []).append((fam, seed, stored_epoch, rec.get("torch_threads")))
        for on, missing in pending.items():
            dev = torch.device(on)
            m = load_fit(data, run, outer, fits[-1], dev)
            for fam, seed, stored_epoch, threads in missing:
                t0 = time.time()
                folder = out / outer / fam / f"seed_{seed}" / "final"
                current = torch.get_num_threads()
                threads = current if threads is None else int(threads)
                torch.set_num_threads(threads)  # the fit's own count for the refit, then the current one again
                try:
                    model, e = Trainer(RECIPES[fam]).fit(m.X, data["y"], codes, donors, m.train, m.ckpt, len(classes),
                                                         seed)
                    prob = predict(model, m.X, m.rows).astype(np.float32)
                finally:
                    torch.set_num_threads(current)
                z = np.load(folder / "predictions.npz")
                same_rows = bool(np.array_equal(z["rows"], m.rows))
                equal = same_rows and bool(np.array_equal(prob, z["probability"]))
                diff = float(np.abs(prob - z["probability"]).max()) if same_rows else None
                entry = dict(outer=outer, family=fam, seed=int(seed), equal=equal, same_rows=same_rows,
                             max_abs_difference=diff, best_epoch=int(e), stored_best_epoch=int(stored_epoch),
                             seconds=round(time.time() - t0, 1), device=str(dev), torch_threads=threads)
                if equal:
                    save_weights(model, folder, m.X, m.rows, family=fam, seed=seed, best_epoch=e, classes=classes,
                                 genes=np.asarray(data["genes"])[m.panel])
                report["fits"] = [r for r in report["fits"]
                                  if (r["outer"], r["family"], r["seed"]) != (outer, fam, int(seed))]
                report["fits"].append(entry)
                report_path.write_text(json.dumps(report, indent=1) + "\n")
                log(json.dumps(entry))
                del model
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return report


def fit_device(record, folder):
    """The device a final fit was trained on (record: its complete/final.json): the record's, else the device of
    its weights.json reload check, else auto."""
    name = record.get("device")
    if name is None:
        try:
            name = json.loads((Path(folder) / WEIGHTS_META).read_text())["reload_check"]["device"]
        except (OSError, ValueError, KeyError, TypeError):
            return torch.device(resolve_device(AUTO))
    try:
        return torch.device(resolve_device(name))
    except InputError as error:
        raise InputError(f"{folder}: trained on {name}, which is not usable here ({error}). Exact refits need that "
                         "device; pass --device to refit on another one (such refits rarely equal the stored "
                         "predictions)") from None
