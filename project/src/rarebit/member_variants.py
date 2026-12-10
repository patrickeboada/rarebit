"""Opt-in variants of the MLP members (rarebit members --arm NAME); development code, not defaults.

Each arm changes one thing about the members of rarebit.mlp_members. With arm B0 (every option off) the
trainer reproduces mlp_members.train_members file for file. A sample is a donor, or a donor in one condition.

- S1, sample centering: each cell's log-normalized expression is shifted by its sample's mean, then by the mean over
  the training samples.
- S2: a per-sample offset at prediction only, with B0's models (sample_offsets).
- M1 and M2: masked-gene pretraining on the training and checkpoint donors' cells (M1), plus the cells being
  predicted (M2).
- T1: attention across a sample's cells between the two hidden blocks.
- X1: a gene-token transformer member (family gtx), three seeds.
- K1: gate penalty 0.5. K2: a hard gate keeping the 200 genes with the largest gate values.
- A1: width 512. A2: depth 4 with residual connections.
- O1: a moving average of the weights. O2: warm-up and a cosine learning-rate schedule.
- R1 and R2: B0's trained members with the final layer rebalanced, either retrained alone on balanced draws (R1,
  retrain_head) or given unit-length class weights and no bias (R2, normalized_head).
- G1, generative features: each cell's latent mean and log reconstruction residual from the run's own former and
  raw fits, added to the input after the gene gate (generative_features).
- Z1 to Z8, knockouts of the recipe (which part keeps the members accurate under wrong training labels): Z1 no count
  augmentation; Z2 dropout 0; Z3 weight decay 0; Z4 label smoothing 0 (e7 and gate, the families that have it); Z5
  no early stopping (every epoch, the last epoch's network); Z6 unbalanced sampling (exponent 0); Z7 fully balanced
  sampling (exponent 1); Z8 Z1 to Z5 together, in all four families.

S1, M1, M2 and T1 also use cells without their labels. On the fit's own side (M1 and M2: the training and checkpoint
donors' cells; S1 and T1: the samples of the training and checkpoint cells) they never use a cell of the run's withheld
class or outside its training condition (unsupervised_cells, context_cells). The cells a fit only predicts are used as
they come: M2's added rows, and the means and context of their samples in S1 and T1.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rarebit import mlp_members
from rarebit.devices import AUTO, resolve_device
from rarebit.errors import InputError, MismatchError
from rarebit.logs import LOGGER
from rarebit.mlp_members import (BASE, GATE_L1, MLP_FAMILIES, PREDICT_BATCH, RECIPES, SEEDS, GatedMLP, Trainer,
                                 any_pending, augment, check_families, check_finished, done_path, load_fit, lognorm,
                                 mark_complete, outer_folds, run_cells, runtime, save_predictions, whole_seeds,
                                 write_record)
from rarebit.stacked_cvae.splits import indices

GTX = "gtx"
GTX_RECIPE = dict(BASE, ls=0.1, min_epochs=1, gate=False)
GTX_CHUNK = 1024  # cells per forward pass of the gene-token member
CONTEXT_CELLS, CONTEXT_DRAWS, INDUCING = 64, 4, 16
OFFSET_CONFIDENCE, OFFSET_MIN_CALLS, OFFSET_MIN_TYPES = 0.8, 5, 3
PRETRAIN_EPOCHS, PRETRAIN_MASK = 20, 0.3
GEN_FAMILIES, GEN_SEED, GEN_EPS, GEN_SD_FLOOR = ("former", "raw"), 2718, 1e-6, 1e-6
REBALANCE_EPOCHS, REBALANCE_FLOOR, REBALANCE_SEED_OFFSET = 10, 3, 1_000_003


@dataclass(frozen=True)
class Arm:
    name: str = "B0"
    families: tuple = MLP_FAMILIES
    n_seeds: int = 5
    center: bool = False  # S1
    pretrain: str = ""  # M1 "inductive", M2 "transductive"
    context: bool = False  # T1
    gate_l1: float = GATE_L1  # K1
    gate_topk: int = 0  # K2
    width: int = 256  # A1
    residual: int = 0  # A2: residual blocks after the first hidden block
    ema: float = 0.0  # O1
    cosine: bool = False  # O2
    generative: bool = False  # G1
    # Z arms: recipe values in place of the family's (None keeps them), count augmentation and early stopping
    dropout: float | None = None  # Z2, Z8
    weight_decay: float | None = None  # Z3, Z8
    label_smoothing: float | None = None  # Z4, Z8
    exponent: float | None = None  # Z6, Z7: the sampler's exponent
    augment: bool = True  # Z1, Z8
    early_stop: bool = True  # Z5, Z8


# the recipe keys a Z arm's fields replace
RECIPE_OVERRIDES = {"dropout": "dropout", "weight_decay": "wd", "label_smoothing": "ls", "exponent": "exponent"}


def arm_recipe(recipe, arm):
    """The family's recipe with the arm's replacements (the same dict when the arm replaces nothing)."""
    changed = {key: getattr(arm, field) for field, key in RECIPE_OVERRIDES.items() if getattr(arm, field) is not None}
    return dict(recipe, **changed) if changed else recipe


ARMS = {
    "B0": Arm(),
    "S1": Arm("S1", center=True),
    "M1": Arm("M1", pretrain="inductive"),
    "M2": Arm("M2", pretrain="transductive"),
    "T1": Arm("T1", context=True),
    "X1": Arm("X1", families=(GTX,), n_seeds=3),
    "K1": Arm("K1", families=("gate", "e8gate"), gate_l1=0.5),
    "K2": Arm("K2", families=("gate", "e8gate"), gate_topk=200),
    "A1": Arm("A1", width=512),
    "A2": Arm("A2", residual=3),
    "O1": Arm("O1", ema=0.99),
    "O2": Arm("O2", cosine=True),
    "G1": Arm("G1", generative=True),
    "Z1": Arm("Z1", augment=False),
    "Z2": Arm("Z2", dropout=0.0),
    "Z3": Arm("Z3", weight_decay=0.0),
    "Z4": Arm("Z4", families=("e7", "gate"), label_smoothing=0.0),
    "Z5": Arm("Z5", early_stop=False),
    "Z6": Arm("Z6", exponent=0.0),
    "Z7": Arm("Z7", exponent=1.0),
    "Z8": Arm("Z8", augment=False, dropout=0.0, weight_decay=0.0, label_smoothing=0.0, early_stop=False),
}


# ------------------------------------------------------------------------------------------------------- networks
class SampleContext(torch.nn.Module):
    """Inducing vectors summarize a sample's context cells; each cell then attends to its sample's summaries."""

    def __init__(self, width: int, inducing: int = INDUCING, heads: int = 4):
        super().__init__()
        self.inducing = torch.nn.Parameter(torch.randn(inducing, width) * 0.02)
        self.pool = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1 = torch.nn.LayerNorm(width)
        self.ff = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.SiLU())
        self.norm2 = torch.nn.LayerNorm(width)
        self.attend = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm3 = torch.nn.LayerNorm(width)

    def summarize(self, hc):
        """Summarize each sample's context cells into one row per inducing vector."""
        q = self.inducing.unsqueeze(0).expand(len(hc), -1, -1)
        s = self.norm1(q + self.pool(q, hc, hc, need_weights=False)[0])
        return self.norm2(s + self.ff(s))

    def forward(self, h, summaries):
        """h (cells, width); summaries (cells, inducing, width), each cell's own sample."""
        a = self.attend(h.unsqueeze(1), summaries, summaries, need_weights=False)[0].squeeze(1)
        return self.norm3(h + a)


class VariantNet(GatedMLP):
    """mlp_members.GatedMLP plus the arm's options; with every option off, the same modules in the same order."""

    def __init__(self, n_genes: int, k: int, dropout: float, gate: bool, arm: Arm, n_extra: int = 0):
        # G1: the generative features join the genes at the first block; A2: one block, then the residual blocks
        super().__init__(n_genes, k, dropout, gate, width=arm.width, blocks=1 if arm.residual else 2,
                         n_extra=n_extra)
        self.topk = min(arm.gate_topk, n_genes)
        w = arm.width
        # option modules come after the default ones, so the default initialization draws are unchanged
        self.extra = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(w, w), torch.nn.LayerNorm(w), torch.nn.SiLU(),
                                torch.nn.Dropout(dropout)) for _ in range(arm.residual))
        self.ctx = SampleContext(w) if arm.context else None

    def first(self, counts, shift=None, gen=None):
        """Gated, log-normalized input through the first hidden block (the whole body without context)."""
        x = lognorm(counts)
        if shift is not None:
            x = x + shift
        x, g = self.gated(x)
        if g is not None and self.topk:
            x = x * torch.zeros_like(g).scatter_(1, g.topk(self.topk, dim=1).indices, 1.0)
        if gen is not None:
            x = torch.cat([x, gen], 1)
        return (self.body[:4](x) if self.ctx is not None else self.body(x)), g

    def rest(self, h, summaries=None):
        if self.ctx is not None:
            h = self.body[4:](self.ctx(h, summaries))
        for block in self.extra:
            h = h + block(h)
        return h

    def features(self, counts, shift=None, summaries=None, gen=None):
        h, g = self.first(counts, shift, gen)
        return self.rest(h, summaries), g

    def forward(self, counts, return_gate=False, shift=None, summaries=None, gen=None):
        h, g = self.features(counts, shift, summaries, gen)
        out = self.head(h)
        return (out, g) if return_gate else out


class GeneTokenNet(torch.nn.Module):
    """Self-attention over genes: a cell's highest expressed panel genes as tokens, class token read out."""

    def __init__(self, n_genes: int, k: int, width: int = 64, heads: int = 4, layers: int = 2, ff: int = 256,
                 dropout: float = 0.1, tokens: int = 256):
        super().__init__()
        self.tokens = min(tokens, n_genes)
        self.embed = torch.nn.Embedding(n_genes, width)
        self.value = torch.nn.Linear(1, width)
        self.cls = torch.nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = torch.nn.TransformerEncoderLayer(width, heads, ff, dropout, activation="gelu", batch_first=True,
                                                 norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(width)
        self.head = torch.nn.Linear(width, k)

    def forward(self, counts, return_gate=False, shift=None, summaries=None):
        x = lognorm(counts)
        val, idx = torch.sort(x, dim=1, descending=True, stable=True)  # ties go to the earlier panel gene
        val, idx = val[:, :self.tokens], idx[:, :self.tokens]
        tok = self.embed(idx) + self.value(val.unsqueeze(-1))
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        pad = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool, device=x.device), val <= 0], 1)
        out = self.head(self.norm(self.encoder(tok, src_key_padding_mask=pad)[:, 0]))
        return (out, None) if return_gate else out


# -------------------------------------------------------------------------------------------------------- helpers
def sample_codes(donors, condition):
    """One code per sample: the donor, or donor and condition when any donor has more than one condition."""
    donors, condition = np.asarray(donors, str), np.asarray(condition, str)
    multi = pd.DataFrame(dict(d=donors, c=condition)).groupby("d").c.nunique().max() > 1
    names = np.char.add(np.char.add(donors, "|"), condition) if multi else donors
    return pd.Categorical(names).codes.astype(np.int64)


def sample_means(U, samples, n_samples):
    """Per-sample mean of U (cells, genes); samples is a long tensor of sample codes."""
    total = torch.zeros(n_samples, U.shape[1], device=U.device, dtype=U.dtype).index_add_(0, samples, U)
    return total / torch.bincount(samples, minlength=n_samples).clamp_min(1).unsqueeze(1).to(U.dtype)


def centering_shift(U, samples, n_samples, train, keep=None):
    """S1: per-sample shift m_ref - m_s, with m_ref the mean of m_s over the samples of the training cells. m_s is the
    mean over the sample's cells, those in keep (a boolean tensor, context_cells) when given."""
    means = sample_means(U, samples, n_samples) if keep is None else sample_means(U[keep], samples[keep], n_samples)
    ref = means[torch.unique(samples[torch.as_tensor(train, device=U.device)])].mean(0)
    return ref.unsqueeze(0) - means


def sample_offsets(U, mean_prob, rows, y, train, samples, n_samples, k):
    """S2: per-sample offset delta_s (n_samples, genes) and the number of types behind it.

    For each type c with at least OFFSET_MIN_CALLS confident calls in the sample: the sample's mean U over those calls
    minus mu_c (the type's mean U over the training samples). delta_s is their mean weighted by the number of calls,
    or 0 with fewer than OFFSET_MIN_TYPES such types. A call is confident at probability OFFSET_CONFIDENCE or more.
    """
    dev, g = U.device, U.shape[1]
    train = torch.as_tensor(train, device=dev)
    rows = torch.as_tensor(rows, device=dev)

    def by_sample_type(cells, types):
        key = samples[cells] * k + types
        total = torch.zeros(n_samples * k, g, device=dev, dtype=U.dtype).index_add_(0, key, U[cells])
        count = torch.bincount(key, minlength=n_samples * k).to(U.dtype)
        return (total / count.clamp_min(1).unsqueeze(1)).view(n_samples, k, g), count.view(n_samples, k)

    mean_tr, n_tr = by_sample_type(train, torch.as_tensor(y, device=dev)[train])
    has = (n_tr > 0).to(U.dtype)
    mu = (mean_tr * has.unsqueeze(-1)).sum(0) / has.sum(0).clamp_min(1).unsqueeze(1)
    known = has.sum(0) > 0
    p = torch.as_tensor(mean_prob, device=dev)
    conf = p.max(1).values >= OFFSET_CONFIDENCE
    mean_q, n_q = by_sample_type(rows[conf], p.argmax(1)[conf])
    use = ((n_q >= OFFSET_MIN_CALLS) & known.unsqueeze(0)).to(U.dtype) * n_q
    delta = ((mean_q - mu.unsqueeze(0)) * use.unsqueeze(-1)).sum(1) / use.sum(1).clamp_min(1).unsqueeze(1)
    types = (use > 0).sum(1)
    delta[types < OFFSET_MIN_TYPES] = 0
    return delta, types


def unsupervised_cells(data, training_condition=None):
    """The cells a member may learn from without their labels: every cell (unlabeled and fold-excluded ones too)
    except those whose reference label is the run's withheld class and those outside the training condition
    (training_condition, else the data's own), as load_benchmark leaves them out of the unlabeled cells. Both
    settings come from data["fit_eligibility_policy"]."""
    policy = data.get("fit_eligibility_policy") or {}
    keep = np.ones(len(data["donors"]), bool)
    if policy.get("withheld_class") is not None:
        keep &= np.asarray(data["truth"], str) != str(policy["withheld_class"])
    condition = training_condition or policy.get("training_condition")
    if condition:
        keep &= np.asarray(data["condition"], str) == condition
    return keep


def context_cells(data, samples, train, ckpt):
    """The cells T1's context pools and S1's sample means use in one fit (None: every cell).

    In the samples of the fit's training and checkpoint cells, only unsupervised_cells; every cell of the other
    samples, whose cells are only predicted (their context or mean is taken as it comes, as for new cells)."""
    fitted = np.isin(samples, np.unique(samples[np.concatenate([train, ckpt])]))
    keep = unsupervised_cells(data) | ~fitted
    return None if keep.all() else keep


def pretrain_rows(data, optimize, checkpoint, rows, mode, training_condition=None):
    """M1: the training and checkpoint donors' cells among unsupervised_cells (training_condition defaults to the
    data's own). M2: those plus every cell among rows of a donor that is neither."""
    own = indices(data, list(optimize) + list(checkpoint))
    own = own[unsupervised_cells(data, training_condition)[own]]
    if mode == "transductive":
        rows = np.asarray(rows)
        other = rows[~np.isin(data["donors"][rows], list(optimize) + list(checkpoint))]
        own = np.union1d(own, other)
    return own


def pretrain(model, X, rows, epochs=PRETRAIN_EPOCHS, batch=512, mask=PRETRAIN_MASK, wd=0.1):
    """Masked-gene pretraining: predict the log-normalized values of masked genes from the hidden features."""
    dev = X.device
    decoder = torch.nn.Linear(model.head.in_features, X.shape[1]).to(dev)
    params = [p for n, p in model.named_parameters() if not n.startswith("head.")] + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=wd)
    rows = torch.as_tensor(rows, device=dev)
    model.train()
    for _ in range(epochs):
        for _ in range(math.ceil(len(rows) / batch)):
            c = augment(X[rows[torch.randint(len(rows), (batch,), device=dev)]])
            target = lognorm(c)
            m = torch.rand_like(c) < mask
            h, _ = model.features(c * (~m))
            loss = ((decoder(h) - target)[m] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()


def schedule(step, steps_per_epoch, epochs, base=1e-3, floor=1e-5, cosine=True):
    """Linear warm-up over the first epoch, then cosine decay to floor at the last epoch (or constant)."""
    if step < steps_per_epoch:
        return base * (step + 1) / steps_per_epoch
    if not cosine:
        return base
    frac = min((step - steps_per_epoch) / max(epochs * steps_per_epoch - steps_per_epoch, 1), 1.0)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * frac))


class Pools:
    """Cells of every sample, for drawing context cells (T1); only the cells in keep (context_cells) when given."""

    def __init__(self, samples: np.ndarray, device, keep: np.ndarray | None = None):
        if keep is None:
            order = np.argsort(samples, kind="stable")
            self.length = np.bincount(samples)
        else:
            cells = np.flatnonzero(keep)
            order = cells[np.argsort(samples[cells], kind="stable")]
            self.length = np.bincount(samples[cells], minlength=int(samples.max()) + 1)
        self.start = np.concatenate([[0], np.cumsum(self.length)[:-1]])
        self.cells = torch.as_tensor(order, device=device)
        self.length_t = torch.as_tensor(self.length, device=device)
        self.start_t = torch.as_tensor(self.start, device=device)

    def draw(self, samp, n=CONTEXT_CELLS):
        """Training: (len(samp), n) cells, uniform without replacement (with replacement in smaller samples)."""
        length = self.length_t[samp]
        with_rep = (torch.rand(len(samp), n, device=samp.device) * length.unsqueeze(1)).long()
        width = int(length.max())
        if width >= n:
            r = torch.rand(len(samp), width, device=samp.device)
            r = r.masked_fill(torch.arange(width, device=samp.device).unsqueeze(0) >= length.unsqueeze(1), -1.0)
            idx = torch.where((length >= n).unsqueeze(1), r.topk(n, dim=1).indices, with_rep)
        else:
            idx = with_rep
        return self.cells[self.start_t[samp].unsqueeze(1) + torch.minimum(idx, (length - 1).unsqueeze(1))]

    def fixed(self, sample: int, seed: int, draws=CONTEXT_DRAWS, n=CONTEXT_CELLS):
        """Prediction: draws context sets of one sample from a generator seeded by the member seed and the sample."""
        gen = torch.Generator().manual_seed(int(seed) * 1000003 + int(sample))
        length, out = int(self.length[sample]), []
        for _ in range(draws):
            idx = (torch.randperm(length, generator=gen)[:n] if length >= n
                   else torch.randint(length, (n,), generator=gen))
            out.append(self.start[sample] + idx)
        return self.cells[torch.stack(out).to(self.cells.device)]


def _summaries(model, X, cells, training):
    """Summaries of each sample's context cells: per sample, one row per inducing vector."""
    c = X[cells.reshape(-1)]
    h, _ = model.first(augment(c) if training else c)
    return model.ctx.summarize(h.view(cells.shape[0], cells.shape[1], -1))


def cvae_outputs(folder, data, rows, device):
    """Latent mean and reconstruction residual of rows from one stored CVAE fit (folder holds
    checkpoint.pt and complete.json), in evaluation mode without sampling, on the fit's own gene panel."""
    from rarebit.stacked_cvae.inference import predict_counts, restore_checkpoint

    folder = Path(folder)
    model, payload = restore_checkpoint(folder / "checkpoint.pt", device)
    out = predict_counts(model, data["counts"][np.asarray(rows)][:, payload["gene_positions"]], device=device)
    del model
    return out["latent"], out["reconstruction_residual"]


def generative_features(run, outer, fit_name, data, optimize, checkpoint, need, train, device):
    """G1: per-cell features from the run's former and raw fits of this same fit (seed GEN_SEED).

    For each family: the latent mean and log(reconstruction residual + GEN_EPS), standardized over train. The CVAE
    fit must have the member fit's donors (checked against its complete.json). No label is used. Returns a float32
    tensor (cells, features) and a record of the CVAE fits used.
    """
    need, train = np.asarray(need), np.asarray(train)
    if not (np.all(np.diff(need) > 0) and np.isin(train, need).all()):
        raise ValueError("need must be sorted and unique, and contain every training cell")
    blocks, used = [], []
    for family in GEN_FAMILIES:
        folder = Path(run) / outer / family / f"seed_{GEN_SEED}" / fit_name
        receipt = json.loads((folder / "complete.json").read_text())
        rec = receipt["fit_record"]
        if (sorted(rec["optimization_donors"]) != sorted(map(str, optimize))
                or sorted(rec["checkpoint_donors"]) != sorted(map(str, checkpoint))):
            raise MismatchError(f"{folder}: the CVAE fit's donors differ from the member fit's")
        latent, residual = cvae_outputs(folder, data, need, device)
        blocks += [latent, np.log(residual + GEN_EPS)[:, None]]
        used.append(dict(family=family, fit=str(folder), checkpoint_sha256=receipt.get("checkpoint_sha256"),
                         latent=int(latent.shape[1])))
    f = np.concatenate(blocks, 1).astype(np.float64)
    pos = np.searchsorted(need, train)
    mu, sd = f[pos].mean(0), np.maximum(f[pos].std(0), GEN_SD_FLOOR)
    full = np.zeros((len(data["y"]), f.shape[1]), dtype=np.float32)
    full[need] = ((f - mu) / sd).astype(np.float32)
    if not np.isfinite(full).all():
        raise ValueError("non-finite generative features")
    return torch.as_tensor(full, device=device), used


@torch.no_grad()
def predict(model, X, rows, *, shift=None, samples=None, pools=None, seed=0, chunk=PREDICT_BATCH, gen=None):
    """mlp_members.predict with the arm's inputs; with context, the mean over CONTEXT_DRAWS fixed context draws per
    sample."""

    def inputs(b):
        extra = {} if shift is None else dict(shift=shift[samples[b]])
        return extra if gen is None else dict(extra, gen=gen[b])

    if getattr(model, "ctx", None) is None:
        return mlp_members.predict(model, X, rows, chunk, lambda b: F.softmax(model(X[b], **inputs(b)), 1))
    model.eval()  # before the context summaries
    present = torch.unique(samples[torch.as_tensor(rows, device=X.device)])
    slot = torch.full((int(samples.max()) + 1,), -1, device=X.device, dtype=torch.long)
    slot[present] = torch.arange(len(present), device=X.device)
    sets = torch.stack([pools.fixed(int(s), seed) for s in present.tolist()])  # (samples, draws, context)
    summ = [_summaries(model, X, sets[:, d], False) for d in range(sets.shape[1])]

    def probability(b):
        h, _ = model.first(X[b], **inputs(b))
        return sum(F.softmax(model.head(model.rest(h, s[slot[samples[b]]])), 1) for s in summ) / len(summ)

    return mlp_members.predict(model, X, rows, chunk, probability)


class VariantTrainer(Trainer):
    """mlp_members.Trainer under an arm, for one family; the same steps when every option is off."""

    def __init__(self, recipe, arm, family, *, shift=None, samples=None, pools=None, pre_rows=None, gen=None):
        super().__init__(recipe)
        self.arm, self.gtx = arm, family == GTX
        self.shift, self.samples, self.pools, self.pre_rows, self.gen = shift, samples, pools, pre_rows, gen
        self.lr = 3e-4 if self.gtx else 1e-3
        self.gate_l1 = arm.gate_l1
        self.early_stop = arm.early_stop
        self.chunk = GTX_CHUNK if self.gtx else PREDICT_BATCH
        self.scheduled = self.gtx or arm.cosine

    def network(self, n_genes, k):
        if self.gtx:
            return GeneTokenNet(n_genes, k)
        return VariantNet(n_genes, k, self.recipe["dropout"], self.recipe["gate"], self.arm,
                          0 if self.gen is None else self.gen.shape[1])

    def start(self, model, X, train):
        if self.arm.pretrain:
            pretrain(model, X, self.pre_rows)
        self.steps_per_epoch = math.ceil(len(train) / self.recipe["batch"])
        self.shadow = {n: torch.zeros_like(p) for n, p in model.named_parameters()} if self.arm.ema else None
        self.averaged = copy.deepcopy(model) if self.arm.ema else None

    def augment(self, x):
        return augment(x) if self.arm.augment else x

    def inputs(self, model, X, b, opt, step):
        if self.scheduled:
            lr = schedule(step, self.steps_per_epoch, self.recipe["epochs"], base=self.lr, cosine=self.arm.cosine)
            for group in opt.param_groups:
                group["lr"] = lr
        extra = {}
        if self.shift is not None:
            extra["shift"] = self.shift[self.samples[b]]
        if self.arm.context:
            present, inverse = torch.unique(self.samples[b], return_inverse=True)
            extra["summaries"] = _summaries(model, X, self.pools.draw(present), True)[inverse]
        if self.gen is not None:
            extra["gen"] = self.gen[b]
        return extra

    def stepped(self, model):
        if self.shadow is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    self.shadow[n].mul_(self.arm.ema).add_(p.detach(), alpha=1 - self.arm.ema)

    def scored(self, model, step):
        if self.shadow is None:
            return model
        self.averaged.load_state_dict({n: v / (1 - self.arm.ema ** step) for n, v in self.shadow.items()})
        return self.averaged

    def predict(self, model, X, rows, seed):
        return predict(model, X, rows, shift=self.shift, samples=self.samples, pools=self.pools, seed=seed,
                       chunk=self.chunk, gen=self.gen)


def rebalance_weights(groups):
    """R1 draw weight of each training cell: 1 / max(n_g, REBALANCE_FLOOR), n_g the size of its group, so every group
    with at least REBALANCE_FLOOR cells is drawn equally often in total."""
    counts = np.bincount(groups)
    return 1.0 / np.maximum(counts[groups], REBALANCE_FLOOR)


def normalized_head(model):
    """R2: a copy of a trained member whose final layer has unit-length class weight vectors and no bias."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        w = m.head.weight
        w.div_(w.norm(dim=1, keepdim=True).clamp_min(1e-12))
        m.head.bias.zero_()
    return m


def retrain_head(model, recipe, X, y, donor_codes, train, k, seed):
    """R1: a copy of a trained member whose final layer is re-initialized and retrained alone.

    Every other parameter is frozen (evaluation mode). Cells are drawn by rebalance_weights, with the recipe's
    augmentation, label smoothing, weight decay and batch size; AdamW at 1e-3 for REBALANCE_EPOCHS epochs. Returns
    the model and each epoch's mean training loss."""
    m = copy.deepcopy(model)
    for prm in m.parameters():
        prm.requires_grad_(False)
    dev = X.device
    torch.manual_seed(seed + REBALANCE_SEED_OFFSET)
    m.head = torch.nn.Linear(m.head.in_features, m.head.out_features).to(dev)
    m.eval()
    opt = torch.optim.AdamW(m.head.parameters(), lr=1e-3, weight_decay=recipe["wd"])
    w = torch.as_tensor(rebalance_weights(donor_codes[train] * k + y[train]), device=dev, dtype=torch.float32)
    tr = torch.as_tensor(train, device=dev)
    yt = torch.as_tensor(y, device=dev)
    losses = []
    for _ in range(REBALANCE_EPOCHS):
        draw = tr[torch.multinomial(w, len(train), replacement=True)]
        total = torch.zeros((), device=dev)
        for s in range(0, len(draw), recipe["batch"]):
            b = draw[s:s + recipe["batch"]]
            with torch.no_grad():
                h, _ = m.features(augment(X[b]))
            loss = F.cross_entropy(m.head(h), yt[b], label_smoothing=recipe["ls"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.head.parameters(), 10.0)
            opt.step()
            total = total + loss.detach() * len(b)
        losses.append(float(total) / len(draw))
    return m, losses


# -------------------------------------------------------------------------------------------------------- trainer
def train_variant(contract, run_dir, output_dir, arm="B0", *, families: Sequence[str] | None = None,
                  device=AUTO, seeds: Sequence[int] = SEEDS, folds: Sequence[str] | None = None, log=LOGGER.info,
                  training_condition: str | None = None, offset_dir=None, rebalance_dirs=None):
    """Train one arm's members for every trained outer fold of a run, in the layout of rarebit members.

    With arm B0, offset_dir also writes arm S2, and rebalance_dirs ({"R1": dir, "R2": dir}) arms R1 and R2,
    from the same trained models. Resumable per fit; with either option, a fit with any incomplete output is redone.
    Before anything is written, every output folder is checked as train_members checks its own (check_finished;
    B0's own folder has no arm). device None means auto.
    """
    if isinstance(arm, str):
        if arm not in ARMS:
            raise InputError(f"unknown arm {arm!r}; choose from {list(ARMS)} (S2, R1 and R2 come from arm B0 with "
                             "offset_dir and rebalance_dirs)")
        arm = ARMS[arm]
    if offset_dir is not None and arm != ARMS["B0"]:
        raise InputError("offset_dir (arm S2) needs arm B0")
    if rebalance_dirs is not None:
        if arm != ARMS["B0"]:
            raise InputError("rebalance_dirs (arms R1, R2) needs arm B0")
        if set(rebalance_dirs) != {"R1", "R2"}:
            raise InputError("rebalance_dirs needs exactly the keys R1 and R2")
        rebalance_dirs = {tag: Path(d) for tag, d in rebalance_dirs.items()}
    families = list(arm.families if families is None else families)
    check_families(families, MLP_FAMILIES + (GTX,))
    if GTX in families and (arm.name not in ("B0", "X1", "O1", "O2") or offset_dir is not None
                            or rebalance_dirs is not None):
        raise InputError(f"the gene-token family ({GTX}) takes arms B0, X1, O1 and O2 only, without offset_dir or "
                         f"rebalance_dirs: arm {arm.name}'s change would be ignored or fail in it")
    seeds = whole_seeds(seeds)[:arm.n_seeds]
    run, out = Path(run_dir), Path(output_dir)
    outs = [out] + ([Path(offset_dir)] if offset_dir is not None else [])
    # the arm each folder's records and marker name (none for B0's own folder)
    tags = {out: None if arm.name == "B0" else arm.name, **({Path(offset_dir): "S2"} if offset_dir is not None else {})}
    if rebalance_dirs is not None:
        outs += [rebalance_dirs["R1"], rebalance_dirs["R2"]]
        tags.update({rebalance_dirs["R1"]: "R1", rebalance_dirs["R2"]: "R2"})
    dev = torch.device(resolve_device(device))
    roles = list(outer_folds(run, folds))
    # a fit missing from any folder is trained again into every folder
    pending = any(any_pending(o, roles, families) for o in outs)
    for o in outs:
        check_finished(o, roles, families, seeds, str(dev), arm=tags[o], pending=pending)
    # loaded first: a run trained with another dataset contract is refused before anything is written
    data, donors, codes = run_cells(contract, run, training_condition)
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / "donor_roles.json", o / "donor_roles.json")
    k, y = len(data["registry"].classes), data["y"]
    samples_np = sample_codes(donors, data["condition"])
    n_samples = int(samples_np.max()) + 1
    samples = torch.as_tensor(samples_np, device=dev)
    for role, fits in roles:
        outer, trained = role["outer"], False
        for spec in fits:
            name, opt_names, ckp_names, _ = spec
            pending = [f for f in families if not all(done_path(o, outer, f, name).exists() for o in outs)]
            if (offset_dir is not None or rebalance_dirs is not None) and pending:
                pending = list(families)
            if not pending:
                continue
            trained = True
            m = load_fit(data, run, outer, spec, dev)
            # the cells S1's means and T1's context come from: no withheld or other-condition cell of a fitted sample
            context = context_cells(data, samples_np, m.train, m.ckpt) if (arm.center or arm.context) else None
            U = lognorm(m.X) if (arm.center or offset_dir is not None) else None
            shift = (centering_shift(U, samples, n_samples, m.train,
                                     None if context is None else torch.as_tensor(context, device=dev))
                     if arm.center else None)
            pools = Pools(samples_np, dev, context) if arm.context else None
            pre_rows = pretrain_rows(data, opt_names, ckp_names, m.rows, arm.pretrain) if arm.pretrain else None
            gen, gen_used, gen_seconds = None, None, 0.0
            if arm.generative:
                t_gen = time.time()
                need = np.union1d(np.union1d(m.train, m.ckpt), m.rows)
                gen, gen_used = generative_features(run, outer, name, data, opt_names, ckp_names, need, m.train, dev)
                gen_seconds = round(time.time() - t_gen, 1)
            kept = {}
            for fam in pending:
                t0, epochs, shares = time.time(), [], []
                rb_seconds, rb_losses, rb_norms = 0.0, [], []
                recipe = arm_recipe(GTX_RECIPE if fam == GTX else RECIPES[fam], arm)
                trainer = VariantTrainer(recipe, arm, fam, shift=shift, samples=samples, pools=pools,
                                         pre_rows=pre_rows, gen=gen)
                for seed in seeds:
                    model, e = trainer.fit(m.X, y, codes, donors, m.train, m.ckpt, k, seed)
                    p = trainer.predict(model, m.X, m.rows, seed)
                    if gen is not None:  # share of the first layer's squared weight norm on the generative inputs
                        w0 = model.body[0].weight.detach()
                        shares.append(float((w0[:, m.X.shape[1]:] ** 2).sum() / (w0 ** 2).sum()))
                    save_predictions(out / outer / fam / f"seed_{seed}" / name, p, m.rows)
                    epochs.append(e)
                    if offset_dir is not None:
                        kept[fam, seed] = (model, p)
                    if rebalance_dirs is not None:  # after B0's files: B0 itself is untouched
                        t_rb = time.time()
                        r1, losses = retrain_head(model, recipe, m.X, y, codes, m.train, k, seed)
                        for tag, member in (("R1", r1), ("R2", normalized_head(model))):
                            save_predictions(rebalance_dirs[tag] / outer / fam / f"seed_{seed}" / name,
                                             predict(member, m.X, m.rows, chunk=trainer.chunk), m.rows)
                        rb_losses.append(losses)
                        rb_norms.append([float(v) for v in model.head.weight.detach().norm(dim=1).cpu()])
                        rb_seconds += time.time() - t_rb
                        del r1
                # B0's own time (not R1, R2)
                record = dict(m.record(fam, seeds, epochs, time.time() - t0 - rb_seconds), **runtime(dev))
                if arm.name != "B0":
                    record.update(arm=arm.name, n_pretrain=int(len(pre_rows)) if pre_rows is not None else 0)
                if arm.name.startswith("Z"):  # the recipe the knockout trained with
                    record.update(recipe=recipe, augment=arm.augment, early_stop=arm.early_stop)
                if gen is not None:  # generative_seconds: once per fit, shared by the families of that fit
                    record.update(n_generative=int(gen.shape[1]), generative_fits=gen_used,
                                  feature_weight_share=shares, generative_seconds=gen_seconds)
                if rebalance_dirs is not None:
                    base = dict(m.record(fam, seeds, epochs, rb_seconds),
                                class_train_counts=np.bincount(y[m.train], minlength=k).tolist(), **runtime(dev))
                    extra = {"R1": dict(epoch_losses=rb_losses, epochs=REBALANCE_EPOCHS, floor=REBALANCE_FLOOR),
                             "R2": dict(b0_head_norms=rb_norms)}
                    for tag in ("R1", "R2"):
                        write_record(rebalance_dirs[tag], dict(base, arm=tag, **extra[tag]))
                write_record(out, record)
            if offset_dir is not None:
                t0 = time.time()
                mean_prob = np.mean([p for _, p in kept.values()], axis=0)
                delta, types = sample_offsets(U, mean_prob, m.rows, y, m.train, samples, n_samples, k)
                present = np.unique(samples_np[m.rows])
                moved = int((types[torch.as_tensor(present, device=dev)] >= OFFSET_MIN_TYPES).sum())
                for (fam, seed), (model, _) in kept.items():
                    save_predictions(Path(offset_dir) / outer / fam / f"seed_{seed}" / name,
                                     predict(model, m.X, m.rows, shift=-delta, samples=samples), m.rows)
                for fam in families:
                    write_record(Path(offset_dir), dict(
                        outer=outer, fit=name, family=fam, arm="S2", n_genes=int(len(m.panel)),
                        n_rows=int(len(m.rows)), seeds=list(seeds), samples=int(len(present)),
                        samples_with_offset=moved, seconds=round(time.time() - t0, 1), **runtime(dev)))
                kept.clear()
            del m, U, gen, trainer, pools
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        for o in outs:
            mark_complete(o, outer, fits, families, seeds, trained=trained, **runtime(dev),
                          **({} if tags[o] is None else dict(arm=tags[o])))
        log(json.dumps(dict(outer=outer, arm=arm.name, families=families, t=time.strftime("%H:%M:%S"))))
