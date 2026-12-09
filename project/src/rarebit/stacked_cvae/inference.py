"""Checkpoint reconstruction and deterministic batched prediction."""

from __future__ import annotations
import numpy as np
import torch
from scipy import sparse
from rarebit.nb_cvae import (
    GeneralizedCvaeConfig,
    GeneralizedCvaeModel,
    build_class_registry,
)
from rarebit.count_cvae import PureCvaeConfig, PureCvaeIdentityModel
from rarebit.stacked_cvae.models import SupervisedEncoder


def predict(model, matrix, rows, batch_size):
    """Predict class probabilities and identity/state latents for selected tensor rows."""
    model.eval()
    probs = []
    latent = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            out = (
                model.forward_identity(
                    matrix[rows[start : start + batch_size]], sample=False
                )
                if hasattr(model, "forward_identity")
                else model(matrix[rows[start : start + batch_size]], sample=False)
            )
            probs.append(torch.softmax(out["class_logits"], dim=-1).cpu().numpy())
            latent.append(
                torch.cat([out["identity_mean"], out["state_mean"]], dim=1)
                .cpu()
                .numpy()
            )
    return np.vstack(probs), np.vstack(latent)


def restore_checkpoint(path, device):
    """Reconstruct a trusted checkpoint with its saved class order and configuration."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    family = payload["family"]
    n = len(payload["genes"])
    reg = payload["registry"]
    if family == "former":
        model = PureCvaeIdentityModel(
            n,
            PureCvaeConfig(**payload["config"]),
            classes=reg["classes"],
            parent_by_class=reg["parent_by_class"],
        )
    elif family == "encoder":
        model = SupervisedEncoder(
            n, len(reg["classes"]), GeneralizedCvaeConfig(**payload["config"])
        )
    else:
        model = GeneralizedCvaeModel(
            n,
            build_class_registry(
                reg["classes"],
                target_variable=reg["target_variable"],
                parent_by_class=reg["parent_by_class"],
            ),
            payload["graph"],
            GeneralizedCvaeConfig(**payload["config"]),
        )
    model.load_state_dict(payload["state_dict"])
    model = model.to(device).eval()
    return model, payload


def predict_counts(model, counts, *, device, batch_size=2048, reconstruction=True):
    """Predict from counts already ordered to the model gene panel; callers set eval mode."""
    p = []
    z = []
    residual = []
    identity_variance = []
    with torch.inference_mode():
        for start in range(0, counts.shape[0], batch_size):
            block = counts[start : start + batch_size]
            x = torch.as_tensor(
                block.toarray() if sparse.issparse(block) else block,
                dtype=torch.float32,
                device=device,
            )
            out = (
                model(x, sample=False)
                if reconstruction
                else (
                    model.forward_identity(x, sample=False)
                    if hasattr(model, "forward_identity")
                    else model(x, sample=False)
                )
            )
            p.append(torch.softmax(out["class_logits"], dim=-1).cpu().numpy())
            embedding = (
                out["embedding"]
                if "embedding" in out
                else torch.cat([out["identity_mean"], out["state_mean"]], dim=-1)
            )
            z.append(embedding.cpu().numpy())
            if "mean" in out:
                library = x.sum(1, keepdim=True).clamp_min(1)
                error = (
                    (
                        torch.log1p(x / library * 1e4)
                        - torch.log1p(out["mean"] / library * 1e4)
                    )
                    ** 2
                ).mean(1)
                residual.append(error.cpu().numpy())
            if "identity_logvar" in out:
                identity_variance.append(out["identity_logvar"].exp().cpu().numpy())
    return dict(
        probability=np.vstack(p),
        latent=np.vstack(z),
        reconstruction_residual=np.concatenate(residual) if residual else None,
        posterior_variance=np.vstack(identity_variance) if identity_variance else None,
    )
