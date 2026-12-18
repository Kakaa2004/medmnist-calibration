"""Loss functions: CE, Focal and the BSCE-GRA implementation.

The BSCE-GRA weight follows the official implementation
(``Jinxu-Lin/BSCE-GRA``, ``BSCELossGra``) exactly:

    w(p, y) = || y_onehot - p ||_p ** gamma

With the official training-script settings ``norm_order=2, gamma=4`` this is
the *squared* per-sample Brier score ``(sum_c (p_c - y_c)^2)^2``; in the
generalized-Brier notation ``(sum_c |p_c - y_c|^a)^b`` it corresponds to
``b = gamma / a``. The weight enters the loss through ``stop-gradient``
(computed inside ``torch.no_grad()``): the gradient is
``stopgrad(w) * grad L_CE``. Writing ``w * CE`` without detaching produces a
different gradient and is the most common implementation bug; see
``tests/unit/test_losses.py`` for the numeric-equivalence and gradient tests.

Two optional course variants exist for ablation and are OFF by default
(they are not part of the official method): batch-mean weight normalisation
(``bsce_normalize``) and a minimum-weight floor (``bsce_weight_floor``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from medcalib.config import LossConfig


@dataclass
class LossOutput:
    """Result of one loss computation on a batch.

    Attributes:
        loss: Scalar tensor used for backpropagation.
        per_sample: Per-sample loss vector (batch,).
        weights: The detached uncertainty weights, or None for CE/Focal.
    """

    loss: Tensor
    per_sample: Tensor
    weights: Tensor | None = None


def cross_entropy_per_sample(logits: Tensor, targets: Tensor) -> Tensor:
    """Return per-sample cross-entropy of shape ``(batch,)``."""
    return F.cross_entropy(logits, targets, reduction="none")


def focal_loss_per_sample(logits: Tensor, targets: Tensor, gamma: float) -> Tensor:
    """Return per-sample focal loss ``(1 - p_t)^gamma * CE``.

    Args:
        logits: Raw class scores ``(batch, num_classes)``.
        targets: Integer class indices ``(batch,)``.
        gamma: Focusing parameter; ``gamma=0`` reduces to plain CE.

    Returns:
        Per-sample loss vector.
    """
    ce = cross_entropy_per_sample(logits, targets)
    if gamma == 0.0:
        return ce
    prob = F.softmax(logits, dim=-1)
    p_t = prob.gather(1, targets.unsqueeze(1)).squeeze(1)
    return (1.0 - p_t).pow(gamma) * ce


def generalized_brier_uncertainty(
    probs: Tensor, targets: Tensor, norm_order: float, gamma: float
) -> Tensor:
    """Compute the official BSCE-GRA weight ``|| y_onehot - p ||_p ** gamma``.

    Mirrors ``BSCELossGra`` from the official repository: the vector norm of
    the signed difference is raised to the outer power ``gamma``.

    Args:
        probs: Class probabilities ``(batch, num_classes)``, rows sum to 1.
        targets: Integer class indices ``(batch,)``.
        norm_order: The ``p`` of the vector norm (official scripts use 2).
        gamma: The outer exponent (official scripts use 4).

    Returns:
        Per-sample weight vector (batch,).
    """
    onehot = F.one_hot(targets, num_classes=probs.shape[-1]).to(probs.dtype)
    diff = onehot - probs
    return torch.norm(diff, p=norm_order, dim=1) ** gamma


def compute_loss(logits: Tensor, targets: Tensor, cfg: LossConfig) -> LossOutput:
    """Compute the configured training loss for one batch.

    Args:
        logits: Raw class scores ``(batch, num_classes)``.
        targets: Integer class indices ``(batch,)``.
        cfg: Loss configuration.

    Returns:
        A :class:`LossOutput` with the scalar loss.

    Raises:
        ValueError: If the configured loss name is unknown.
    """
    ce = cross_entropy_per_sample(logits, targets)
    if cfg.name == "ce":
        return LossOutput(loss=ce.mean(), per_sample=ce)
    if cfg.name == "focal":
        per_sample = focal_loss_per_sample(logits, targets, cfg.focal_gamma)
        return LossOutput(loss=per_sample.mean(), per_sample=per_sample)
    if cfg.name == "bsce_gra":
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            uncertainty = generalized_brier_uncertainty(
                probs, targets, cfg.bsce_norm_order, cfg.bsce_gamma
            )
        weights = uncertainty.detach()
        if cfg.bsce_normalize:
            # Course variant only (not in the official implementation).
            batch_mean = weights.mean().clamp_min(1e-8)
            weights = weights / batch_mean
        if cfg.bsce_weight_floor > 0:
            # Course variant only (not in the official implementation).
            weights = weights.clamp_min(cfg.bsce_weight_floor)
        per_sample = weights * ce
        # The official implementation sums over the batch (size_average=
        # False); averaging only rescales the loss by a constant 1/N and is
        # stated explicitly in the README as a deliberate deviation.
        return LossOutput(
            loss=per_sample.mean(),
            per_sample=per_sample,
            weights=uncertainty.detach(),
        )
    raise ValueError(f"Unknown loss '{cfg.name}'")
