"""Unit tests for the loss implementations, especially BSCE-GRA.

The most important test here is the numeric equivalence against the official
``BSCELossGra`` weight formula ``torch.norm(y_onehot - p, p=norm) ** gamma``
(``Jinxu-Lin/BSCE-GRA``), which pins our implementation to the paper's.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from medcalib.config import LossConfig
from medcalib.losses import (
    compute_loss,
    focal_loss_per_sample,
    generalized_brier_uncertainty,
)


def _official_weight(
    probs: torch.Tensor, targets: torch.Tensor, norm: float, gamma: float
) -> torch.Tensor:
    """Reference weight exactly as the official BSCELossGra computes it."""
    onehot = F.one_hot(targets, num_classes=probs.shape[-1]).float()
    return torch.norm(onehot - probs, p=norm, dim=1) ** gamma


def test_ce_loss_matches_pytorch_reference() -> None:
    logits = torch.randn(8, 4)
    targets = torch.randint(0, 4, (8,))
    output = compute_loss(logits, targets, LossConfig(name="ce"))
    reference = F.cross_entropy(logits, targets)
    assert torch.allclose(output.loss, reference)


def test_focal_with_zero_gamma_equals_ce() -> None:
    logits = torch.randn(16, 3)
    targets = torch.randint(0, 3, (16,))
    focal = focal_loss_per_sample(logits, targets, gamma=0.0)
    ce = F.cross_entropy(logits, targets, reduction="none")
    assert torch.allclose(focal, ce)


def test_weight_equals_official_implementation_norm2_gamma4() -> None:
    """Official settings (p=2, gamma=4): the weight is the squared Brier
    score ``(sum_c (p_c - y_c)^2)^2``, matching BSCELossGra exactly."""
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(64, 7, dtype=torch.float64), dim=-1)
    targets = torch.randint(0, 7, (64,))
    ours = generalized_brier_uncertainty(probs, targets, 2.0, 4.0)
    official = _official_weight(probs, targets, 2, 4)
    assert torch.allclose(ours, official, atol=1e-12)
    brier = ((probs - F.one_hot(targets, 7).double()) ** 2).sum(dim=1)
    assert torch.allclose(ours, brier**2, atol=1e-12)


def test_weight_equals_official_across_norms_and_precisions() -> None:
    """Cover norm orders 1/2/4 and float32 precision."""
    torch.manual_seed(1)
    for norm, gamma in ((1.0, 4.0), (2.0, 2.0), (2.0, 8.0), (4.0, 4.0)):
        logits = torch.randn(32, 5, dtype=torch.float32)
        targets = torch.randint(0, 5, (32,))
        probs = torch.softmax(logits, dim=-1)
        ours = generalized_brier_uncertainty(probs, targets, norm, gamma)
        official = _official_weight(probs, targets, norm, gamma)
        assert torch.allclose(ours, official, atol=1e-6), (norm, gamma)


def test_bsce_gradient_equals_detached_weighted_ce() -> None:
    """The guide's core implementation check: the BSCE-GRA gradient must be
    ``stopgrad(w) * grad CE``, i.e. identical to backpropagating a weighted
    CE whose weights are treated as constants (official: no normalize/floor)."""
    torch.manual_seed(3)
    logits = torch.randn(12, 4, requires_grad=True)
    targets = torch.randint(0, 4, (12,))
    cfg = LossConfig(name="bsce_gra")  # official training defaults: p=1, gamma=1

    output = compute_loss(logits, targets, cfg)
    output.loss.backward()
    actual_grad = logits.grad.clone()

    with torch.no_grad():
        probs = F.softmax(logits.detach(), dim=-1)
        weights = generalized_brier_uncertainty(probs, targets, 1.0, 1.0)
    logits_reference = logits.detach().clone().requires_grad_(True)
    ce = F.cross_entropy(logits_reference, targets, reduction="none")
    (weights * ce).mean().backward()
    expected_grad = logits_reference.grad.clone()

    assert torch.allclose(actual_grad, expected_grad, atol=1e-6)


def test_bsce_gradient_differs_without_detach() -> None:
    """Without stop-gradient the extra term through the weight changes the
    gradient; the test pins down that our implementation really detaches."""
    torch.manual_seed(3)
    logits = torch.randn(12, 4, requires_grad=True)
    targets = torch.randint(0, 4, (12,))

    output = compute_loss(logits, targets, LossConfig(name="bsce_gra"))
    output.loss.backward()
    bsce_grad = logits.grad.clone()

    logits2 = logits.detach().clone().requires_grad_(True)
    probs = F.softmax(logits2, dim=-1)
    weights = generalized_brier_uncertainty(probs, targets, 1.0, 1.0)
    weights = weights / weights.mean().clamp_min(1e-8)
    (weights * F.cross_entropy(logits2, targets, reduction="none")).mean().backward()
    no_detach_grad = logits2.grad

    assert not torch.allclose(bsce_grad, no_detach_grad, atol=1e-6)


def test_course_variant_normalization_and_floor_are_optional() -> None:
    """With normalize=True and floor>0 the weights are rescaled/clamped, but
    the gradient remains stopgrad(w_variant) * grad CE."""
    torch.manual_seed(5)
    logits = torch.randn(16, 3, requires_grad=True)
    targets = torch.randint(0, 3, (16,))
    cfg = LossConfig(name="bsce_gra", bsce_normalize=True, bsce_weight_floor=0.05)

    output = compute_loss(logits, targets, cfg)
    output.loss.backward()
    actual_grad = logits.grad.clone()

    with torch.no_grad():
        probs = F.softmax(logits.detach(), dim=-1)
        raw = generalized_brier_uncertainty(probs, targets, 1.0, 1.0)
        weights = (raw / raw.mean().clamp_min(1e-8)).clamp_min(0.05)
    logits_reference = logits.detach().clone().requires_grad_(True)
    ce = F.cross_entropy(logits_reference, targets, reduction="none")
    (weights * ce).mean().backward()

    assert torch.allclose(actual_grad, logits_reference.grad, atol=1e-6)
    # The raw weights must stay untouched (detached copy is reported).
    assert torch.allclose(output.weights, raw)


def test_unknown_loss_name_raises() -> None:
    logits = torch.randn(4, 2)
    targets = torch.randint(0, 2, (4,))
    with pytest.raises(ValueError, match="Unknown loss"):
        compute_loss(logits, targets, LossConfig(name="mse"))
