"""Post-hoc temperature scaling fitted on the validation split only.

The temperature ``T`` is a single scalar fitted by minimizing NLL on the
validation (calibration) split. The test split is never touched during
fitting; it is evaluated exactly once after ``T`` is frozen.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax of a ``(n, num_classes)`` array."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    device: str = "cpu",
    max_iter: int = 100,
) -> float:
    """Fit a single temperature on held-out logits by minimizing NLL.

    Args:
        logits: Validation-split logits ``(n, num_classes)``.
        labels: Validation-split integer labels ``(n,)``.
        device: Torch device used for the optimization.
        max_iter: Maximum LBFGS iterations.

    Returns:
        The fitted temperature ``T > 0`` (1.0 means no change).
    """
    z = torch.as_tensor(logits, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    if z.ndim != 2 or z.shape[0] != y.shape[0]:
        raise ValueError(
            f"logits {tuple(z.shape)} and labels {tuple(y.shape)} mismatch"
        )
    log_t = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = log_t.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(z / temperature, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        temperature = log_t.exp().clamp(0.05, 20.0)
    return float(temperature.item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by ``1 / T`` and return calibrated probabilities."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return softmax_np(logits / temperature)
