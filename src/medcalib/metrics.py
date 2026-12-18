"""Classification, calibration and selective-prediction metrics.

All functions operate on NumPy arrays and are unit-tested against hand
computed values. Probabilities are ``(n, num_classes)`` rows summing to 1.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the fraction of correct predictions."""
    if len(y_true) == 0:
        raise ValueError("accuracy requires at least one sample")
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Return macro-averaged F1 over all classes."""
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=list(range(num_classes)),
            zero_division=0,
        )
    )


def auroc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Return AUROC (binary) or macro OVR AUROC (multiclass).

    Returns NaN only when a class is absent from the split (undefined metric);
    callers must handle the missing value instead of silently dropping it.
    Other errors propagate so that malformed inputs are not masked.
    """
    labels = np.asarray(y_true)
    present = set(np.unique(labels))
    if any(cls not in present for cls in range(num_classes)):
        return float("nan")
    if num_classes == 2:
        return float(roc_auc_score(labels, probs[:, 1]))
    return float(
        roc_auc_score(
            labels,
            probs,
            multi_class="ovr",
            average="macro",
            labels=list(range(num_classes)),
        )
    )


def nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Return the mean negative log-likelihood of the true class."""
    if len(y_true) == 0:
        raise ValueError("nll requires at least one sample")
    selected = probs[np.arange(len(y_true)), np.asarray(y_true)]
    return float(-np.mean(np.log(np.clip(selected, 1e-12, 1.0))))


def brier_score(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Return the multiclass Brier score: mean over samples of
    ``sum_c (p_c - onehot_c)^2``."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), np.asarray(y_true)] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_with_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float]]]:
    """Compute expected calibration error and per-bin statistics.

    Equal-width bins over the confidence ``max_c p_c``.

    Args:
        y_true: Integer labels (n,).
        probs: Probabilities (n, num_classes).
        n_bins: Number of equal-width confidence bins.

    Returns:
        ``(ece, bins)`` where each bin dict has keys ``lower, upper, conf,
        acc, count, frac`` (``count`` is the number of samples in the bin,
        ``frac`` its fraction of the total).
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == np.asarray(y_true)).astype(np.float64)
    n = len(y_true)
    ece = 0.0
    bins: list[dict[str, float]] = []
    for bin_index in range(n_bins):
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        in_bin = (confidences > lower) & (confidences <= upper)
        if bin_index == 0:
            in_bin |= confidences == 0.0
        count = int(in_bin.sum())
        if count == 0:
            bins.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "conf": float("nan"),
                    "acc": float("nan"),
                    "count": 0,
                    "frac": count / n,
                }
            )
            continue
        bin_conf = float(confidences[in_bin].mean())
        bin_acc = float(correct[in_bin].mean())
        ece += (count / n) * abs(bin_acc - bin_conf)
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "conf": bin_conf,
                "acc": bin_acc,
                "count": count,
                "frac": count / n,
            }
        )
    return float(ece), bins


def risk_coverage_curve(
    y_true: np.ndarray, probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the selective-prediction risk-coverage curve.

    Samples are ranked by confidence (max class probability) from high to
    low; keeping the top-k samples gives coverage ``k/n`` and risk ``error
    rate among the kept samples``.

    Returns:
        ``(coverage, risk, aurc)`` where both arrays have length ``n`` (entry
        ``k-1`` corresponds to keeping the top-k samples) and ``aurc`` is the
        mean risk over the whole curve.
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    errors = (predictions != np.asarray(y_true)).astype(np.float64)
    order = np.argsort(-confidences, kind="stable")
    sorted_errors = errors[order]
    n = len(y_true)
    if n == 0:
        raise ValueError("risk_coverage_curve requires at least one sample")
    kept = np.arange(1, n + 1)
    risk = np.cumsum(sorted_errors) / kept
    coverage = kept / n
    aurc = float(np.mean(risk))
    return coverage, risk, aurc


def risk_at_coverage(
    coverage: np.ndarray, risk: np.ndarray, targets: list[float]
) -> dict[float, float]:
    """Look up the risk at specific coverage targets.

    Args:
        coverage: Coverage array from :func:`risk_coverage_curve`.
        risk: Risk array aligned with ``coverage``.
        targets: Coverage targets in (0, 1], e.g. ``[0.8, 0.9, 1.0]``.

    Returns:
        Mapping from target coverage to the risk attained when keeping
        exactly ``ceil(target * n)`` highest-confidence samples (the smallest
        prefix reaching at least the target coverage).

    Raises:
        ValueError: If a target is outside (0, 1].
    """
    n = len(coverage)
    result: dict[float, float] = {}
    for target in targets:
        if not 0 < target <= 1:
            raise ValueError(f"coverage target must be in (0, 1]: {target}")
        kept = max(1, min(n, int(np.ceil(target * n))))
        result[float(target)] = float(risk[kept - 1])
    return result
