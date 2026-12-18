"""Unit tests for metrics: hand-computed calibration and selective cases."""

from __future__ import annotations

import numpy as np
import pytest

from medcalib import metrics as M
from medcalib.calibration import apply_temperature, fit_temperature


def test_accuracy_matches_manual_mean() -> None:
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    assert M.accuracy(y_true, y_pred) == pytest.approx(0.75)


def test_accuracy_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        M.accuracy(np.array([]), np.array([]))


def test_ece_zero_for_perfectly_confident_correct_predictions() -> None:
    probs = np.array([[0.0, 1.0], [1.0, 0.0]])
    y_true = np.array([1, 0])
    ece, _ = M.ece_with_bins(y_true, probs, n_bins=15)
    assert ece == pytest.approx(0.0)


def test_ece_hand_computed_single_bin_case() -> None:
    # Two samples, both in the top confidence bin (conf > 14/15):
    # one correct, one wrong -> |acc - conf| = |0.5 - 0.97| = 0.47.
    probs = np.array([[0.02, 0.98], [0.03, 0.97]])
    y_true = np.array([1, 0])
    ece, bins = M.ece_with_bins(y_true, probs, n_bins=15)
    assert bins[-1]["frac"] == pytest.approx(1.0)
    assert bins[-1]["count"] == 2
    assert ece == pytest.approx(abs(0.5 - (0.98 + 0.97) / 2), abs=1e-6)


def test_brier_binary_matches_manual() -> None:
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    y_true = np.array([0, 1])
    # (0.8-1)^2 + 0.2^2 = 0.08 ; 0.3^2 + (0.7-1)^2 = 0.18 -> mean 0.13
    assert M.brier_score(y_true, probs, num_classes=2) == pytest.approx(0.13)


def test_nll_known_value() -> None:
    probs = np.array([[0.5, 0.5]])
    y_true = np.array([1])
    assert M.nll(y_true, probs) == pytest.approx(-np.log(0.5))


def test_risk_coverage_hand_case() -> None:
    # Ranked by confidence: sample0 (conf .9, correct), sample1 (conf .6,
    # wrong, because its true label is 0 while it predicts class 1).
    probs = np.array([[0.9, 0.1], [0.4, 0.6]])
    y_true = np.array([0, 0])
    coverage, risk, aurc = M.risk_coverage_curve(y_true, probs)
    assert coverage[0] == pytest.approx(0.5)
    assert risk[0] == pytest.approx(0.0)
    assert risk[1] == pytest.approx(0.5)
    assert aurc == pytest.approx(0.25)
    risks = M.risk_at_coverage(coverage, risk, [1.0])
    assert risks[1.0] == pytest.approx(0.5)


def test_auroc_perfect_binary_separation() -> None:
    probs = np.array([[0.1, 0.9], [0.2, 0.8], [0.9, 0.1], [0.8, 0.2]])
    y_true = np.array([1, 1, 0, 0])
    assert M.auroc(y_true, probs, num_classes=2) == pytest.approx(1.0)


def test_macro_f1_ignores_missing_class_via_zero_division() -> None:
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    assert M.macro_f1(y_true, y_pred, num_classes=2) == pytest.approx(0.5)


def test_fit_temperature_recovers_true_temperature() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(scale=3.0, size=(2000, 3))
    temperature_true = 2.0
    probs = apply_temperature(logits, temperature_true)
    y_true = rng.integers(0, 3, size=2000)
    # Draw labels from the tempered distribution so NLL has a real optimum.
    y_true = np.array([rng.choice(3, p=probs[i]) for i in range(2000)])
    fitted = fit_temperature(logits, y_true)
    assert fitted == pytest.approx(temperature_true, abs=0.3)


def test_risk_at_coverage_rejects_invalid_target() -> None:
    coverage = np.array([0.5, 1.0])
    risk = np.array([0.0, 0.5])
    with pytest.raises(ValueError, match="coverage target"):
        M.risk_at_coverage(coverage, risk, [1.5])
