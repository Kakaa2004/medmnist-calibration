"""Unit tests for config validation and training selection direction."""

from __future__ import annotations

import math

import pytest

from medcalib.config import LossConfig, TrainConfig
from medcalib.train import initial_best_metric, metric_is_better


@pytest.mark.parametrize(
    ("metric", "candidate", "best", "expected"),
    [
        ("val_nll", 0.5, 0.6, True),  # lower is better -> better
        ("val_nll", 0.7, 0.6, False),
        ("val_accuracy", 0.9, 0.5, True),  # higher is better -> better
        ("val_accuracy", 0.9, float("-inf"), True),  # must beat the -inf init
        ("val_ece", 0.1, float("inf"), True),  # must beat the +inf init
        ("val_auroc", 0.5, 0.5, False),  # ties never count as better
    ],
)
def test_metric_direction(
    metric: str, candidate: float, best: float, expected: bool
) -> None:
    assert metric_is_better(candidate, best, metric) is expected


def test_initial_best_metric_direction() -> None:
    assert initial_best_metric("val_nll") == float("inf")
    assert initial_best_metric("val_accuracy") == float("-inf")


def test_higher_better_metric_saves_checkpoint_regression() -> None:
    """Regression for P1-2: with the +inf init bug, a higher-is-better
    metric could never save a checkpoint. Verify the init is directional."""
    for metric, _expected in (
        ("val_accuracy", False),
        ("val_macro_f1", False),
        ("val_nll", True),
    ):
        init = initial_best_metric(metric)
        # candidate must always compare favorably against the init
        assert metric_is_better(0.5, init, metric)


def test_unknown_select_metric_is_rejected() -> None:
    cfg = TrainConfig(select_metric="val_loss")  # not in the allowed set
    with pytest.raises(ValueError, match="select_metric"):
        # validate() lives on ExperimentConfig; build a minimal one
        from medcalib.config import ExperimentConfig

        ExperimentConfig(train=cfg).validate()


def test_invalid_bsce_parameters_are_rejected() -> None:
    from medcalib.config import ExperimentConfig

    with pytest.raises(ValueError, match="bsce_gamma"):
        ExperimentConfig(loss=LossConfig(name="bsce_gra", bsce_gamma=0.0)).validate()
    with pytest.raises(ValueError, match="bsce_weight_floor"):
        ExperimentConfig(
            loss=LossConfig(name="bsce_gra", bsce_weight_floor=1.0)
        ).validate()


def test_invalid_coverage_targets_are_rejected() -> None:
    from medcalib.config import EvalConfig, ExperimentConfig

    with pytest.raises(ValueError, match="coverage_targets"):
        ExperimentConfig(eval=EvalConfig(coverage_targets=[0.8, 1.2])).validate()


def test_metric_nan_propagates_for_absent_class_only() -> None:
    """auroc returns NaN for absent classes; real inputs still compute."""
    import numpy as np

    from medcalib import metrics as M

    probs = np.array([[0.6, 0.4], [0.7, 0.3]])
    assert math.isnan(M.auroc(np.array([0, 0]), probs, 2))
    value = M.auroc(np.array([0, 1]), probs, 2)
    assert 0.0 <= value <= 1.0
