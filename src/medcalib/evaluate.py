"""Final evaluation: temperature scaling, calibration and risk-coverage.

Evaluation protocol (leak-safe):
1. Raw **logits** (float64, never reconstructed from softmax probabilities)
   are collected for the validation and test splits.
2. The temperature is fitted on the *validation* logits only, then frozen.
3. The frozen temperature is applied to the test logits and both the raw and
   temperature-scaled metric sets (classification, calibration, selective
   prediction, reliability bins) are computed in one pass.

Outputs: ``metrics.json`` (raw + temperature-scaled metrics, curves),
``predictions_test.csv`` and figures. ``run_evaluation`` refuses to overwrite
an existing ``metrics.json`` unless ``overwrite=True``, so repeated evaluation
runs can never silently replace a frozen test result.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from medcalib import metrics as M
from medcalib.calibration import apply_temperature, fit_temperature
from medcalib.config import ExperimentConfig
from medcalib.model import build_model
from medcalib.train import (
    collect_logits,
    run_dir_for,
    split_metrics,
)
from medcalib.utils import resolve_device

LOGGER = logging.getLogger(__name__)


def load_model_from_checkpoint(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    in_channels: int,
    num_classes: int,
) -> nn.Module:
    """Rebuild the model and load the best checkpoint's weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(cfg.model, in_channels, num_classes)
    model.load_state_dict(checkpoint["model_state"])
    return model


def _full_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
    ece_bins: int,
    coverage_targets: list[float],
) -> dict:
    """Classification + calibration + selective metrics for one probability set.

    Returns a dict with the six base metrics, plus ``aurc``,
    ``risk_at_coverage`` and the per-bin reliability statistics (including
    per-bin sample counts).
    """
    base = split_metrics(y_true, probs, num_classes, ece_bins)
    coverage, risk, aurc = M.risk_coverage_curve(y_true, probs)
    risk_by_coverage = M.risk_at_coverage(coverage, risk, coverage_targets)
    _, bins = M.ece_with_bins(y_true, probs, n_bins=ece_bins)
    return {
        **base,
        "aurc": aurc,
        "risk_at_coverage": risk_by_coverage,
        "ece_bins": bins,
        "_coverage": coverage,
        "_risk": risk,
    }


def run_evaluation(
    cfg: ExperimentConfig,
    run_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Evaluate the best checkpoint of a run on the test split.

    Args:
        cfg: Experiment configuration (must match the trained run).
        run_dir: Override for the run directory; defaults to the standard
            ``<output_root>/<experiment_name>/seed<seed>`` layout.
        overwrite: Allow replacing an existing ``metrics.json``. Off by
            default: the test split is meant to be evaluated once, and
            repeated evaluations must be a deliberate, visible act.

    Returns:
        The metrics dictionary that was written to ``metrics.json``.

    Raises:
        FileNotFoundError: If no checkpoint exists.
        FileExistsError: If ``metrics.json`` exists and ``overwrite`` is False.
    """
    cfg.validate()
    device = resolve_device(cfg.device)
    directory = Path(run_dir) if run_dir is not None else run_dir_for(cfg)
    checkpoint_path = directory / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. Run training first."
        )
    metrics_path = directory / "metrics.json"
    if metrics_path.exists() and not overwrite:
        raise FileExistsError(
            f"{metrics_path} already exists; the test split is evaluated once. "
            "Pass overwrite=True (CLI: --overwrite) only if you consciously "
            "want to replace the frozen test result."
        )

    from medcalib.data import build_dataloaders

    bundle = build_dataloaders(cfg)
    model = load_model_from_checkpoint(
        cfg, checkpoint_path, bundle.in_channels, bundle.num_classes
    ).to(device)

    # Raw logits everywhere; no softmax-reconstructed logits.
    val_logits, val_labels = collect_logits(model, bundle.val, device)
    test_logits, test_labels = collect_logits(model, bundle.test, device)

    # Temperature is fitted on validation logits only, then frozen.
    temperature = 1.0
    if cfg.eval.temperature_scaling:
        temperature = fit_temperature(val_logits, val_labels, device=str(device))
        LOGGER.info("Fitted temperature on validation split: T=%.4f", temperature)

    test_probs_raw = apply_temperature(test_logits, 1.0)
    test_probs_scaled = apply_temperature(test_logits, temperature)

    raw = _full_metrics(
        test_labels,
        test_probs_raw,
        bundle.num_classes,
        cfg.eval.ece_bins,
        cfg.eval.coverage_targets,
    )
    temp = _full_metrics(
        test_labels,
        test_probs_scaled,
        bundle.num_classes,
        cfg.eval.ece_bins,
        cfg.eval.coverage_targets,
    )

    def public(block: dict) -> dict:
        return {k: v for k, v in block.items() if not k.startswith("_")}

    payload = {
        "experiment_name": cfg.experiment_name,
        "seed": cfg.seed,
        "temperature": temperature,
        "num_test_samples": int(len(test_labels)),
        "metrics_raw": public(raw),
        "metrics_temperature_scaled": public(temp),
        "risk_coverage_raw": {
            "coverage": raw["_coverage"].tolist(),
            "risk": raw["_risk"].tolist(),
        },
        "risk_coverage_temperature_scaled": {
            "coverage": temp["_coverage"].tolist(),
            "risk": temp["_risk"].tolist(),
        },
        "config": cfg.to_dict(),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    _save_predictions(directory, test_labels, test_probs_raw, bundle.num_classes)
    _save_figures(directory, raw, temp, temperature)
    LOGGER.info(
        "Test raw: acc=%.4f nll=%.4f ece=%.4f aurc=%.4f | T=%.3f -> ece=%.4f aurc=%.4f",
        raw["accuracy"],
        raw["nll"],
        raw["ece"],
        raw["aurc"],
        temperature,
        temp["ece"],
        temp["aurc"],
    )
    return payload


def _save_predictions(
    directory: Path,
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> None:
    """Persist per-sample predictions (raw probabilities) for error analysis."""
    frame = pd.DataFrame(probs, columns=[f"p{c}" for c in range(num_classes)])
    frame.insert(0, "label", y_true)
    frame.insert(1, "pred", probs.argmax(axis=1))
    frame.insert(2, "confidence", probs.max(axis=1))
    frame.insert(3, "correct", (frame["pred"] == frame["label"]).astype(int))
    frame.to_csv(directory / "predictions_test.csv", index=False)


def _save_figures(
    directory: Path,
    raw: dict,
    temp: dict,
    temperature: float,
) -> None:
    """Write reliability diagrams, risk-coverage curves and training curves."""
    from medcalib.plotting import (
        plot_reliability_diagram,
        plot_risk_coverage,
        plot_training_curves,
    )

    plot_reliability_diagram(
        raw["ece_bins"],
        raw["ece"],
        directory / "reliability_diagram_raw.png",
        title_suffix="raw",
    )
    plot_reliability_diagram(
        temp["ece_bins"],
        temp["ece"],
        directory / "reliability_diagram.png",
        title_suffix="temperature scaled",
    )
    plot_risk_coverage(
        {
            "raw": (raw["_coverage"], raw["_risk"]),
            f"temp (T={temperature:.2f})": (temp["_coverage"], temp["_risk"]),
        },
        directory / "risk_coverage.png",
    )
    history_path = directory / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        plot_training_curves(history, directory / "training_curves.png")
