"""Integration smoke test: one tiny end-to-end training + evaluation run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from medcalib.data import DataError


def test_full_pipeline_smoke(
    synthetic_pneumonia, smoke_config_factory, tmp_path: Path
) -> None:
    """Train 1 epoch on a tiny synthetic split, evaluate, and verify that
    every expected artifact exists with in-range metric values."""
    from medcalib.evaluate import run_evaluation
    from medcalib.train import run_training

    cfg = smoke_config_factory(epochs=2)
    run_dir = run_training(cfg)
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "history.json").exists()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert all(0 <= entry["val_ece"] <= 1 for entry in history)

    metrics = run_evaluation(cfg, run_dir=run_dir)
    assert 0.0 <= metrics["metrics_temperature_scaled"]["accuracy"] <= 1.0
    assert metrics["temperature"] > 0
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "predictions_test.csv").exists()
    assert (run_dir / "reliability_diagram.png").exists()
    assert (run_dir / "risk_coverage.png").exists()


def test_evaluation_requires_trained_checkpoint(
    synthetic_pneumonia, smoke_config_factory
) -> None:
    from medcalib.evaluate import run_evaluation

    cfg = smoke_config_factory()
    run_dir = Path(cfg.output_root) / cfg.experiment_name / f"seed{cfg.seed}"
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        run_evaluation(cfg, run_dir=run_dir)


def test_evaluation_refuses_to_overwrite_frozen_results(
    synthetic_pneumonia, smoke_config_factory
) -> None:
    """Re-running evaluation must fail loudly unless overwrite=True."""
    from medcalib.evaluate import run_evaluation
    from medcalib.train import run_training

    cfg = smoke_config_factory(epochs=1)
    run_dir = run_training(cfg)
    run_evaluation(cfg, run_dir=run_dir)
    with pytest.raises(FileExistsError, match="evaluated once"):
        run_evaluation(cfg, run_dir=run_dir)
    # Explicit overwrite is a deliberate act and must succeed.
    metrics = run_evaluation(cfg, run_dir=run_dir, overwrite=True)
    assert "metrics_raw" in metrics and "metrics_temperature_scaled" in metrics
    # Both probability sets must carry the full selective-prediction metrics.
    for block in (metrics["metrics_raw"], metrics["metrics_temperature_scaled"]):
        assert "aurc" in block and "risk_at_coverage" in block
        assert all(bin_stat["count"] >= 0 for bin_stat in block["ece_bins"])


def test_training_requires_dataset_archive(tmp_path, smoke_config_factory) -> None:
    """A missing archive must fail fast with an actionable error message."""
    from medcalib.train import run_training

    cfg = smoke_config_factory()
    cfg.data.data_dir = str(tmp_path / "empty")
    with pytest.raises(DataError, match="download_data"):
        run_training(cfg)


def test_checkpoint_roundtrip_preserves_weights(
    synthetic_pneumonia, smoke_config_factory
) -> None:
    """The reloaded model must match the weights stored in the checkpoint."""
    from medcalib.evaluate import load_model_from_checkpoint
    from medcalib.train import run_training

    cfg = smoke_config_factory(epochs=1)
    run_dir = run_training(cfg)
    reloaded = load_model_from_checkpoint(cfg, run_dir / "best.pt", 1, 2)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    stored = checkpoint["model_state"]["classifier.3.bias"]
    assert torch.allclose(reloaded.state_dict()["classifier.3.bias"], stored)
