"""Shared fixtures: synthetic MedMNIST-format archives and tiny configs."""

from __future__ import annotations

import numpy as np
import pytest

from medcalib.config import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    TrainConfig,
)


@pytest.fixture
def synthetic_pneumonia(tmp_path):
    """Create a tiny pneumoniamnist.npz in MedMNIST archive format."""
    rng = np.random.default_rng(0)
    path = tmp_path / "pneumoniamnist.npz"
    payload = {}
    for split, count in (("train", 32), ("val", 16), ("test", 16)):
        payload[f"{split}_images"] = rng.integers(
            0, 256, size=(count, 28, 28), dtype=np.uint8
        )
        payload[f"{split}_labels"] = rng.integers(0, 2, size=(count, 1), dtype=np.int64)
    np.savez(path, **payload)
    return tmp_path


@pytest.fixture
def smoke_config_factory(synthetic_pneumonia):
    """Return a factory building fast CPU configs on the synthetic archive."""

    def factory(epochs: int = 1, **overrides) -> ExperimentConfig:
        data = DataConfig(
            dataset="pneumoniamnist",
            data_dir=str(synthetic_pneumonia),
            image_size=28,
            batch_size=16,
        )
        loss = LossConfig(name="bsce_gra")
        train = TrainConfig(
            epochs=epochs,
            optimizer="adamw",
            lr=0.01,
            scheduler="none",
            early_stopping_patience=5,
        )
        if "loss" in overrides:
            loss = LossConfig(**overrides["loss"])
        return ExperimentConfig(
            experiment_name="smoke",
            seed=42,
            device="cpu",
            output_root=str(synthetic_pneumonia / "outputs"),
            data=data,
            model=ModelConfig(),
            loss=loss,
            train=train,
            eval=EvalConfig(),
        )

    return factory
