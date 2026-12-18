"""Data pipeline tests: splits, shapes and normalization statistics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from medcalib.config import DataConfig, ExperimentConfig
from medcalib.data import (
    DataError,
    build_dataloaders,
    compute_channel_stats,
    load_split_arrays,
)


def test_load_split_arrays_preserves_official_splits(synthetic_pneumonia) -> None:
    """The three splits must load independently and never mix samples."""
    arrays = load_split_arrays(synthetic_pneumonia, "pneumoniamnist")
    assert len(arrays["train_images"]) == 32
    assert len(arrays["val_images"]) == 16
    assert len(arrays["test_images"]) == 16
    assert arrays["train_labels"].shape == (32, 1)


def test_load_split_arrays_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(DataError, match="not found"):
        load_split_arrays(tmp_path, "pneumoniamnist")


def test_load_split_arrays_rejects_unknown_dataset(tmp_path) -> None:
    with pytest.raises(DataError, match="Unknown dataset"):
        load_split_arrays(tmp_path, "chestmnist")


def test_load_split_arrays_rejects_label_out_of_range(tmp_path) -> None:
    path = tmp_path / "pneumoniamnist.npz"
    np.savez(
        path,
        train_images=np.zeros((4, 28, 28), dtype=np.uint8),
        train_labels=np.array([[2], [0], [1], [0]]),
        val_images=np.zeros((2, 28, 28), dtype=np.uint8),
        val_labels=np.zeros((2, 1)),
        test_images=np.zeros((2, 28, 28), dtype=np.uint8),
        test_labels=np.zeros((2, 1)),
    )
    with pytest.raises(DataError, match="out of range"):
        load_split_arrays(tmp_path, "pneumoniamnist")


def test_compute_channel_stats_grayscale() -> None:
    images = np.full((10, 28, 28), 128, dtype=np.uint8)
    mean, std = compute_channel_stats(images)
    assert mean.shape == (1,)
    assert mean[0] == pytest.approx(128 / 255, abs=1e-3)


def test_dataloader_shapes_and_normalization(
    synthetic_pneumonia, smoke_config_factory
) -> None:
    cfg = smoke_config_factory()
    bundle = build_dataloaders(cfg)
    assert bundle.num_classes == 2
    assert bundle.in_channels == 1
    images, labels = next(iter(bundle.train))
    assert images.shape == (16, 1, 28, 28)
    assert labels.dtype == torch.int64
    # Normalized batches have roughly zero mean per channel.
    assert images.mean() == pytest.approx(0.0, abs=0.2)


def test_resize_changes_spatial_size(synthetic_pneumonia, smoke_config_factory) -> None:
    cfg = smoke_config_factory()
    cfg.data.image_size = 64
    bundle = build_dataloaders(cfg)
    images, _ = next(iter(bundle.val))
    assert images.shape == (16, 1, 64, 64)


def test_train_config_validation_catches_typo(synthetic_pneumonia) -> None:
    cfg = ExperimentConfig(
        data=DataConfig(dataset="pneumoniamnist", data_dir=str(synthetic_pneumonia))
    )
    cfg.loss.name = "mse"
    with pytest.raises(ValueError, match="loss.name"):
        cfg.validate()


def test_yaml_roundtrip(tmp_path, smoke_config_factory) -> None:
    cfg = smoke_config_factory()
    path = tmp_path / "cfg.yaml"
    cfg.save_yaml(path)
    loaded = ExperimentConfig.from_yaml(path)
    assert loaded == cfg
