"""Data loading for MedMNIST-style ``.npz`` files.

The official train/val/test splits stored in the MedMNIST archives are used
as-is; no sample ever moves between splits. Normalization statistics are
computed on the training split only, so no test information leaks into
training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset

from medcalib.config import ExperimentConfig

LOGGER = logging.getLogger(__name__)

#: Registry of supported MedMNIST subsets.
DATASETS: dict[str, dict[str, object]] = {
    "pneumoniamnist": {
        "num_classes": 2,
        "task": "binary",
        "channels": 1,
        "description": "PneumoniaMNIST, binary chest X-ray classification",
    },
    "dermamnist": {
        "num_classes": 7,
        "task": "multiclass",
        "channels": 3,
        "description": "DermaMNIST, 7-class dermatoscope classification",
    },
}

EXPECTED_KEYS = (
    "train_images",
    "val_images",
    "test_images",
    "train_labels",
    "val_labels",
    "test_labels",
)


class DataError(RuntimeError):
    """Raised when the dataset archive is missing or malformed."""


def npz_path(data_dir: str | Path, dataset: str) -> Path:
    """Return the expected ``.npz`` archive path for a dataset."""
    return Path(data_dir) / f"{dataset}.npz"


def load_split_arrays(data_dir: str | Path, dataset: str) -> dict[str, np.ndarray]:
    """Load and validate the MedMNIST ``.npz`` archive.

    Args:
        data_dir: Directory that contains ``<dataset>.npz``.
        dataset: Dataset name, must be a key of ``DATASETS``.

    Returns:
        Mapping from split keys to image/label arrays.

    Raises:
        DataError: If the archive or any expected key is missing, or shapes
            are inconsistent.
    """
    if dataset not in DATASETS:
        supported = ", ".join(sorted(DATASETS))
        raise DataError(f"Unknown dataset '{dataset}'. Supported datasets: {supported}")
    archive = npz_path(data_dir, dataset)
    if not archive.exists():
        raise DataError(
            f"Dataset archive not found: {archive}. Run scripts/download_data.py first."
        )
    with np.load(archive) as payload:
        arrays = {key: payload[key] for key in payload.files}
    missing = [key for key in EXPECTED_KEYS if key not in arrays]
    if missing:
        raise DataError(f"{archive.name} is missing keys: {missing}")
    splits = ("train", "val", "test")
    for split in splits:
        images = arrays[f"{split}_images"]
        labels = arrays[f"{split}_labels"]
        if images.ndim not in (3, 4):
            raise DataError(
                f"{split}_images must be (n, 28, 28) or (n, 28, 28, c), "
                f"got shape {images.shape}"
            )
        if labels.ndim != 2 or labels.shape[1] != 1:
            raise DataError(f"{split}_labels must be (n, 1), got shape {labels.shape}")
        if len(images) != len(labels):
            raise DataError(f"{split}: {len(images)} images but {len(labels)} labels")
    num_classes = int(DATASETS[dataset]["num_classes"])
    for split in splits:
        max_label = int(arrays[f"{split}_labels"].max())
        if max_label >= num_classes:
            raise DataError(
                f"{split}: label {max_label} out of range for {num_classes} classes"
            )
    LOGGER.info(
        "Loaded %s: train=%d val=%d test=%d",
        dataset,
        len(arrays["train_images"]),
        len(arrays["val_images"]),
        len(arrays["test_images"]),
    )
    return arrays


def compute_channel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean/std on the training images only.

    Args:
        images: uint8 array of shape ``(n, 28, 28)`` or ``(n, 28, 28, c)``.

    Returns:
        ``(mean, std)`` arrays of shape ``(c,)`` in [0, 1] pixel scale.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(images))
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(1)
    else:
        tensor = tensor.permute(0, 3, 1, 2)
    scaled = tensor.float().div(255.0)
    mean = scaled.mean(dim=(0, 2, 3))
    std = scaled.std(dim=(0, 2, 3)).clamp_min(1e-6)
    return mean.numpy(), std.numpy()


class MedMNISTDataset(Dataset):
    """In-memory MedMNIST split with optional resizing and normalization.

    Attributes:
        images: uint8 tensor of shape ``(n, c, size, size)``.
        labels: int64 tensor of shape ``(n,)``.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        image_size: int,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        """Store resized uint8 images plus normalization statistics.

        Args:
            images: uint8 array ``(n, 28, 28)`` or ``(n, 28, 28, c)``.
            labels: int array ``(n, 1)`` with class indices.
            image_size: Target spatial size (28 keeps the native size).
            mean: Per-channel mean computed on the training split.
            std: Per-channel std computed on the training split.
        """
        tensor = torch.from_numpy(np.ascontiguousarray(images))
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
        else:
            tensor = tensor.permute(0, 3, 1, 2)
        if image_size != 28:
            resized = F.interpolate(
                tensor.float(),
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            )
            tensor = resized.round().clamp_(0, 255).to(torch.uint8)
        self.images = tensor
        self.labels = torch.from_numpy(
            np.ascontiguousarray(labels, dtype=np.int64)
        ).squeeze(-1)
        self.mean = torch.from_numpy(mean.astype(np.float32))
        self.std = torch.from_numpy(std.astype(np.float32))

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return one normalized image tensor and its integer label."""
        image = self.images[index].float().div(255.0)
        image = (image - self.mean[:, None, None]) / self.std[:, None, None]
        return image, int(self.labels[index])


@dataclass
class DataBundle:
    """Loaders plus dataset metadata shared by training and evaluation."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    num_classes: int
    in_channels: int
    task: str


def build_dataloaders(cfg: ExperimentConfig) -> DataBundle:
    """Build the three split loaders from the configuration.

    Args:
        cfg: Experiment configuration.

    Returns:
        A :class:`DataBundle` with train/val/test loaders.

    Raises:
        DataError: If the dataset archive is missing or malformed.
    """
    arrays = load_split_arrays(cfg.data.data_dir, cfg.data.dataset)
    info = DATASETS[cfg.data.dataset]
    num_classes = int(info["num_classes"])
    in_channels = int(info["channels"])
    mean, std = compute_channel_stats(arrays["train_images"])
    LOGGER.info("Train-split channel mean=%s std=%s", mean, std)

    def make_loader(split: str, shuffle: bool) -> DataLoader:
        dataset = MedMNISTDataset(
            images=arrays[f"{split}_images"],
            labels=arrays[f"{split}_labels"],
            image_size=cfg.data.image_size,
            mean=mean,
            std=std,
        )
        return DataLoader(
            dataset,
            batch_size=cfg.data.batch_size,
            shuffle=shuffle,
            num_workers=cfg.data.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return DataBundle(
        train=make_loader("train", shuffle=True),
        val=make_loader("val", shuffle=False),
        test=make_loader("test", shuffle=False),
        num_classes=num_classes,
        in_channels=in_channels,
        task=str(info["task"]),
    )
