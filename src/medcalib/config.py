"""Experiment configuration.

All variable parameters (dataset, batch size, learning rate, seed, ...) live in
a YAML file and are loaded into :class:`ExperimentConfig`. No magic numbers are
scattered through the training code.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_LOSSES = ("ce", "focal", "bsce_gra")
VALID_ARCHS = ("smallcnn", "resnet18")
VALID_OPTIMIZERS = ("adamw", "sgd")
VALID_SCHEDULERS = ("cosine", "none")

# Validation metrics and their optimisation direction. Keys must match the
# ``val_`` prefixed entries written into the training history.
SELECT_METRIC_LOWER_IS_BETTER = {
    "val_nll": True,
    "val_brier": True,
    "val_ece": True,
    "val_accuracy": False,
    "val_auroc": False,
    "val_macro_f1": False,
}


@dataclass
class DataConfig:
    """Dataset and loader settings."""

    dataset: str = "pneumoniamnist"
    data_dir: str = "data"
    image_size: int = 64
    batch_size: int = 128
    num_workers: int = 0


@dataclass
class ModelConfig:
    """Backbone settings."""

    arch: str = "smallcnn"
    pretrained: bool = False


@dataclass
class LossConfig:
    """Loss settings.

    ``bsce_*`` parameters follow the weight family used by the official
    BSCE-GRA code (``Jinxu-Lin/BSCE-GRA``): the per-sample weight is
    ``||y_onehot - p||_p ** gamma``.  The training entry point's defaults,
    and therefore this configuration default, are ``norm_order=1`` and
    ``gamma=1``.  The Brier-weighted version uses ``norm_order=2`` and
    ``gamma=2``; ``gamma=4`` squares that weight and is retained only as an
    explicit sensitivity arm, not as a default.

    ``bsce_normalize`` (batch-mean weight normalisation) and
    ``bsce_weight_floor`` (minimum weight) do NOT exist in the official
    implementation; they are optional ablation variants and default to off.
    """

    name: str = "ce"
    focal_gamma: float = 2.0
    bsce_norm_order: float = 1.0
    bsce_gamma: float = 1.0
    bsce_normalize: bool = False
    bsce_weight_floor: float = 0.0


@dataclass
class TrainConfig:
    """Optimization settings. Model selection uses the validation split only."""

    epochs: int = 30
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    early_stopping_patience: int = 8
    select_metric: str = "val_nll"
    amp: bool = False
    grad_clip: float = 5.0


@dataclass
class EvalConfig:
    """Evaluation settings. Temperature is fitted on the validation split."""

    temperature_scaling: bool = True
    ece_bins: int = 15
    coverage_targets: list[float] = field(default_factory=lambda: [0.8, 0.9, 1.0])


@dataclass
class ExperimentConfig:
    """Top-level configuration for one experiment run."""

    experiment_name: str = "pneumoniamnist_ce"
    seed: int = 42
    device: str = "auto"
    output_root: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load a configuration from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            Parsed configuration object.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        with yaml_path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        """Build the nested dataclass tree from a plain dictionary."""
        hints = typing.get_type_hints(cls)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        nested: dict[str, Any] = {}
        for key, value in raw.items():
            hint = hints[key]
            if dataclasses.is_dataclass(hint) and isinstance(value, dict):
                nested[key] = hint(**value)
            else:
                nested[key] = value
        return cls(**nested)

    def to_dict(self) -> dict[str, Any]:
        """Return the full configuration as a JSON-serializable dictionary."""
        return dataclasses.asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        """Dump the configuration next to the experiment outputs."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)

    def validate(self) -> None:
        """Check enum-like fields and fail fast on typos.

        Raises:
            ValueError: If any field holds an unsupported value.
        """
        if self.loss.name not in VALID_LOSSES:
            raise ValueError(f"loss.name must be one of {VALID_LOSSES}")
        if self.model.arch not in VALID_ARCHS:
            raise ValueError(f"model.arch must be one of {VALID_ARCHS}")
        if self.train.optimizer not in VALID_OPTIMIZERS:
            raise ValueError(f"train.optimizer must be one of {VALID_OPTIMIZERS}")
        if self.train.scheduler not in VALID_SCHEDULERS:
            raise ValueError(f"train.scheduler must be one of {VALID_SCHEDULERS}")
        if self.image_size_invalid():
            raise ValueError("data.image_size must be a positive multiple of 4")
        if self.train.select_metric not in SELECT_METRIC_LOWER_IS_BETTER:
            raise ValueError(
                "train.select_metric must be one of "
                f"{sorted(SELECT_METRIC_LOWER_IS_BETTER)}"
            )
        if self.train.epochs <= 0:
            raise ValueError("train.epochs must be positive")
        if self.data.batch_size <= 0:
            raise ValueError("data.batch_size must be positive")
        if self.data.dataset not in ("pneumoniamnist", "dermamnist"):
            raise ValueError(
                "data.dataset must be 'pneumoniamnist' or 'dermamnist', "
                f"got '{self.data.dataset}'"
            )
        for target in self.eval.coverage_targets:
            if not 0 < target <= 1:
                raise ValueError(
                    f"eval.coverage_targets entries must be in (0, 1], got {target}"
                )
        if self.eval.ece_bins <= 0:
            raise ValueError("eval.ece_bins must be positive")
        if self.loss.name == "bsce_gra":
            if self.loss.bsce_norm_order <= 0:
                raise ValueError("loss.bsce_norm_order must be positive")
            if self.loss.bsce_gamma <= 0:
                raise ValueError("loss.bsce_gamma must be positive")
            if not 0 <= self.loss.bsce_weight_floor < 1:
                raise ValueError(
                    "loss.bsce_weight_floor must be in [0, 1); 0 disables the floor"
                )

    def image_size_invalid(self) -> bool:
        """Return True when the configured image size is unusable."""
        size = self.data.image_size
        return size <= 0 or size % 4 != 0
