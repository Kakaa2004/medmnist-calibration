"""Training loop with validation-based model selection and checkpointing."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from medcalib import metrics as M
from medcalib.config import SELECT_METRIC_LOWER_IS_BETTER, ExperimentConfig
from medcalib.data import DataBundle
from medcalib.losses import compute_loss
from medcalib.model import build_model, count_parameters
from medcalib.utils import (
    collect_environment_info,
    resolve_device,
    seed_everything,
)

LOGGER = logging.getLogger(__name__)


def collect_logits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader, returning raw float64 logits and labels.

    Raw logits are the currency of temperature scaling; softmax probabilities
    lose information in the tails (probabilities underflow to 0), so
    evaluation must never reconstruct logits from probabilities.
    """
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            all_logits.append(logits.cpu().numpy().astype(np.float64))
            all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def collect_probs(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader, returning probabilities and labels."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def split_metrics(
    y_true: np.ndarray, probs: np.ndarray, num_classes: int, bins: int
) -> dict[str, float]:
    """Compute the standard metric set for one split's probabilities."""
    y_pred = probs.argmax(axis=1)
    ece, _ = M.ece_with_bins(y_true, probs, n_bins=bins)
    return {
        "accuracy": M.accuracy(y_true, y_pred),
        "macro_f1": M.macro_f1(y_true, y_pred, num_classes),
        "auroc": M.auroc(y_true, probs, num_classes),
        "nll": M.nll(y_true, probs),
        "brier": M.brier_score(y_true, probs, num_classes),
        "ece": ece,
    }


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    cfg: ExperimentConfig,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Run one optimization epoch and return the mean training loss."""
    model.train()
    scaler = torch.amp.GradScaler(
        device.type, enabled=cfg.train.amp and device.type == "cuda"
    )
    total_loss = 0.0
    batches = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, enabled=cfg.train.amp and device.type == "cuda"
        ):
            logits = model(images)
            output = compute_loss(logits, labels, cfg.loss)
        scaler.scale(output.loss).backward()
        if cfg.train.grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(output.loss.detach().item())
        batches += 1
    return total_loss / max(batches, 1)


def metric_is_better(candidate: float, best: float, metric: str) -> bool:
    """Compare a candidate validation metric against the best so far."""
    if SELECT_METRIC_LOWER_IS_BETTER.get(metric, False):
        return candidate < best
    return candidate > best


def initial_best_metric(metric: str) -> float:
    """Return the neutral starting value for a selection metric's direction."""
    lower_is_better = SELECT_METRIC_LOWER_IS_BETTER.get(metric, False)
    return float("inf") if lower_is_better else float("-inf")


def run_dir_for(cfg: ExperimentConfig) -> Path:
    """Return the output directory for this experiment and seed."""
    return Path(cfg.output_root) / cfg.experiment_name / f"seed{cfg.seed}"


def run_training(cfg: ExperimentConfig) -> Path:
    """Train the configured model and save artifacts to its run directory.

    Model selection and early stopping use the validation split only; the
    test split is left untouched here.

    Args:
        cfg: Experiment configuration (``validate()`` is called first).

    Returns:
        The run directory containing ``best.pt``, ``history.json`` and
        ``run_meta.json``.
    """
    cfg.validate()
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(run_dir / "config.yaml")

    bundle = _build_bundle(cfg)
    model = build_model(cfg.model, bundle.in_channels, bundle.num_classes).to(device)
    LOGGER.info(
        "Model %s: %d trainable parameters on %s",
        cfg.model.arch,
        count_parameters(model),
        device,
    )
    optimizer = _build_optimizer(cfg.train.optimizer, model.parameters(), cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    history: list[dict[str, float | int]] = []
    best_metric = initial_best_metric(cfg.train.select_metric)
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = train_one_epoch(model, bundle.train, device, cfg, optimizer)
        val_probs, val_labels = collect_probs(model, bundle.val, device)
        val_metrics = split_metrics(
            val_labels,
            val_probs,
            bundle.num_classes,
            cfg.eval.ece_bins,
        )
        if scheduler is not None:
            scheduler.step()
        entry: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(entry)
        LOGGER.info(
            "epoch %03d | train_loss=%.4f | val_nll=%.4f val_ece=%.4f "
            "val_acc=%.4f val_auc=%.4f",
            epoch,
            train_loss,
            val_metrics["nll"],
            val_metrics["ece"],
            val_metrics["accuracy"],
            val_metrics["auroc"],
        )
        candidate = float(entry[cfg.train.select_metric])
        if metric_is_better(candidate, best_metric, cfg.train.select_metric):
            best_metric = candidate
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": (scheduler.state_dict() if scheduler else None),
                    "epoch": epoch,
                    "seed": cfg.seed,
                    "select_metric": cfg.train.select_metric,
                    "select_value": candidate,
                    "config": cfg.to_dict(),
                },
                run_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.train.early_stopping_patience:
                LOGGER.info("Early stopping at epoch %d", epoch)
                break

    elapsed = time.perf_counter() - started
    _write_meta(cfg, run_dir, device, bundle, elapsed, len(history))
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    LOGGER.info("Training done in %.1fs; best dir: %s", elapsed, run_dir)
    return run_dir


def _build_bundle(cfg: ExperimentConfig) -> DataBundle:
    """Import here to keep the module import side-effect free."""
    from medcalib.data import build_dataloaders

    return build_dataloaders(cfg)


def _build_optimizer(
    name: str, parameters, cfg: ExperimentConfig
) -> torch.optim.Optimizer:
    """Create the configured optimizer."""
    if name == "adamw":
        return torch.optim.AdamW(
            parameters, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
    return torch.optim.SGD(
        parameters,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        momentum=0.9,
    )


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: ExperimentConfig):
    """Create the configured LR scheduler or None."""
    if cfg.train.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.train.epochs
        )
    return None


def _write_meta(
    cfg: ExperimentConfig,
    run_dir: Path,
    device: torch.device,
    bundle: DataBundle,
    elapsed: float,
    epochs_run: int,
) -> None:
    """Persist environment info and the selected metric for traceability."""
    meta = {
        "experiment_name": cfg.experiment_name,
        "seed": cfg.seed,
        "epochs_run": epochs_run,
        "select_metric": cfg.train.select_metric,
        "select_value": best_select_value(run_dir),
        "train_seconds": elapsed,
        "num_classes": bundle.num_classes,
        "task": bundle.task,
        "environment": collect_environment_info(device),
        "config": cfg.to_dict(),
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )


def best_select_value(run_dir: Path) -> float:
    """Read the best select-metric value from the checkpoint if present."""
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        return float("nan")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    return float(checkpoint.get("select_value", float("nan")))
