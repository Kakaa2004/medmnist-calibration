"""Shared utilities: seeding, device selection, logging and environment info."""

from __future__ import annotations

import logging
import os
import platform
import random
import subprocess
import sys

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible experiments.

    Note: some CUDA operators stay non-deterministic at hardware level, so the
    reproducibility target is "same pipeline and statistical conclusion", not
    "bit-identical numbers".
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve the compute device.

    Args:
        preference: ``auto``, ``cuda`` or ``cpu``.

    Returns:
        A torch.device instance.

    Raises:
        ValueError: If CUDA is requested but unavailable.
    """
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device='cuda' but CUDA is not available")
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for CLI runs."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def get_git_commit() -> str:
    """Return the current git commit hash, or 'unknown' outside a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def collect_environment_info(device: torch.device) -> dict[str, str]:
    """Collect environment metadata that must accompany every experiment.

    Records exact dependency versions for every package the results depend
    on, plus hardware and git state, so any run can be traced back to its
    software environment.

    Args:
        device: The device the experiment runs on.

    Returns:
        Dictionary with Python/PyTorch/CUDA/GPU/dependency information.
    """
    gpu_name = "n/a"
    gpu_total_memory = "n/a"
    if device.type == "cuda":
        index = device.index or 0
        gpu_name = torch.cuda.get_device_name(index)
        gpu_total_memory = f"{_cuda_total_memory(index)}"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": _package_version("torchvision"),
        "numpy": np.__version__,
        "medmnist": _package_version("medmnist"),
        "scikit_learn": _package_version("scikit-learn"),
        "pandas": _package_version("pandas"),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "device": str(device),
        "gpu": gpu_name,
        "gpu_total_memory_bytes": gpu_total_memory,
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
    }


def _package_version(name: str) -> str:
    """Return the installed version of a package, or 'not-installed'."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _cuda_total_memory(index: int) -> int:
    """Return CUDA memory in bytes, including on virtualized GPU drivers.

    Some container drivers report ``total_memory == 0`` through the device
    properties API even though a GPU is usable. ``mem_get_info`` still reports
    the real capacity there, so use it only as a fallback.
    """
    total = int(torch.cuda.get_device_properties(index).total_memory)
    if total <= 0:
        total = int(torch.cuda.mem_get_info(index)[1])
    return total


def get_git_dirty() -> str:
    """Return 'true' when the working tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return str(bool(result.stdout.strip()))
