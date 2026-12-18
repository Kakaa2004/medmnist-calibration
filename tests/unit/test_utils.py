"""Regression tests for run provenance metadata."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from medcalib import utils
from medcalib.utils import collect_environment_info


def test_sklearn_uses_distribution_name() -> None:
    """The import name ``sklearn`` is not the installed distribution name."""
    assert utils._package_version("scikit-learn") != "not-installed"


def test_cuda_total_memory_falls_back_to_mem_get_info(monkeypatch) -> None:
    """Virtualized drivers can expose zero via device properties."""
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=0),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (1024, 25_000))
    assert utils._cuda_total_memory(0) == 25_000


def test_environment_reports_real_names(monkeypatch) -> None:
    """Both previously invalid provenance fields must be populated."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=0),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (1024, 25_000))
    info = collect_environment_info(torch.device("cuda"))
    assert info["scikit_learn"] != "not-installed"
    assert info["gpu"] == "Test GPU"
    assert info["gpu_total_memory_bytes"] == "25000"
