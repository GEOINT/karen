"""
Tests for karen.models — Model registry and architecture builders.

All tests run without network access or GPU.  Architecture builders
are called with ``encoder_weights=None`` to skip ImageNet downloads.
Weight loading is mocked to avoid requiring real SpaceNet weights.

Author
------
Steven Siebert

License
-------
MIT License
Copyright (c) 2025
See LICENSE file for full text.

Created
-------
2026-02-12
"""

from __future__ import annotations

from pathlib import Path

import torch

from karen.config import KarenConfig
from karen.models.architectures import (
    build_sn2_model,
    build_sn4_model,
    build_sn7_model,
)
from karen.models.registry import ModelRegistry

# ── Registry tests ──────────────────────────────────────────────────


def test_list_available():
    """Registry lists all three SpaceNet models."""
    config = KarenConfig()
    registry = ModelRegistry(config)
    assert registry.list_available() == [
        "sn2_resnet34",
        "sn4_densenet161",
        "sn7_hrnet",
    ]


def test_is_cached_false(tmp_path: Path):
    """is_cached returns False when weights directory is empty."""
    config = KarenConfig(weights_dir=tmp_path / "weights")
    registry = ModelRegistry(config)
    assert registry.is_cached("sn4_densenet161") is False
    assert registry.is_cached("sn7_hrnet") is False


def test_is_cached_false_sn2(tmp_path: Path):
    """is_cached always returns False for SN2 (no pretrained weights)."""
    config = KarenConfig(weights_dir=tmp_path / "weights")
    registry = ModelRegistry(config)
    assert registry.is_cached("sn2_resnet34") is False


def test_validate_model_name():
    """Registry rejects unknown model names."""
    config = KarenConfig()
    registry = ModelRegistry(config)
    try:
        registry.is_cached("nonexistent_model")
        raise AssertionError("Expected ValueError")  # noqa: TRY301
    except ValueError:
        pass


# ── Architecture shape tests ───────────────────────────────────────


def test_build_sn2_model():
    """SN2: (1,3,512,512) input -> (1,1,512,512) output."""
    model = build_sn2_model(encoder_weights=None)
    model.eval()
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 512, 512)


def test_build_sn4_model():
    """SN4: (1,3,512,512) input -> (1,3,512,512) output."""
    model = build_sn4_model(encoder_weights=None)
    model.eval()
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 512, 512)


def test_build_sn7_model():
    """SN7: (1,4,512,512) input -> (1,1,512,512) output."""
    model = build_sn7_model(encoder_weights=None)
    model.eval()
    x = torch.randn(1, 4, 512, 512)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 512, 512)
