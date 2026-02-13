# -*- coding: utf-8 -*-
"""
Model Registry — Download, cache, and load SpaceNet model weights.

Manages the lifecycle of SpaceNet pretrained weights: downloading from
public S3 buckets, verifying local cache, and loading into the correct
PyTorch architecture for inference.

Dependencies
------------
torch
structlog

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

import subprocess
from pathlib import Path

import structlog
import torch
import torch.nn as nn

from karen.config import KarenConfig
from karen.models.architectures import (
    build_sn2_model,
    build_sn4_model,
    build_sn7_model,
)

log = structlog.get_logger()

_MODEL_META: dict[str, dict] = {
    "sn2_resnet34": {
        "builder": build_sn2_model,
        "weight_subdir": "sn2",
        "has_pretrained": False,
        "s3_prefix": None,
    },
    "sn4_densenet161": {
        "builder": build_sn4_model,
        "weight_subdir": "sn4",
        "has_pretrained": True,
        "s3_prefix": (
            "s3://spacenet-dataset/spacenet-model-weights/spacenet-4/"
        ),
    },
    "sn7_hrnet": {
        "builder": build_sn7_model,
        "weight_subdir": "sn7",
        "has_pretrained": True,
        "s3_prefix": (
            "s3://spacenet-dataset/spacenet-model-weights/spacenet-7/"
        ),
    },
}


class ModelRegistry:
    """Manages SpaceNet model weight download, caching, and loading."""

    AVAILABLE_MODELS = ["sn2_resnet34", "sn4_densenet161", "sn7_hrnet"]

    def __init__(self, config: KarenConfig) -> None:
        self._config = config
        self._weights_dir = Path(config.weights_dir)

    def list_available(self) -> list[str]:
        """Return list of available model names."""
        return list(self.AVAILABLE_MODELS)

    def is_cached(self, model_name: str) -> bool:
        """Check if weight files exist locally for the given model."""
        self._validate_model_name(model_name)
        meta = _MODEL_META[model_name]
        if not meta["has_pretrained"]:
            return False
        weight_dir = self._weights_dir / meta["weight_subdir"]
        if not weight_dir.exists():
            return False
        return any(weight_dir.glob("*.pth"))

    def download(self, model_name: str) -> Path:
        """Download pretrained weights from S3.

        Parameters
        ----------
        model_name : str
            One of :attr:`AVAILABLE_MODELS`.

        Returns
        -------
        Path
            Local directory containing the weight files.
        """
        self._validate_model_name(model_name)
        meta = _MODEL_META[model_name]
        weight_dir = self._weights_dir / meta["weight_subdir"]

        if not meta["has_pretrained"]:
            log.info(
                "no_pretrained_weights",
                model=model_name,
                msg="No pretrained weights available; train from scratch.",
            )
            return weight_dir

        if self.is_cached(model_name):
            log.info("weights_cached", model=model_name, path=str(weight_dir))
            return weight_dir

        weight_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "aws", "s3", "cp",
            "--no-sign-request",
            "--recursive",
            meta["s3_prefix"],
            str(weight_dir),
        ]
        log.info(
            "downloading_weights", model=model_name, s3=meta["s3_prefix"],
        )
        subprocess.run(cmd, check=True)
        log.info("download_complete", model=model_name, path=str(weight_dir))
        return weight_dir

    def load(self, model_name: str) -> nn.Module:
        """Build model architecture and load pretrained weights.

        Parameters
        ----------
        model_name : str
            One of :attr:`AVAILABLE_MODELS`.

        Returns
        -------
        nn.Module
            Model in eval mode with pretrained weights loaded (if available).

        Raises
        ------
        FileNotFoundError
            If pretrained weights are expected but not found locally.
        ValueError
            If *model_name* is not recognized.
        """
        self._validate_model_name(model_name)
        meta = _MODEL_META[model_name]
        model = meta["builder"]()

        if meta["has_pretrained"]:
            weight_dir = self._weights_dir / meta["weight_subdir"]
            pth_files = sorted(weight_dir.glob("*.pth"))
            if not pth_files:
                msg = f"No weight files found in {weight_dir}"
                raise FileNotFoundError(msg)
            weight_path = pth_files[0]
            log.info(
                "loading_weights", model=model_name, path=str(weight_path),
            )
            state_dict = torch.load(
                weight_path, map_location="cpu", weights_only=True,
            )
            model.load_state_dict(state_dict)
        else:
            log.info(
                "no_pretrained_weights",
                model=model_name,
                msg="Returning untrained model.",
            )

        model.eval()
        return model

    def _validate_model_name(self, model_name: str) -> None:
        """Raise ValueError if *model_name* is not recognized."""
        if model_name not in _MODEL_META:
            msg = (
                f"Unknown model '{model_name}'. "
                f"Available: {self.AVAILABLE_MODELS}"
            )
            raise ValueError(msg)
