# -*- coding: utf-8 -*-
"""
Model Architectures — SpaceNet challenge model builders.

Defines builder functions for the three SpaceNet models used in karen:
SN2 (U-Net/ResNet34), SN4 (U-Net/DenseNet161), and SN7 (U-Net/HRNet).
Architectures match the exact encoder/decoder configs used to train
the pretrained competition weights.

Dependencies
------------
torch
segmentation-models-pytorch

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

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_sn2_model(encoder_weights: str | None = "imagenet") -> nn.Module:
    """Build SN2 building detection model (U-Net with ResNet34 encoder).

    Parameters
    ----------
    encoder_weights : str | None
        Encoder pretraining weights. Use ``"imagenet"`` for production
        or ``None`` to skip download (testing).

    Returns
    -------
    nn.Module
        U-Net with 3-channel RGB input, 1-channel binary mask output.
    """
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
    )


def build_sn4_model(encoder_weights: str | None = "imagenet") -> nn.Module:
    """Build SN4 off-nadir model (U-Net with DenseNet161 encoder).

    Parameters
    ----------
    encoder_weights : str | None
        Encoder pretraining weights. Use ``"imagenet"`` for production
        or ``None`` to skip download (testing).

    Returns
    -------
    nn.Module
        U-Net with 3-channel RGB input, 3-channel output
        (body, separation, contour).
    """
    return smp.Unet(
        encoder_name="densenet161",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=3,
    )


def build_sn7_model(encoder_weights: str | None = "imagenet") -> nn.Module:
    """Build SN7 multi-temporal model (U-Net with HRNet-W48 encoder).

    Parameters
    ----------
    encoder_weights : str | None
        Encoder pretraining weights. Use ``"imagenet"`` for production
        or ``None`` to skip download (testing).

    Returns
    -------
    nn.Module
        U-Net with 4-channel RGBA input, 1-channel binary mask output.
    """
    return smp.Unet(
        encoder_name="tu-hrnet_w48",
        encoder_weights=encoder_weights,
        in_channels=4,
        classes=1,
    )
