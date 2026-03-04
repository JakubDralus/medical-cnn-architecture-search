"""Pretrained reference models from torchvision.

These models are used as baselines for comparison against the custom
searched architecture. They are loaded with ImageNet pretrained weights
and adapted to the target num_classes.
"""

from __future__ import annotations

import torch.nn as nn
import torchvision.models as models


def build_reference_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Load a pretrained torchvision model and adapt it to target num_classes.

    Parameters
    ----------
    model_name : str
        Name of the model architecture. Supported: ``'resnet18'``, ``'resnet50'``,
        ``'efficientnet_b0'``, ``'densenet121'``, ``'vgg16'``.
    num_classes : int
        Number of output classes. The final classification layer is replaced
        to output this many classes.
    pretrained : bool, optional
        If ``True``, load ImageNet pretrained weights (default: ``True``).

    Returns
    -------
    nn.Module
        Adapted model ready for training/evaluation.

    Example
    -------
    >>> model = build_reference_model('resnet18', num_classes=4, pretrained=True)
    >>> print(model)
    """

    # --- ResNet variants ---
    if model_name == "resnet18":
        model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    elif model_name == "resnet50":
        model = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    # --- EfficientNet ---
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights="IMAGENET1K_V1" if pretrained else None
        )
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    # --- DenseNet ---
    elif model_name == "densenet121":
        model = models.densenet121(
            weights="IMAGENET1K_V1" if pretrained else None
        )
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    # --- VGG ---
    elif model_name == "vgg16":
        model = models.vgg16(weights="IMAGENET1K_V1" if pretrained else None)
        # VGG classifier is nn.Sequential with (Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model

    else:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Supported: resnet18, resnet50, efficientnet_b0, densenet121, vgg16"
        )


REFERENCE_MODELS = [
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "densenet121",
    "vgg16",
]
"""List of available reference model names."""
