"""Dataset specifications and registry for MedMNIST datasets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Immutable specification for a single MedMNIST dataset.

    Attributes:
        name:           Short identifier, e.g. ``'octmnist'``.
        medmnist_class: Class name inside the ``medmnist`` package, e.g. ``'OCTMNIST'``.
        task_type:      ``'multi-class'`` or ``'multi-label'``.
        in_channels:    Native number of image channels (1 = grayscale, 3 = RGB).
        num_classes:    Number of target classes / labels.
        loss_type:      ``'cross_entropy'`` or ``'bce_with_logits'``.
        use_loss_weights: Whether loss function should use loss weights for this dataset.
    """

    name: str
    medmnist_class: str
    task_type: str
    in_channels: int
    num_classes: int
    loss_type: str
    use_loss_weights: bool


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "octmnist": DatasetSpec(
        name="octmnist",
        medmnist_class="OCTMNIST",
        task_type="multi-class",
        in_channels=1,          # grayscale → converted to RGB in transforms
        num_classes=4,
        loss_type="cross_entropy",
        use_loss_weights=True,
    ),
    "pathmnist": DatasetSpec(
        name="pathmnist",
        medmnist_class="PathMNIST",
        task_type="multi-class",
        in_channels=3,          # native RGB
        num_classes=9,
        loss_type="cross_entropy",
        use_loss_weights=False,
    ),
    "chestmnist": DatasetSpec(
        name="chestmnist",
        medmnist_class="ChestMNIST",
        task_type="multi-label",
        in_channels=1,          # grayscale chest X-rays
        num_classes=14,
        loss_type="bce_with_logits",
        use_loss_weights=True,
    ),
}
