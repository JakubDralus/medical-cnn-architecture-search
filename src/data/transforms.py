"""Train / validation image transforms for MedMNIST datasets.

Notes
-----
* Custom-model transforms do **not** apply ImageNet normalisation.
  Reference (pretrained) models should use their own normalisation —
  that is handled separately in the reference-model pipeline.
* Grayscale → RGB conversion is applied when ``in_channels == 1`` so
  that every model always receives 3-channel inputs.
"""

from __future__ import annotations

from torchvision import transforms


def _grayscale_to_rgb() -> transforms.Lambda:
    return transforms.Lambda(lambda x: x.repeat(3, 1, 1))


def get_train_transforms(
    image_size: int = 224,
    in_channels: int = 3,
) -> transforms.Compose:
    """Build the training-time transform pipeline.

    Parameters
    ----------
    image_size : int
        Target spatial size (square).
    in_channels : int
        Native channel count of the dataset (1 or 3).
        If 1, a grayscale → RGB conversion is appended after ``ToTensor()``.
    """
    transform_list = [
        transforms.Resize((image_size, image_size)),
        # transforms.RandomHorizontalFlip(),
        # transforms.RandomVerticalFlip(),
        # transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
    ]
    if in_channels == 1:
        transform_list.append(_grayscale_to_rgb())

    return transforms.Compose(transform_list)


def get_val_transforms(
    image_size: int = 224,
    in_channels: int = 3,
) -> transforms.Compose:
    """Build the validation / test transform pipeline (no augmentation).

    Parameters
    ----------
    image_size : int
        Target spatial size (square).
    in_channels : int
        Native channel count of the dataset (1 or 3).
        If 1, a grayscale → RGB conversion is appended after ``ToTensor()``.
    """
    transform_list = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]
    if in_channels == 1:
        transform_list.append(_grayscale_to_rgb())

    return transforms.Compose(transform_list)
