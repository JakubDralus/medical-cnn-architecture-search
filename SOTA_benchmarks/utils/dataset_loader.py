from __future__ import annotations

from typing import Any, Dict, Type

import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms


def _compute_class_weights(dataset, label_type, num_classes) -> torch.Tensor | None:
    """Compute class weights for CE or positive weights for BCE."""
    if not hasattr(dataset, "labels"):
        print("Warning: Dataset does not have 'labels' attribute, cannot compute loss weights.")
        return None
    
    labels = dataset.labels
    
    if label_type == "multi_class": # Cross-entropy
        labels = labels.squeeze()
        class_counts = np.bincount(labels, minlength=num_classes)
        class_counts = np.maximum(class_counts, 1)  # avoid div by zero
        total_samples = len(labels)
        class_weights = total_samples / (num_classes * class_counts)
        return torch.tensor(class_weights, dtype=torch.float32)
    else:  # BCE - multi-label
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        pos_counts = labels.sum(axis=0)
        neg_counts = len(labels) - pos_counts
        pos_counts = np.maximum(pos_counts, 1)  # avoid div by zero
        pos_weights = neg_counts / pos_counts
        return torch.tensor(pos_weights, dtype=torch.float32)


def create_medmnist_dataloaders(
    medmnist_class: Type,
    label_type: str["multi_class", "multi_label"],
    medmnist_image_size: int = 128,
    image_size: int = 224,
    batch_size: int = 128,
    verbose: bool = True,
    with_weights: bool = False,
) -> Dict[str, Any]:
    """Create MedMNIST datasets and loaders with standard ResNet-style preprocessing."""
    
    train_dataset = medmnist_class(split="train", download=True, size=medmnist_image_size)
    val_dataset = medmnist_class(split="val", download=True, size=medmnist_image_size)
    test_dataset = medmnist_class(split="test", download=True, size=medmnist_image_size)
    
    resize = transforms.Resize((image_size, image_size))
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    gray_to_rgb = transforms.Lambda(lambda x: x.repeat(3, 1, 1))
    n_channels = val_dataset.info['n_channels']

    train_transform = transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        gray_to_rgb if n_channels == 1 else transforms.Lambda(lambda x: x),
        normalize,
    ])

    eval_transform = transforms.Compose([
        resize,
        transforms.ToTensor(),
        gray_to_rgb if n_channels == 1 else transforms.Lambda(lambda x: x),
        normalize,
    ])

    train_dataset.transform = train_transform
    val_dataset.transform = eval_transform
    test_dataset.transform = eval_transform

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False)

    num_classes = len(train_dataset.info["label"])
    
    class_weights = _compute_class_weights(train_dataset, label_type, num_classes) if with_weights else None

    if verbose:
        class_labels_map = train_dataset.info["label"]
        class_names = [class_labels_map[str(i)] for i in range(num_classes)]

        print("Dataset configuration")
        print(val_dataset)

        print("\nTrain label distribution")
        train_labels = np.asarray(train_dataset.labels).reshape(-1)
        label_counts = np.bincount(train_labels, minlength=num_classes)
        for i, count in enumerate(label_counts):
            class_name = class_names[i]
            print(f"- Class {i} ({class_name}): {int(count)}")
        
        if with_weights:
            print("\nClass weights for CE / positive weights for BCE:")
            for i, weight in enumerate(class_weights):
                class_name = class_names[i]
                print(f"- Class {i} ({class_name}): {weight:.4f}")

    return {
        # "train_dataset": train_dataset,
        # "val_dataset": val_dataset,
        # "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "num_classes": num_classes,
        "class_weights": class_weights
    }
