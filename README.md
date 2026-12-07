# Medical CNN Architecture Search

An experimental deep learning project for designing compact convolutional neural networks for medical image classification. The repository combines reusable PyTorch architecture components, MedMNIST data-loading utilities, Optuna-based neural architecture search, and benchmark notebooks against common reference models.

The goal is to explore how much performance can be retained while reducing model size and compute cost - a practical concern for medical imaging workflows where inference speed, memory, and deployability matter.

## Highlights

- **Custom CNN search space** with plain, residual, Squeeze-and-Excitation, and CBAM attention blocks.
- **Optuna optimization loop** that samples architectures, trains them across MedMNIST datasets, tracks macro-AUC, and exports structured trial artifacts.
- **Dataset-aware loading pipeline** for OCTMNIST, PathMNIST, and ChestMNIST, including multi-class and multi-label loss handling.
- **Benchmark notebooks** comparing custom models against ResNet18, DenseNet121, EfficientNet-B0, and RegNetY-800MF.
- **Efficiency analysis** covering parameters, training time, GFLOPs, and task-level metrics.

## Project Structure

```text
.
|-- src/
|   |-- architecture/
|   |   |-- blocks.py        # Plain, residual, SE, and CBAM CNN blocks
|   |   |-- builder.py       # Builds a model from an ArchitectureConfig
|   |   `-- config.py        # Serializable architecture configuration
|   |-- data/
|   |   |-- registry.py      # MedMNIST dataset metadata
|   |   |-- transforms.py    # Train/validation image transforms
|   |   `-- medmnist_loader.py
|   `-- search/
|       |-- objective.py     # Optuna objective and training loop
|       |-- runner.py        # Study creation, resume, pruning, and export
|       |-- reporting.py     # CSV/JSON trial summaries
|       `-- metadata.py      # Reproducible study metadata
|-- SOTA_benchmarks/         # Reference-model notebooks and summaries
|-- scripts/                 # Exploratory notebooks
|-- model_search.ipynb       # Architecture-search workflow
|-- model_train.ipynb        # Final model training workflow
`-- features_numbers_table.md
```

## Search Space

Each trial samples a compact CNN architecture from these dimensions:

| Hyperparameter | Values |
| --- | --- |
| Stage blocks | 1-3 blocks per stage |
| Base channels | 32, 48, 64 |
| Channel growth | 1.0, 1.5, 2.0 |
| Kernel size | 3, 5 |
| Block type | plain, residual, SE, CBAM |
| Dropout | 0.0, 0.1, 0.2 |

The builder converts each sampled `ArchitectureConfig` into a PyTorch `nn.Sequential` model with:

1. A convolutional stem.
2. Three searchable feature-extraction stages.
3. Global average pooling, optional dropout, and a classification head.

## Datasets

The current registry supports three MedMNIST tasks:

| Dataset | Task | Channels | Classes | Loss |
| --- | --- | ---: | ---: | --- |
| OCTMNIST | Multi-class | 1 -> RGB | 4 | Cross entropy |
| PathMNIST | Multi-class | 3 | 9 | Cross entropy |
| ChestMNIST | Multi-label | 1 -> RGB | 14 | BCE with logits |

Grayscale datasets are converted to 3-channel tensors so the same architecture builder can be used across all tasks.

## Results Snapshot

The benchmark notebooks evaluate custom architectures against standard computer-vision baselines. A few representative findings from the included summaries:

| Dataset | Compact custom model | Parameters | GFLOPs | Reported F1 |
| --- | --- | ---: | ---: | ---: |
| ChestMNIST | `my_model_spec` | 297,294 | 0.038 | 0.1304 |
| OCTMNIST | `my_model_spec` | 906,772 | 0.079 | 0.8747 |
| PathMNIST | `my_model_spec` | 1,324,881 | 0.109 | 0.9125 |

These compact models are substantially smaller than the reference networks in the benchmark suite, while remaining competitive on several task metrics. Full metric tables are available in:

- [`SOTA_benchmarks/summary_all.md`](SOTA_benchmarks/summary_all.md)
- [`SOTA_benchmarks/ChestMNIST/summary_chest.md`](SOTA_benchmarks/ChestMNIST/summary_chest.md)
- [`SOTA_benchmarks/OCTMNIST/summary_OCT.md`](SOTA_benchmarks/OCTMNIST/summary_OCT.md)
- [`SOTA_benchmarks/PathMNIST/summary_path.md`](SOTA_benchmarks/PathMNIST/summary_path.md)

## Getting Started

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install dependencies

This repository does not currently include a pinned requirements file. The project code and notebooks use:

```bash
pip install torch torchvision medmnist optuna scikit-learn scikit-multilearn tqdm numpy pandas matplotlib seaborn jupyter optuna-dashboard
```

If you are using CUDA, install the PyTorch build that matches your system from the official PyTorch instructions.

### 3. Run a small architecture search

```python
from pathlib import Path

import torch

from src.data import get_loaders
from src.search import run_search

datasets = ["octmnist", "pathmnist"]

loaders = {
    name: get_loaders(
        dataset_name=name,
        batch_size=64,
        image_size=128,
        include_test=False,
        optuna_train_fraction=0.2,
    )
    for name in datasets
}

training_config = {
    "batch_size": 64,
    "image_size": 128,
    "search_epochs": 3,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR",
    "optuna_train_fraction": 0.2,
    "sampler_startup_trials": 8,
    "sampler_ei_candidates": 32,
    "pruner_startup_trials": 8,
    "pruner_warmup_epochs": 1,
}

Path("results/search").mkdir(parents=True, exist_ok=True)

study = run_search(
    study_name="medical_cnn_search",
    n_trials=20,
    storage_path="results/search/optuna_study.db",
    datasets=datasets,
    loaders=loaders,
    training_config=training_config,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
)
```

Study outputs are written under `results/search/studies/`, including:

- `study_metadata.json`
- `trials_summary.csv`
- `best_trial.json`
- legacy `trials_log.csv`

## Inspecting Results

Launch the Optuna dashboard from the study database:

```bash
optuna-dashboard sqlite:///results/search/optuna_study.db
```

Then open the dashboard URL shown in the terminal.

## Building a Model Directly

```python
from src.architecture import ArchitectureConfig, build_custom_model

config = ArchitectureConfig(
    stage_blocks=(1, 2, 2),
    base_channels=32,
    channel_growth=1.5,
    kernel_size=3,
    block_type="se",
    dropout_rate=0.1,
)

model = build_custom_model(config, in_channels=3, num_classes=4)
print(model)
```

## Notebooks

- `model_search.ipynb` - architecture-search workflow.
- `model_train.ipynb` - final custom-model training workflow.
- `SOTA_benchmarks/` - reference-model experiments, Grad-CAM exploration, FLOPs analysis, and dataset-specific summaries.
- `scripts/datasets_EDA.ipynb` - exploratory data analysis.

