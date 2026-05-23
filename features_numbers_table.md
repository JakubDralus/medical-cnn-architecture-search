for this feature space:

```py
    base_channels = trial.suggest_categorical("base_channels", [32, 48, 64])
    channel_growth = trial.suggest_categorical("channel_growth", [1.0, 1.5, 2.0])
    kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
    block_type = trial.suggest_categorical("block_type", ["plain", "residual", "se", "cbam"])
    dropout_rate = trial.suggest_categorical("dropout_rate", [0.0, 0.1, 0.2])
```

all feature number combinations:

| Base Channels | Growth Factor | Final Features (at Flatten) |
| ------------- | ------------- | --------------------------- |
| 32            | 1.0           | 32                          |
| 32            | 1.5           | 72                          |
| 32            | 2.0           | 128                         |
| 48            | 1.0           | 48                          |
| 48            | 1.5           | 104                         |
| 48            | 2.0           | 192                         |
| 64            | 1.0           | 64                          |
| 64            | 1.5           | 144                         |
| 64            | 2.0           | 256                         |

