
# results for ChestMNIST
| Model                         | Test Label Accuracy | Test Subset Accuracy | Test Precision | Test Recall | Test F1 Score |   Test AUC |
| ----------------------------- | ------------------: | -------------------: | -------------: | ----------: | ------------: | ---------: |
| ResNet18_chest_aug.ipynb      |              0.9475 |               0.5298 |         0.3504 |      0.0764 |        0.1167 |     0.7984 |
| DenseNet121_chest_aug.ipynb   |              0.9473 |               0.5256 |         0.3708 |      0.0878 |        0.1298 | **0.8052** |
| EfficientNet_chest.ipynb      |              0.9478 |               0.5315 |         0.3346 |      0.0447 |        0.0720 |     0.7878 |
| RegNetY800MF_chest_aug.ipynb  |          **0.9480** |           **0.5319** |     **0.3725** |      0.0491 |        0.0815 |     0.7934 |
| my_model_2_chest_aug.ipynb    |              0.6258 |               0.0008 |         0.0857 |      0.6347 |    **0.1378** |     0.6778 |
| my_model_spec_chest_aug.ipynb |              0.4852 |               0.0000 |         0.0765 |  **0.7841** |        0.1304 |     0.6842 |

# Results for OCTMNIST 

| Model                  |   Accuracy |  Precision |     Recall |   F1 Score |        AUC |
| ---------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| ResNet18_OCT_aug       |     0.8770 |     0.9080 |     0.8770 |     0.8806 |     0.9846 |
| DenseNet121_OCT_aug    | **0.9460** | **0.9519** | **0.9460** | **0.9462** | **0.9953** |
| EfficientNetB0_OCT_aug |     0.9220 |     0.9344 |     0.9220 |     0.9202 |     0.9901 |
| RegNetY800MF_OCT_aug   |     0.9120 |     0.9260 |     0.9120 |     0.9118 |     0.9866 |
| my_model_2_OCT_aug     |     0.8940 |     0.9142 |     0.8940 |     0.8938 |     0.9893 |
| my_model_spec_OCT_aug  |     0.8770 |     0.9004 |     0.8770 |     0.8747 |     0.9848 |

# results for PathMNIST

| Model                         |   Accuracy |  Precision |     Recall |   F1 Score |        AUC |
| ----------------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| ResNet18_path_aug.ipynb       | **0.9411** | **0.9245** | **0.9234** | **0.9236** | **0.9956** |
| DenseNet121_path_aug.ipynb    |     0.9382 |     0.9185 |     0.9210 |     0.9189 |     0.9878 |
| EfficientNetB0_path_aug.ipynb |     0.9362 |     0.9187 |     0.9113 |     0.9102 |     0.9946 |
| RegNetY800MF_path_aug.ipynb   |     0.9245 |     0.9225 |     0.9109 |     0.9085 |     0.9918 |
| my_model_2_path_aug.ipynb     |     0.9347 |     0.9122 |     0.9107 |     0.9087 |     0.9926 |
| my_model_spec_path_aug.ipynb  |     0.9323 |     0.9130 |     0.9129 |     0.9125 |     0.9927 |


# metadata comparison
model,params,train_time

### chest:

ResNet18 - 11,183,694 - 17m28s
DenseNet121 - 6,968,206 - 47m16s
EfficientNetB0 4,025,482 - 23m20s
RegNetY800MF - 5,650,652 - 26m47s
my_model      4,224,636 - 22m57
my_model_2    1,051,448 - 21m53
my_model_spec 297,294 - 20m37

### oct:

ResNet18 - 11,178,564 - 18m3s
DenseNet121 - 6,957,956 - 56m40s
EfficientNetB0 - 4,012,672 - 20m0s
RegNetY800MF - 5,650,652 - 15m15s
my_model      4,222,066 - 28m8s
my_model_2    1,050,798 - 27m43
my_model_spec 906,772 - 27m2s

### path:

ResNet18 11,181,129 - 28m1s
DenseNet121 6,963,081 - 53m10s
EfficientNetB0 4,019,077 - 30m14s
RegNetY800MF 5,654,577 - 33m31s
my_model      4,223,351 - 26m37s
my_model_2    1,051,123 - 25m10s
my_model_spec 1,324,881 - 25m36s


# Table

## ChestMNIST Metadata

| Model          |  Parameters | Train Time |   F1 Score |    GFLOPS |
| -------------- | ----------: | ---------- | ---------: | --------: |
| ResNet18       |  11,183,694 | **17m28s** |     0.1167 |      1.81 |
| DenseNet121    |   6,968,206 | 47m16s     |     0.1298 |      2.83 |
| EfficientNetB0 |   4,025,482 | 23m20s     |     0.0720 |      0.39 |
| RegNetY800MF   |   5,650,652 | 26m47s     |     0.0815 |       0.4 |
| my_model       |   4,224,636 | 22m57s     |          - |         - |
| my_model_2     |   1,051,448 | 21m53s     | **0.1378** |     0.176 |
| my_model_spec  | **297,294** | 20m37s     |     0.1304 | **0.038** |

| Model          |  Parameters | Train Time |   F1 Score |    GFLOPS | Param Efficiency | FLOPS Efficiency |
| :------------- | ----------: | :--------- | ---------: | --------: | ---------------: | ---------------: |
| ResNet18       |    11183694 | **17m28s** |     0.1167 |      1.81 |           0.1043 |           0.0645 |
| DenseNet121    |     6968206 | 47m16s     |     0.1298 |      2.83 |           0.1863 |           0.0459 |
| EfficientNetB0 |     4025482 | 23m20s     |      0.072 |      0.39 |           0.1789 |           0.1846 |
| RegNetY800MF   |     5650652 | 26m47s     |     0.0815 |       0.4 |           0.1442 |           0.2037 |
| my_model       |     4224636 | 22m57s     |        nan |       nan |              nan |              nan |
| my_model_2     |   1,051,448 | 21m53s     | **0.1378** |     0.176 |           1.3106 |            0.783 |
| my_model_spec  | **297,294** | 20m37s     |     0.1304 | **0.038** |       **4.3862** |       **3.4316** |
 

## OCTMNIST Metadata

| Model          |  Parameters | Train Time |   F1 Score |    GFLOPS |
| -------------- | ----------: | ---------- | ---------: | --------: |
| ResNet18       |  11,178,564 | 18m3s      |     0.8806 |      1.81 |
| DenseNet121    |   6,957,956 | 56m40s     | **0.9462** |      2.83 |
| EfficientNetB0 |   4,012,672 | 20m0s      |     0.9202 |      0.39 |
| RegNetY800MF   |   5,650,652 | **15m15s** |     0.9118 |      0.40 |
| my_model       |   4,222,066 | 28m8s      |          - |         - |
| my_model_2     |   1,050,798 | 27m43s     |     0.8938 |    0.1762 |
| my_model_spec  | **906,772** | 27m2s      |     0.8747 | **0.079** |

| Model          |  Parameters | Train Time |   F1 Score |    GFLOPS | Param Efficiency | FLOPS Efficiency |
| :------------- | ----------: | :--------- | ---------: | --------: | ---------------: | ---------------: |
| ResNet18       |  11,178,564 | 18m3s      |     0.8806 |      1.81 |           0.7878 |           0.4865 |
| DenseNet121    |   6,957,956 | 56m40s     | **0.9462** |      2.83 |           1.3599 |           0.3343 |
| EfficientNetB0 |   4,012,672 | 20m0s      |     0.9202 |      0.39 |           2.2932 |           2.3595 |
| RegNetY800MF   |   5,650,652 | **15m15s** |     0.9118 |      0.40 |           1.6136 |           2.2795 |
| my_model       |   4,222,066 | 28m8s      |          - |         - |              nan |              nan |
| my_model_2     |   1,050,798 | 27m43s     |     0.8938 |    0.1762 |           8.5059 |           5.0726 |
| my_model_spec  | **906,772** | 27m2s      |     0.8747 | **0.079** |       **9.6463** |      **11.0722** |


## PathMNIST Metadata

| Model          |    Parameters | Train Time |   F1 Score |    GFLOPS |
| -------------- | ------------: | ---------- | ---------: | --------: |
| ResNet18       |    11,181,129 | 28m1s      | **0.9236** |      1.81 |
| DenseNet121    |     6,963,081 | 53m10s     |     0.9189 |      2.83 |
| EfficientNetB0 |     4,019,077 | 30m14s     |     0.9102 |      0.39 |
| RegNetY800MF   |     5,654,577 | 33m31s     |     0.9085 |       0.4 |
| my_model       |     4,223,351 | 26m37s     |          - |         - |
| my_model_2     | **1,051,123** | **25m10s** |     0.9087 |     0.176 |
| my_model_spec  |     1,324,881 | 25m36s     |     0.9125 | **0.109** |

| Model          |    Parameters | Train Time |   F1 Score |    GFLOPS | Param Efficiency | FLOPS Efficiency |
| :------------- | ------------: | :--------- | ---------: | --------: | ---------------: | ---------------: |
| ResNet18       |    11,181,129 | 28m1s      | **0.9236** |      1.81 |            0.826 |           0.5103 |
| DenseNet121    |     6,963,081 | 53m10s     |     0.9189 |      2.83 |           1.3197 |           0.3247 |
| EfficientNetB0 |     4,019,077 | 30m14s     |     0.9102 |      0.39 |           2.2647 |           2.3338 |
| RegNetY800MF   |     5,654,577 | 33m31s     |     0.9085 |      0.40 |           1.6067 |           2.2712 |
| my_model       |     4,223,351 | 26m37s     |          - |         - |              nan |              nan |
| my_model_2     | **1,051,123** | **25m10s** |     0.9087 |     0.176 |        **8.645** |           5.1631 |
| my_model_spec  |     1,324,881 | 25m36s     |     0.9125 | **0.109** |           6.8874 |       **8.3716** |


# search space analysis

## number of final cahnnels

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

| Model           | Layer used to read the width | Channels |
| --------------- | ---------------------------: | -------: |
| ResNet18        |             `fc.in_features` |      512 |
| DenseNet121     |     `classifier.in_features` |     1024 |
| EfficientNet-B0 |  `classifier[1].in_features` |     1280 |
| RegNet_Y_800MF  |             `fc.in_features` |      784 |


## block type impact on parameter count

| Block type | block count | Growth | Parameters | Delta vs plain | Percent change |
| ---------- | ----------: | -----: | ---------: | -------------: | -------------: |
| plain      |           5 |    1.0 |     97,700 |              0 |           0.0% |
| residual   |           5 |    1.0 |    100,964 |         +3,264 |          +3.3% |
| se         |           5 |    1.0 |    101,774 |         +4,074 |          +4.2% |
| cbam       |           5 |    1.0 |    102,094 |         +4,394 |          +4.5% |

## smallest vs biggest model

| Model configuration | Stage blocks | block count | kernel size | Channel Growth | Parameters |
| ------------------- | -----------: | ----------: | ----------: | -------------: | ---------: |
| Smallest possible   |    (1, 1, 1) |           3 |           3 |            1.0 |     63,844 |
| Biggest possible    |    (3, 3, 3) |           9 |           5 |            2.0 | 11,973,430 |



# Augumentacje

## Chest
augumentations = [
    transforms.RandomRotation(degrees=8, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ColorJitter(brightness=0.5, contrast=0.5),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
]

## OCT
augumentations = [
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=7),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
]

## Path
augumentations = [
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=90),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.RandomVerticalFlip(p=0.5),
]




# regex for times: 
`\d{1,2}(min|m)\s?\d{1,2}(s|sek)*[^"]*`

\model_search\SOTA_benchmarks\ChestMNIST\DenseNet121_chest_aug.ipynb
  1,1: Total parameters: 6,968,206

\model_search\SOTA_benchmarks\ChestMNIST\EfficientNet_chest.ipynb
  269,8:       "Total parameters: 4,025,482\n",
  295,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\ChestMNIST\my_model_2_chest_aug.ipynb
  399,8:       "Total parameters: 1,051,448\n",
  427,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\ChestMNIST\my_model_chest_aug.ipynb
  443,8:       "Total parameters: 4,224,636\n",
  471,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\ChestMNIST\my_model_spec_chest_aug.ipynb
  348,8:       "Total parameters: 297,294\n",
  377,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\ChestMNIST\RegNetY800MF_chest_aug.ipynb
  236,8:       "Total parameters: 5,658,502\n",
  262,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\ChestMNIST\ResNet18_chest copy.ipynb
  212,8:       "Total parameters: 11,183,694\n",
  238,14:     "print(f'Total parameters: {total_params:,}')\n",



\model_search\SOTA_benchmarks\OCTMNSIT\my_model_2_OCT_aug.ipynb
  349,8:       "Total parameters: 1,050,798\n",
  379,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_OCT_aug_2.ipynb
  395,8:       "Total parameters: 4,222,066\n",
  424,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_OCT_aug_3_more_epoch copy.ipynb
  397,8:       "Total parameters: 4,222,066\n",
  426,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_OCT_aug_3_more_epoch.ipynb
  397,8:       "Total parameters: 4,222,066\n",
  426,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_OCT_aug.ipynb
  394,8:       "Total parameters: 4,222,066\n",
  423,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_spec_OCT_aug_lower-lr.ipynb
  259,8:       "Total parameters: 906,772\n",
  289,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\OCTMNSIT\my_model_spec_OCT_aug.ipynb
  289,8:       "Total parameters: 906,772\n",
  319,14:     "print(f'Total parameters: {total_params:,}')\n",


\model_search\SOTA_benchmarks\PathMNSIT\my_model_2_path_aug.ipynb
  349,8:       "Total parameters: 1,051,123\n",
  378,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\PathMNSIT\my_model_path_aug.ipynb
  393,8:       "Total parameters: 4,223,351\n",
  422,14:     "print(f'Total parameters: {total_params:,}')\n",

\model_search\SOTA_benchmarks\PathMNSIT\my_model_spec_path_aug.ipynb
  327,8:       "Total parameters: 1,324,881\n",
  356,14:     "print(f'Total parameters: {total_params:,}')\n",
