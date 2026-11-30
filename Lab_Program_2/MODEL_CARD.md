---
license: mit
datasets:
- uoft-cs/cifar10
tags:
- image-classification
- vision
- pytorch
- cnn
metrics:
- accuracy
model-index:
- name: BasicCNN-CIFAR10-1BF24AI161
  results:
  - task:
      type: image-classification
      name: Image Classification
    dataset:
      name: CIFAR-10
      type: uoft-cs/cifar10
    metrics:
    - type: accuracy
      value: 0.7725
      name: Test Accuracy
---

# BasicCNN for CIFAR-10 (`BasicCNN-CIFAR10-1BF24AI161`)

A lightweight 6-convolutional-layer Convolutional Neural Network trained from scratch on the **CIFAR-10** dataset (`uoft-cs/cifar10`) as part of Deep Learning Lab Program 2 (USN: `1BF24AI161`).

## Model Description

- **Architecture:** 3 convolutional stages (`32 -> 64 -> 128` channels), each with a `3x3` `Conv2d` (`padding=1`, `bias=False`) + `BatchNorm2d` + `ReLU` layer followed by `2x2` `MaxPool2d`, ending with `AdaptiveAvgPool2d(1)`, `Dropout(0.2)`, and a `Linear(128, 10)` classification head.
- **Total trainable parameters:** 94,762
- **Input:** `3 x 32 x 32` RGB images, normalised with CIFAR-10 channel mean `(0.4914, 0.4822, 0.4465)` and std `(0.2470, 0.2435, 0.2616)`.

### Feature Map Progression

| Layer | Output Shape (C, H, W) |
|---|---|
| Input | (3, 32, 32) |
| 0:Conv2d | (32, 32, 32) |
| 3:MaxPool2d | (32, 16, 16) |
| 4:Conv2d | (64, 16, 16) |
| 7:MaxPool2d | (64, 8, 8) |
| 8:Conv2d | (128, 8, 8) |
| 11:MaxPool2d | (128, 4, 4) |
| AdaptiveAvgPool2d + Linear | (10,) |

## Training Procedure

- **Training data:** 50,000 CIFAR-10 training images
- **Augmentation:** Random crop (`padding=4` -> `32x32`) + random horizontal flip (`p=0.5`)
- **Optimizer:** SGD with Nesterov momentum (`0.9`), weight decay `5e-4`
- **LR Schedule:** `OneCycleLR` (`max_lr=0.05`, `pct_start=0.25`) over 15 epochs (batch size 128)
- **Training time:** 377.1 s

## Evaluation Results (10,000 CIFAR-10 Test Images)

- **Test Accuracy:** **77.25%** (0.7725)
- **Test Cross-Entropy Loss:** 0.6612

### Per-Class Accuracy

| Class | Correct | Total | Accuracy |
|---|---|---|---|
| airplane | 779 | 1000 | 0.7790 |
| automobile | 875 | 1000 | 0.8750 |
| bird | 645 | 1000 | 0.6450 |
| cat | 586 | 1000 | 0.5860 |
| deer | 755 | 1000 | 0.7550 |
| dog | 740 | 1000 | 0.7400 |
| frog | 818 | 1000 | 0.8180 |
| horse | 782 | 1000 | 0.7820 |
| ship | 870 | 1000 | 0.8700 |
| truck | 875 | 1000 | 0.8750 |

## Limitations & Intended Use

Intended for educational benchmarking on 32×32 natural images across the 10 CIFAR-10 classes. Not suitable for high-resolution images or out-of-distribution domains.
