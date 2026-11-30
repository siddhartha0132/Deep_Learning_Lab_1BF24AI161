# Lab Program 2 – Hugging Face Hub, NumPy Conv/Pool, & CIFAR-10 CNN (Continuous Evaluation)

**USN:** 1BF24AI161

> Introduce the Hugging Face Hub, dataset loading, and model cards. Implement convolution and max-pooling using NumPy. Explore kernel size, stride, and padding, and build a basic CNN for CIFAR-10 classification.

## Files

| File | Purpose |
|---|---|
| [common.py](common.py) | Hugging Face `datasets` CIFAR-10 loader (`.npy` cache), augmentation, configurable `BasicCNN`, training & eval loops |
| [numpy_cnn_ops.py](numpy_cnn_ops.py) | From-scratch NumPy `conv2d_naive`, `im2col` + GEMM `conv2d`, `maxpool2d`, `avgpool2d`, `relu`, hand-crafted kernels |
| [part1_huggingface_hub.py](part1_huggingface_hub.py) | Hugging Face Hub API search, repo inspection, `ModelCard` / `DatasetCard` parsing, `datasets` operations |
| [part2_numpy_conv_pool.py](part2_numpy_conv_pool.py) | Worked example, numerical verification vs PyTorch, naive vs `im2col` benchmark, kernel filters & NumPy CNN layer |
| [part3_kernel_stride_padding.py](part3_kernel_stride_padding.py) | Analytical + visual exploration of `k`, `s`, `p` and controlled 5-way CIFAR-10 CNN ablation |
| [part4_cifar10_cnn.py](part4_cifar10_cnn.py) | Full 50k CIFAR-10 `BasicCNN` training, confusion matrix, sample predictions, and `MODEL_CARD.md` generation |
| [MODEL_CARD.md](MODEL_CARD.md) | Hugging Face-style Model Card (YAML metadata + architecture + per-class metrics) for our trained CNN |
| [Lab_Program_2_Colab.ipynb](Lab_Program_2_Colab.ipynb) | Ready-to-run Google Colab notebook (T4 GPU) |
| [run_all.py](run_all.py) | Runs all four parts in sequence |
| [results/](results/) | All generated plots, markdown summaries, JSON logs, and saved weights |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py            # or run any partX_*.py individually
```

---

## Part 1 – Hugging Face Hub, Dataset Loading & Model Cards

- Searched the Hub programmatically (`HfApi.list_models`, `HfApi.list_datasets`) for `cifar10`.
- Inspected `google/vit-base-patch16-224` (`model_info`, `config.json`, `ModelCard.load`) — showing how a model card combines a YAML metadata block with markdown documentation.
- Loaded `uoft-cs/cifar10` (50,000 train / 10,000 test, 10 balanced `ClassLabel` classes, `32x32` RGB) and demonstrated `select`, `filter`, `map`, stratified `train_test_split`, `with_format("torch")`, and `streaming=True`.
- Full script output: [results/part1_hub_exploration.md](results/part1_hub_exploration.md) | Sample grid: [results/part1_cifar10_samples.png](results/part1_cifar10_samples.png).

---

## Part 2 – Convolution & Max-Pooling in NumPy

Implemented both naive nested-loop and vectorised `im2col` + GEMM `conv2d`, plus `maxpool2d` using `numpy.lib.stride_tricks.as_strided`.

- **Exactness vs PyTorch (`F.conv2d`, `F.max_pool2d`):**
  - `conv2d` matches PyTorch within floating-point precision (`1.8e-15` to `1.8e-14` across `k ∈ {1,3,5,7}`, `s ∈ {1,2,3}`, `p ∈ {0,1,2,3}`).
  - `maxpool2d` matches PyTorch with `0.0e+00` error across all tested settings.
- **Speed (`8x3x32x32` input, `16x3x3x3` weights, `padding=1`):**
  - NumPy naive loops: `207.42 ms` (`1x`)
  - NumPy `im2col + GEMM`: `0.32 ms` (**`643x` speedup**)
  - PyTorch `F.conv2d`: `0.04 ms` (`4906x`)
- Visualised 8 classic kernels (Gaussian blur, Sharpen, Sobel X/Y, Laplacian, Emboss) and a full `conv -> ReLU -> maxpool` pass in [results/part2_kernels.png](results/part2_kernels.png) and [results/part2_numpy_forward_pass.png](results/part2_numpy_forward_pass.png).

---

## Part 3 – Exploring Kernel Size, Stride, and Padding

Output spatial dimension formula: `H_out = floor((H + 2*p - k) / s) + 1`.

![Kernel, stride & padding visual](results/part3_kernel_stride_padding_visual.png)

Controlled CNN ablation on a 10,000-image CIFAR-10 subset (10 epochs, `channels=(32, 64, 128)`, `OneCycleLR`, `seed=42`):

| Configuration | Params | Final feat map | Best / Final test acc | Time (s) |
|---|---|---|---|---|
| `k=3, same, MaxPool` (baseline) | 94,762 | 4×4×128 | 0.5909 | 52.9 |
| `k=5, same, MaxPool` | 260,138 | 4×4×128 | 0.6202 | 88.5 |
| `k=7, same, MaxPool` | 508,202 | 4×4×128 | 0.6401 | 135.1 |
| `k=3, valid, MaxPool` | 94,762 | 2×2×128 | **0.6473** | 34.8 |
| `k=3, same, Strided Conv (s=2)` | 94,762 | 4×4×128 | 0.5247 | 41.8 |

![Ablation curves](results/part3_ablation_curves.png)

**Observations:**
- **Larger kernels** (`3 -> 5 -> 7`) widen the receptive field and raise 10-epoch accuracy (`59.1% -> 62.0% -> 64.0%`), at the cost of `k²` parameters (`94.8k -> 508.2k`) and `2.5x` compute time.
- **`valid` padding** shrinks spatial dimensions faster (`4×4 -> 2×2` final feature map), reducing FLOPs and increasing the effective receptive field relative to the image (`64.7%` in `34.8s`), though too many `valid` layers can shrink small `32×32` images below `2×2` (causing pooling underflow).
- **Strided conv (`s=2`)** without `MaxPool` discards `3/4` of spatial positions before computing features in a single-conv-per-stage network, hurting accuracy (`52.5%` vs `59.1%`).

---

## Part 4 – Basic CNN for CIFAR-10 Classification

Trained `BasicCNN` (`32 -> 64 -> 128` channels, `3×3` conv + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`, `AdaptiveAvgPool2d(1)`, `Dropout(0.2)`, `Linear(128, 10)`, **94,762 parameters**) on all **50,000** CIFAR-10 training images for 15 epochs with random crop + horizontal flip augmentation and `OneCycleLR`.

- **Final Test Accuracy:** **77.25%** (`0.7725`)
- **Final Test Loss:** `0.6612`
- **Strongest classes:** `automobile` (87.5%), `truck` (87.5%), `ship` (87.0%), `frog` (81.8%)
- **Hardest classes:** `cat` (58.6%) and `bird` (64.5%), most often confused with `dog` (169 cats predicted as dogs).
- Full Model Card: [MODEL_CARD.md](MODEL_CARD.md)

![Training curves](results/part4_training_curves.png)
![Confusion matrix](results/part4_confusion_matrix.png)

