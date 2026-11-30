# Lab Program 3 – Residual CNNs, BatchNorm & Augmentation, Transfer Learning, & Grad-CAM (Continuous Evaluation)

**USN:** 1BF24AI161

> Implement residual connections and compare plain and residual CNNs. Apply data augmentation and batch normalization. Using a pretrained lightweight CNN, compare frozen feature extraction with partial fine-tuning on a CIFAR-10 subset. Visualize feature maps and Grad-CAM explanations.

## Files

| File | Purpose |
|---|---|
| [common.py](common.py) | Shared CIFAR-10 loader (`.npy` cache), `ConvBlock` / `ResOrPlainCNN`, data augmentation, training & evaluation loops |
| [part1_plain_vs_residual_cnn.py](part1_plain_vs_residual_cnn.py) | Controlled comparison of Plain vs Residual CNNs at 8 and 20 layers + init gradient norm analysis |
| [part2_bn_and_augmentation.py](part2_bn_and_augmentation.py) | 2×2 controlled ablation of BatchNorm and Data Augmentation on `ResOrPlainCNN` |
| [part3_transfer_learning.py](part3_transfer_learning.py) | Pretrained `MobileNetV3-Small` comparing Frozen Feature Extraction vs Partial Fine-Tuning on a CIFAR-10 subset |
| [part4_feature_maps_gradcam.py](part4_feature_maps_gradcam.py) | Intermediate feature map visualization + from-scratch `GradCAM` explanations for `ResCNN` and `MobileNetV3-Small` |
| [run_all.py](run_all.py) | Runs all four parts in sequence |
| [results/](results/) | Generated plots, markdown summaries, JSON logs, and model checkpoints |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py            # or run any partX_*.py individually
```

---

## Part 1 – Plain vs Residual CNNs (Controlled)

Compared `Plain` vs `Residual` CNNs (`widths=(16, 32, 64)`) at two depths (`depths=(1,1,1)` = 8 layers and `depths=(3,3,3)` = 20 layers) on 10,000 CIFAR-10 training images (12 epochs, `SGD+Nesterov`, `lr=0.05`, `CosineAnnealingLR`, `seed=42`).

| Model | Params | Final train acc | Best / Final test acc | Time (s) |
|---|---|---|---|---|
| Plain-8 | 75,290 | 0.6782 | 0.6509 | 163.8 |
| Residual-8 | 78,042 | 0.6795 | 0.6522 | 209.6 |
| Plain-20 | 269,722 | 0.5716 | 0.5564 | 555.0 |
| **Residual-20** | 272,474 | **0.7244** | **0.6938** | 589.7 |

![Plain vs Residual CNN](results/part1_plain_vs_residual_cnn.png)

**Observations:**
- At **8 layers**, Plain and Residual perform almost identically (`65.09%` vs `65.22%`).
- At **20 layers**, `Plain-20` suffers from **degradation**: despite having 3.6× more parameters than `Plain-8`, its accuracy drops by ~9.5 percentage points (`65.09% -> 55.64%`).
- `Residual-20` eliminates degradation (`55.64% -> 69.38%`) and improves over `Residual-8` (`65.22% -> 69.38%`), because skip connections preserve gradient flow back to early conv layers (as shown in the initialization gradient-norm plot).

---

## Part 2 – Batch Normalization & Data Augmentation

2×2 controlled ablation on `ResOrPlainCNN(depths=(2,2,2), residual=True)` (10k CIFAR-10 subset, 15 epochs):

| Configuration | LR | Final train acc | Best test acc | Final test acc | Gap (train − test) | Time (s) |
|---|---|---|---|---|---|---|
| No BN, No Aug | 0.01 | 0.4372 | 0.4357 | 0.4357 | 0.0015 | 478.7 |
| + BatchNorm only | 0.05 | 0.9949 | 0.6940 | 0.6940 | **0.3009** | 500.5 |
| + Augmentation only | 0.01 | 0.3636 | 0.3842 | 0.3747 | -0.0111 | 489.8 |
| **+ BatchNorm + Augmentation** | 0.05 | 0.7630 | **0.7205** | **0.7205** | **0.0425** | 527.6 |

![BatchNorm & Augmentation](results/part2_bn_augmentation.png)

**Observations:**
- **BatchNorm** stabilizes activations and permits a 5× higher learning rate (`0.05` vs `0.01`), jumping test accuracy from `43.6%` to `69.4%`. Without augmentation, however, it memorizes the 10k training set (`99.49%` train acc, **30.09%** generalization gap).
- **Adding Data Augmentation** (random crop + horizontal flip) cuts the generalization gap from `30.09%` down to **`4.25%`** and achieves the highest test accuracy (**`72.05%`**).

---

## Part 3 – Transfer Learning: Frozen Feature Extraction vs Partial Fine-Tuning

Using pretrained **`MobileNetV3-Small`** (`MobileNet_V3_Small_Weights.DEFAULT`, 1.53M total params) on a CIFAR-10 subset (4,000 train / 2,000 test, resized to `96×96`, 8 epochs, `AdamW`):

| Mode | Trainable params | Final train acc | Best test acc | Final test acc | Time (s) |
|---|---|---|---|---|---|
| **Frozen Feature Extraction** (head only, `lr=1e-3`) | 601,098 (39.3%) | 0.9577 | **0.7735** | **0.7680** | 236.0 |
| Partial Fine-Tuning (last 4 blocks + head, `lr=2e-4 / 1e-3`) | 1,337,586 (87.5%) | 0.9505 | 0.7515 | 0.7515 | 820.3 |

![Transfer Learning](results/part3_transfer_learning.png)

**Observations:**
- With only **4,000 training images**, **Frozen Feature Extraction** trains **3.5× faster** (`236s` vs `820s`) and achieves higher test accuracy (`77.35%` best / `76.80%` final vs `75.15%`).
- Unfreezing 1.34M parameters on a small 4k-image subset slightly overfits (`95.05%` train vs `75.15%` test) because ImageNet features already transfer well to CIFAR-10's natural object classes, whereas adapting deep backbone weights on limited data risks eroding pretrained representations.

---

## Part 4 – Feature Maps & Grad-CAM Explanations

Implemented `GradCAM` from scratch using forward and backward hooks on both our trained `ResCNN` (`results/rescnn_bn_aug.pt`) and fine-tuned `MobileNetV3-Small` (`results/mobilenetv3_finetuned.pt`).

- **Feature maps** ([results/part4_feature_maps.png](results/part4_feature_maps.png)): Stem (`32×32`) and Stage 1 (`32×32`) respond to low-level edges and textures; Stage 2 (`16×16`) and Stage 3 (`8×8`) localize coarse object parts and foreground/background separation.
- **Grad-CAM** ([results/part4_gradcam.png](results/part4_gradcam.png)): Highlights the exact discriminative object regions (e.g., ship hull, horse body, airplane wings, truck cab) driving each model's prediction.
