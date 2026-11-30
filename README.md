# Deep Learning Lab – 1BF24AI161

Repository for the **Deep Learning Lab continuous-evaluation (CE) programs**.

| USN | Repository |
|---|---|
| 1BF24AI161 | Deep Learning Lab_1BF24AI161 |

## Programs

| # | Program | Folder |
|---|---|---|
| 1 | Gradient-descent variants, optimisers & LR schedules, overfitting & regularisation (dropout / L2 / augmentation / early stopping), plain vs residual MLPs on Fashion-MNIST | [Lab_Program_1](Lab_Program_1/) |
| 2 | Hugging Face Hub, `datasets` & model cards, NumPy convolution & max-pooling (`im2col`), kernel/stride/padding ablation, and BasicCNN for CIFAR-10 | [Lab_Program_2](Lab_Program_2/) |
| 3 | Plain vs residual CNNs, BatchNorm & data augmentation, frozen vs partial fine-tuning (`MobileNetV3-Small`), feature maps & Grad-CAM | [Lab_Program_3](Lab_Program_3/) |

More CE programs will be added as `Lab_Program_4/`, … in this repository.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically into `data/` (git-ignored) on the first run.

