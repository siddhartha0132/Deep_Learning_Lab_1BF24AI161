"""
Part 4 - Basic CNN for CIFAR-10 classification + Model Card generation.

Trains a 6-conv-layer BasicCNN (channels 32 -> 64 -> 128, 3x3 kernels,
BatchNorm, ReLU, MaxPool 2x2, Global Average Pooling, Dropout 0.3) on all
50,000 CIFAR-10 training images for 25 epochs with data augmentation
(random crop + horizontal flip) and OneCycleLR.

Outputs:
  - results/part4_training_curves.png
  - results/part4_confusion_matrix.png
  - results/part4_sample_predictions.png
  - results/part4_summary.md & part4_results.json
  - results/cifar10_basic_cnn.pt (saved weights)
  - MODEL_CARD.md (Hugging Face-style Model Card for our trained CNN)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CLASSES, RESULTS_DIR, BasicCNN, count_params, evaluate,
                    feature_map_shapes, get_device, load_cifar10_numpy,
                    md_table, save_json, set_seed, to_tensor_dataset, train)

EPOCHS = 15
BATCH = 128
LR = 0.05


def plot_confusion_matrix(y_true, y_pred):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=7.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CIFAR-10 Test Confusion Matrix (BasicCNN)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_confusion_matrix.png", dpi=120)
    plt.close()

    per_class = [{"Class": CLASSES[i], "Correct": int(cm[i, i]), "Total": int(cm[i].sum()),
                  "Accuracy": f"{cm[i, i] / cm[i].sum():.4f}"} for i in range(10)]
    return per_class


def plot_predictions(x_test_uint8, y_true, y_pred):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_true), size=16, replace=False)
    fig, ax = plt.subplots(2, 8, figsize=(13, 4))
    for a, i in zip(ax.flat, idx):
        a.imshow(x_test_uint8[i]); a.axis("off")
        ok = y_true[i] == y_pred[i]
        a.set_title(f"P: {CLASSES[y_pred[i]]}\nT: {CLASSES[y_true[i]]}",
                    fontsize=8, color="green" if ok else "red")
    plt.suptitle("Sample CIFAR-10 Test Predictions (green=correct, red=wrong)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_sample_predictions.png", dpi=120)
    plt.close()


def write_model_card(params, test_loss, test_acc, time_s, per_class, shapes):
    import os
    card = f"""---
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
      value: {test_acc:.4f}
      name: Test Accuracy
---

# BasicCNN for CIFAR-10 (`BasicCNN-CIFAR10-1BF24AI161`)

A lightweight 6-convolutional-layer Convolutional Neural Network trained from scratch on the **CIFAR-10** dataset (`uoft-cs/cifar10`) as part of Deep Learning Lab Program 2 (USN: `1BF24AI161`).

## Model Description

- **Architecture:** 3 convolutional stages (`32 -> 64 -> 128` channels), each with a `3x3` `Conv2d` (`padding=1`, `bias=False`) + `BatchNorm2d` + `ReLU` layer followed by `2x2` `MaxPool2d`, ending with `AdaptiveAvgPool2d(1)`, `Dropout(0.2)`, and a `Linear(128, 10)` classification head.
- **Total trainable parameters:** {params:,}
- **Input:** `3 x 32 x 32` RGB images, normalised with CIFAR-10 channel mean `(0.4914, 0.4822, 0.4465)` and std `(0.2470, 0.2435, 0.2616)`.

### Feature Map Progression

| Layer | Output Shape (C, H, W) |
|---|---|
| Input | (3, 32, 32) |
""" + "\n".join(f"| {name} | {shape} |" for name, shape in shapes) + f"""
| AdaptiveAvgPool2d + Linear | (10,) |

## Training Procedure

- **Training data:** 50,000 CIFAR-10 training images
- **Augmentation:** Random crop (`padding=4` -> `32x32`) + random horizontal flip (`p=0.5`)
- **Optimizer:** SGD with Nesterov momentum (`0.9`), weight decay `5e-4`
- **LR Schedule:** `OneCycleLR` (`max_lr={LR}`, `pct_start=0.25`) over {EPOCHS} epochs (batch size {BATCH})
- **Training time:** {time_s:.1f} s

## Evaluation Results (10,000 CIFAR-10 Test Images)

- **Test Accuracy:** **{test_acc * 100:.2f}%** ({test_acc:.4f})
- **Test Cross-Entropy Loss:** {test_loss:.4f}

### Per-Class Accuracy

{md_table(per_class, list(per_class[0].keys()))}

## Limitations & Intended Use

Intended for educational benchmarking on 32×32 natural images across the 10 CIFAR-10 classes. Not suitable for high-resolution images or out-of-distribution domains.
"""
    path = os.path.join(os.path.dirname(RESULTS_DIR), "MODEL_CARD.md")
    with open(path, "w") as f:
        f.write(card)
    print(f"Saved Hugging Face-style model card to {path}")


def main():
    dev = get_device()
    print(f"Using device: {dev}")
    data = load_cifar10_numpy()
    x_tr, y_tr = to_tensor_dataset(data["x_train"], data["y_train"], dev)
    x_te, y_te = to_tensor_dataset(data["x_test"], data["y_test"], dev)

    set_seed(42)
    model = BasicCNN(channels=(32, 64, 128), kernel_size=3, padding="same",
                     downsample="maxpool", two_convs=False, dropout=0.2).to(dev)
    params = count_params(model)
    shapes = feature_map_shapes(model)
    print(f"BasicCNN params: {params:,}")

    hist = train(model, x_tr, y_tr, x_te, y_te, epochs=EPOCHS, batch_size=BATCH,
                 lr=LR, verbose=True, tag="BasicCNN")

    test_loss, test_acc, preds = evaluate(model, x_te, y_te, return_preds=True)
    print(f"\nFinal Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")

    # Save weights
    torch.save(model.state_dict(), f"{RESULTS_DIR}/cifar10_basic_cnn.pt")

    # Plots
    ep = range(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(ep, hist["train_loss"], label="Train loss")
    ax[0].plot(ep, hist["test_loss"], label="Test loss")
    ax[0].set_title("Loss curves"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy")
    ax[1].plot(ep, hist["train_acc"], label="Train acc")
    ax[1].plot(ep, hist["test_acc"], label=f"Test acc (final {test_acc:.4f})")
    ax[1].set_title("Accuracy curves"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy")
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    plt.suptitle(f"BasicCNN on CIFAR-10 ({params:,} params, {EPOCHS} epochs)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_training_curves.png", dpi=120)
    plt.close()

    per_class = plot_confusion_matrix(data["y_test"], preds)
    plot_predictions(data["x_test"], data["y_test"], preds)
    write_model_card(params, test_loss, test_acc, hist["time_s"], per_class, shapes)

    save_json({"params": params, "test_loss": test_loss, "test_acc": test_acc,
               "history": hist, "per_class": per_class}, "part4_results.json")
    with open(f"{RESULTS_DIR}/part4_summary.md", "w") as f:
        f.write(f"BasicCNN ({params:,} params) | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}\n\n"
                + md_table(per_class, list(per_class[0].keys())) + "\n")


if __name__ == "__main__":
    main()

