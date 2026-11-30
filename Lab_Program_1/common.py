"""
Shared utilities for Lab Program 1 (Continuous Evaluation).

Contains:
  * reproducibility helpers
  * Fashion-MNIST subset loading (kept fully in memory as tensors -> fast on CPU)
  * GPU-free, vectorised data augmentation (random shift / small rotation / h-flip)
  * MLP, Plain deep MLP and Residual MLP model definitions
  * a generic training loop supporting LR schedulers, explicit L2 penalty,
    data augmentation and early stopping
"""

import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FMNIST_MEAN, FMNIST_STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DEVICE = torch.device("cpu")  # small MLPs: CPU is fast and fully deterministic


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_fashion_mnist_subset(n_train=10000, n_val=2000, n_test=None, seed=0):
    """Return dict of tensors (images in [0,1], shape [N,1,28,28]).

    A stratification-free random subset of the 60k training images is split into
    train / validation; the test split comes from the official 10k test set.
    """
    from torchvision.datasets import FashionMNIST

    tr = FashionMNIST(DATA_DIR, train=True, download=True)
    te = FashionMNIST(DATA_DIR, train=False, download=True)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(tr.data), generator=g)
    tr_idx, va_idx = perm[:n_train], perm[n_train:n_train + n_val]

    def prep(x):
        return (x.float() / 255.0).unsqueeze(1)

    data = {
        "x_train": prep(tr.data[tr_idx]), "y_train": tr.targets[tr_idx].clone(),
        "x_val": prep(tr.data[va_idx]), "y_val": tr.targets[va_idx].clone(),
    }
    te_idx = torch.arange(len(te.data)) if n_test is None else \
        torch.randperm(len(te.data), generator=g)[:n_test]
    data["x_test"], data["y_test"] = prep(te.data[te_idx]), te.targets[te_idx].clone()
    return data


def normalize(x):
    return (x - FMNIST_MEAN) / FMNIST_STD


def augment_batch(x, max_shift=2, max_rot_deg=10.0, p_flip=0.5):
    """Vectorised augmentation on a batch in [0,1] space.

    Random translation (+-max_shift px), random rotation (+-max_rot_deg) and
    random horizontal flip, implemented with a single affine_grid/grid_sample.
    Out-of-image pixels are filled with 0 (= black background of Fashion-MNIST).
    """
    n = x.size(0)
    ang = (torch.rand(n) * 2 - 1) * math.radians(max_rot_deg)
    flip = torch.where(torch.rand(n) < p_flip, -1.0, 1.0)
    tx = (torch.rand(n) * 2 - 1) * (2 * max_shift / 28)
    ty = (torch.rand(n) * 2 - 1) * (2 * max_shift / 28)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos * flip, -sin, tx], dim=1),
        torch.stack([sin * flip, cos, ty], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    """Standard MLP with optional dropout after every hidden activation."""

    def __init__(self, hidden=(256, 128), dropout=0.0, in_dim=784, n_classes=10):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(nn.Flatten(), *layers)

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Two Linear layers. residual=False -> plain block, True -> residual block.

    plain   : h = ReLU(W2 ReLU(W1 h))
    residual: h = ReLU(h + W2 ReLU(W1 h))      (identity shortcut, no extra params)
    """

    def __init__(self, width, residual):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.residual = residual

    def forward(self, h):
        out = self.fc2(F.relu(self.fc1(h)))
        return F.relu(h + out) if self.residual else F.relu(out)


class DeepMLP(nn.Module):
    """Stem Linear(784->width) + n_blocks Blocks + Linear head.

    Number of Linear layers = 2 * n_blocks + 2. Plain and residual variants have
    *identical* parameter counts and FLOPs; only the shortcut differs.
    """

    def __init__(self, n_blocks, width=128, residual=False, in_dim=784, n_classes=10):
        super().__init__()
        self.stem = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([Block(width, residual) for _ in range(n_blocks)])
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):
        h = F.relu(self.stem(x.flatten(1)))
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, x, y, batch_size=2000):
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        xb, yb = normalize(x[i:i + batch_size]), y[i:i + batch_size]
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(x), correct / len(x)


def l2_penalty(model):
    """Sum of squared weights (biases excluded)."""
    return sum((p ** 2).sum() for n, p in model.named_parameters() if p.ndim > 1)


def train_model(model, data, optimizer, epochs, batch_size=64, scheduler=None,
                augment=False, l2_lambda=0.0, early_stopping_patience=None,
                shuffle_seed=0, verbose=False, tag=""):
    """Generic training loop.

    * scheduler is stepped once per epoch
    * l2_lambda adds lambda * ||W||^2 to the loss (explicit L2 regularisation)
    * early_stopping_patience: stop when val loss has not improved for that many
      epochs and restore the best weights
    Train metrics are measured on the *clean* training set in eval mode, so the
    train-vs-val gap is an honest measure of overfitting.
    """
    xtr, ytr = data["x_train"], data["y_train"]
    g = torch.Generator().manual_seed(shuffle_seed)  # identical batch order across runs
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr"]}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    stopped_epoch = epochs
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = xtr[idx], ytr[idx]
            if augment:
                xb = augment_batch(xb)
            loss = F.cross_entropy(model(normalize(xb)), yb)
            if l2_lambda > 0:
                loss = loss + l2_lambda * l2_penalty(model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        hist["lr"].append(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        tl, ta = evaluate(model, xtr, ytr)
        vl, va = evaluate(model, data["x_val"], data["y_val"])
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tl, ta, vl, va]):
            hist[k].append(v)
        if verbose:
            print(f"  [{tag}] ep {ep:3d} | train {tl:.4f}/{ta:.4f} | val {vl:.4f}/{va:.4f}")

        if vl < best_val - 1e-4:
            best_val, best_epoch, wait = vl, ep, 0
            if early_stopping_patience is not None:
                best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if early_stopping_patience is not None and wait >= early_stopping_patience:
                stopped_epoch = ep
                break

    if early_stopping_patience is not None and best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(model, data["x_test"], data["y_test"])
    return {
        "history": hist,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "epochs_run": len(hist["val_loss"]),
        "time_s": time.time() - t0,
    }


def save_json(obj, name):
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(obj, f, indent=2)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)

