"""
Shared utilities for Lab Program 3 (Continuous Evaluation).

* Reuses cached CIFAR-10 .npy arrays from ../data/cifar10_npy (or downloads via HF datasets)
* Configurable Plain & Residual CNNs with optional BatchNorm
* Vectorised data augmentation (random crop + horizontal flip)
* Training and evaluation loops
"""

import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(DATA_DIR, "hf_home"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        try:
            torch.zeros(1, device="mps")
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_cifar10_numpy():
    cache = os.path.join(DATA_DIR, "cifar10_npy")
    files = {k: os.path.join(cache, f"{k}.npy") for k in ["x_train", "y_train", "x_test", "y_test"]}
    if all(os.path.exists(f) for f in files.values()):
        return {k: np.load(f) for k, f in files.items()}

    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10")
    out = {}
    for split in ["train", "test"]:
        d = ds[split]
        out[f"x_{split}"] = np.stack([np.asarray(im.convert("RGB")) for im in d["img"]]).astype(np.uint8)
        out[f"y_{split}"] = np.asarray(d["label"], dtype=np.int64)
    os.makedirs(cache, exist_ok=True)
    for k, f in files.items():
        np.save(f, out[k])
    return out


def to_tensor_dataset(x_uint8, y, device):
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)
    return x.to(device), torch.from_numpy(y).to(device)


def normalize(x):
    return (x - CIFAR_MEAN.to(x.device)) / CIFAR_STD.to(x.device)


def augment(x, pad=4):
    """Random crop (pad=4 -> 32x32) + random horizontal flip."""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (oy[:, None] + torch.arange(h, device=x.device))[:, :, None]
    cols = (ox[:, None] + torch.arange(w, device=x.device))[:, None, :]
    nidx = torch.arange(n, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[nidx, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# --------------------------------------------------------------------------- #
# Plain & Residual CNN
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    """Two 3x3 conv layers with optional BatchNorm and optional residual shortcut."""

    def __init__(self, in_c, out_c, stride=1, residual=False, use_bn=True):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(out_c) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(out_c) if use_bn else nn.Identity()

        if residual and (stride != 1 or in_c != out_c):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=not use_bn),
                nn.BatchNorm2d(out_c) if use_bn else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResOrPlainCNN(nn.Module):
    """ResNet-style CIFAR-10 CNN supporting both plain and residual modes."""

    def __init__(self, depths=(2, 2, 2), widths=(16, 32, 64), residual=True, use_bn=True, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(widths[0]) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
        )
        stages = []
        in_c = widths[0]
        for s_idx, (n_blk, out_c) in enumerate(zip(depths, widths)):
            blks = []
            for b_idx in range(n_blk):
                stride = 2 if (s_idx > 0 and b_idx == 0) else 1
                blks.append(ConvBlock(in_c, out_c, stride=stride, residual=residual, use_bn=use_bn))
                in_c = out_c
            stages.append(nn.Sequential(*blks))
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(widths[-1], n_classes)

    def forward(self, x):
        h = self.stem(x)
        for st in self.stages:
            h = st(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Training & Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, x, y, batch_size=500):
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        out = model(normalize(x[i:i + batch_size]))
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(x), correct / len(x)


def train_cnn(model, x_tr, y_tr, x_te, y_te, epochs=12, batch_size=128, lr=0.05,
              use_augment=True, seed=0, tag=""):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ["train_loss", "train_acc", "test_loss", "test_acc"]}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g).to(x_tr.device)
        run_loss, run_corr = 0.0, 0
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            if use_augment:
                xb = augment(xb)
            out = model(normalize(xb))
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            run_corr += (out.argmax(1) == yb).sum().item()
        sched.step()
        tl, ta = run_loss / len(x_tr), run_corr / len(x_tr)
        vl, va = evaluate(model, x_te, y_te)
        for k, v in zip(["train_loss", "train_acc", "test_loss", "test_acc"], [tl, ta, vl, va]):
            hist[k].append(v)
        print(f"  [{tag}] ep {ep:2d}/{epochs} | train {tl:.4f}/{ta:.4f} | test {vl:.4f}/{va:.4f} | {time.time()-t0:.0f}s", flush=True)
    hist["time_s"] = time.time() - t0
    return hist


def save_json(obj, name):
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, default=str)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)

