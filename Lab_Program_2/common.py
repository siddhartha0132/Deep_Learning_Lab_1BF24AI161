"""
Shared utilities for Lab Program 2 (Continuous Evaluation).

* CIFAR-10 loading through the Hugging Face `datasets` library (cached as .npy)
* GPU/MPS-friendly vectorised augmentation (random crop with padding + h-flip)
* A configurable basic CNN (kernel size / stride / padding / pooling selectable)
* Training + evaluation loops
"""

import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
# keep the Hugging Face cache inside the (git-ignored) data folder
os.environ.setdefault("HF_HOME", os.path.join(DATA_DIR, "hf_home"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_ID = "uoft-cs/cifar10"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Data (via Hugging Face datasets)
# --------------------------------------------------------------------------- #
def load_cifar10_numpy():
    """Return dict with uint8 arrays x_* [N,32,32,3] and int64 labels y_*.

    The first call downloads `uoft-cs/cifar10` from the Hugging Face Hub and
    decodes the PNG images once; the arrays are then cached as .npy files.
    """
    cache = os.path.join(DATA_DIR, "cifar10_npy")
    files = {k: os.path.join(cache, f"{k}.npy") for k in ["x_train", "y_train", "x_test", "y_test"]}
    if all(os.path.exists(f) for f in files.values()):
        return {k: np.load(f) for k, f in files.items()}

    from datasets import load_dataset
    ds = load_dataset(CIFAR_ID)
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
    """uint8 NHWC numpy -> float NCHW tensor in [0,1] on device."""
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)
    return x.to(device), torch.from_numpy(y).to(device)


def normalize(x):
    return (x - CIFAR_MEAN.to(x.device)) / CIFAR_STD.to(x.device)


def augment(x, pad=4):
    """Random crop (zero-pad by `pad`, crop back to 32x32) + random horizontal flip.

    Fully vectorised with advanced indexing so it runs on GPU/MPS.
    """
    n, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (oy[:, None] + torch.arange(h, device=x.device))[:, :, None]   # n,h,1
    cols = (ox[:, None] + torch.arange(w, device=x.device))[:, None, :]   # n,1,w
    nidx = torch.arange(n, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[nidx, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class BasicCNN(nn.Module):
    """Three conv stages -> global average pool -> FC classifier.

    Each stage: Conv(k, stride=conv_stride, padding) -> BN -> ReLU
                [Conv(k, padding) -> BN -> ReLU]  (if two_convs)
                downsample with MaxPool(2) (or nothing if conv_stride=2 does it)

    kernel_size, padding ('same' => k//2, 'valid' => 0) and the downsampling
    method are configurable so that Part 3 can ablate them.
    """

    def __init__(self, channels=(32, 64, 128), kernel_size=3, padding="same",
                 downsample="maxpool", two_convs=True, dropout=0.3, n_classes=10):
        super().__init__()
        p = kernel_size // 2 if padding == "same" else 0
        layers, c_in = [], 3
        for c in channels:
            s = 2 if downsample == "stride" else 1
            layers += [nn.Conv2d(c_in, c, kernel_size, stride=s, padding=p, bias=False),
                       nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            if two_convs:
                layers += [nn.Conv2d(c, c, kernel_size, padding=p, bias=False),
                           nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            if downsample == "maxpool":
                layers.append(nn.MaxPool2d(2, 2))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def feature_map_shapes(model, input_shape=(1, 3, 32, 32)):
    """List of (layer name, output shape) for every Conv/Pool layer."""
    shapes, x = [], torch.zeros(input_shape)
    model = model.cpu().eval()
    with torch.no_grad():
        for i, layer in enumerate(model.features):
            x = layer(x)
            if isinstance(layer, (nn.Conv2d, nn.MaxPool2d)):
                shapes.append((f"{i}:{layer.__class__.__name__}", tuple(x.shape[1:])))
    return shapes


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, x, y, batch_size=1000, return_preds=False):
    model.eval()
    loss_sum, correct, preds = 0.0, 0, []
    for i in range(0, len(x), batch_size):
        out = model(normalize(x[i:i + batch_size]))
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        p = out.argmax(1)
        correct += (p == yb).sum().item()
        if return_preds:
            preds.append(p.cpu())
    res = (loss_sum / len(x), correct / len(x))
    return res + (torch.cat(preds).numpy(),) if return_preds else res


def train(model, x_tr, y_tr, x_te, y_te, epochs, batch_size=128, lr=0.05,
          weight_decay=5e-4, use_augment=True, seed=0, verbose=True, tag=""):
    """SGD + Nesterov momentum with a OneCycle learning-rate schedule."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=weight_decay)
    steps = epochs * ((len(x_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.25)
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ["train_loss", "train_acc", "test_loss", "test_acc", "lr"]}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g).to(x_tr.device)
        run_loss, run_correct = 0.0, 0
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
            sched.step()
            run_loss += loss.item() * len(idx)
            run_correct += (out.argmax(1) == yb).sum().item()
        tl, ta = run_loss / len(x_tr), run_correct / len(x_tr)
        vl, va = evaluate(model, x_te, y_te)
        for k, v in zip(["train_loss", "train_acc", "test_loss", "test_acc", "lr"],
                        [tl, ta, vl, va, opt.param_groups[0]["lr"]]):
            hist[k].append(v)
        if verbose:
            print(f"  [{tag}] epoch {ep:2d}/{epochs} | train loss {tl:.4f} acc {ta:.4f} | "
                  f"test loss {vl:.4f} acc {va:.4f} | {time.time() - t0:.0f}s", flush=True)
    hist["time_s"] = time.time() - t0
    return hist


def save_json(obj, name):
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, default=str)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)

