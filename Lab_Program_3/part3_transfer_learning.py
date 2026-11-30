"""
Part 3 - Transfer learning with a pretrained lightweight CNN (MobileNetV3-Small).

Compares on a CIFAR-10 subset (4,000 train, 2,000 test, resized to 96x96):
  1. Frozen feature extraction: backbone frozen, only classifier head trained.
  2. Partial fine-tuning: last 4 feature blocks + classifier head unfrozen
     with differential learning rates (backbone lr=2e-4, head lr=1e-3).
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from common import (RESULTS_DIR, get_device, load_cifar10_numpy, md_table,
                    save_json, set_seed, to_tensor_dataset)

N_TRAIN = 4000
N_TEST = 2000
EPOCHS = 8
BATCH = 64
IMG_SIZE = 96

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep_imagenet(x, train_mode=False):
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    if train_mode:
        flip = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def build_mobilenet(partial_finetune=False):
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_feats = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_feats, 10)

    for p in model.features.parameters():
        p.requires_grad = False
    if partial_finetune:
        for block in model.features[-4:]:
            for p in block.parameters():
                p.requires_grad = True
    return model


@torch.no_grad()
def eval_mobilenet(model, x, y, batch_size=128):
    model.eval()
    loss_sum, corr = 0.0, 0
    for i in range(0, len(x), batch_size):
        xb = prep_imagenet(x[i:i + batch_size], train_mode=False)
        yb = y[i:i + batch_size]
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        corr += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(x), corr / len(x)


def run_mode(name, partial_finetune, x_tr, y_tr, x_te, y_te, dev):
    set_seed(42)
    model = build_mobilenet(partial_finetune=partial_finetune).to(dev)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if partial_finetune:
        backbone_params = [p for b in model.features[-4:] for p in b.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([
            {"params": backbone_params, "lr": 2e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    g = torch.Generator().manual_seed(0)
    hist = {k: [] for k in ["train_loss", "train_acc", "test_loss", "test_acc"]}
    t0 = time.time()
    print(f"\n--- {name} (trainable {train_p:,} / {total_p:,} params) ---")
    for ep in range(1, EPOCHS + 1):
        model.train()
        # keep frozen BN layers in eval mode during frozen feature extraction
        if not partial_finetune:
            model.features.eval()
        perm = torch.randperm(len(x_tr), generator=g).to(x_tr.device)
        rl, rc = 0.0, 0
        for i in range(0, len(x_tr), BATCH):
            idx = perm[i:i + BATCH]
            xb = prep_imagenet(x_tr[idx], train_mode=True)
            yb = y_tr[idx]
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rl += loss.item() * len(idx)
            rc += (out.argmax(1) == yb).sum().item()
        tl, ta = rl / len(x_tr), rc / len(x_tr)
        vl, va = eval_mobilenet(model, x_te, y_te)
        for k, v in zip(["train_loss", "train_acc", "test_loss", "test_acc"], [tl, ta, vl, va]):
            hist[k].append(v)
        print(f"  [{name}] ep {ep}/{EPOCHS} | train {tl:.4f}/{ta:.4f} | test {vl:.4f}/{va:.4f} | {time.time()-t0:.0f}s", flush=True)

    hist["time_s"] = time.time() - t0
    if partial_finetune:
        torch.save(model.state_dict(), f"{RESULTS_DIR}/mobilenetv3_finetuned.pt")
    return hist, train_p, total_p


def main():
    dev = get_device()
    data = load_cifar10_numpy()
    x_tr, y_tr = to_tensor_dataset(data["x_train"][:N_TRAIN], data["y_train"][:N_TRAIN], dev)
    x_te, y_te = to_tensor_dataset(data["x_test"][:N_TEST], data["y_test"][:N_TEST], dev)

    results, rows = {}, []
    for name, pf in [("Frozen Feature Extraction", False), ("Partial Fine-Tuning (last 4 blocks)", True)]:
        h, tp, tot = run_mode(name, pf, x_tr, y_tr, x_te, y_te, dev)
        results[name] = {"history": h, "trainable_params": tp, "total_params": tot}
        rows.append({
            "Mode": name,
            "Trainable params": f"{tp:,} ({100*tp/tot:.1f}%)",
            "Final train acc": f"{h['train_acc'][-1]:.4f}",
            "Best test acc": f"{max(h['test_acc']):.4f}",
            "Final test acc": f"{h['test_acc'][-1]:.4f}",
            "Time (s)": f"{h['time_s']:.1f}",
        })

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ep = range(1, EPOCHS + 1)
    for name in results:
        h = results[name]["history"]
        ax[0].plot(ep, h["test_loss"], "o-", label=name)
        ax[1].plot(ep, h["test_acc"], "o-", label=f"{name} ({max(h['test_acc']):.3f})")
    ax[0].set_title("Test loss"); ax[0].set_ylabel("Cross-entropy")
    ax[1].set_title("Test accuracy"); ax[1].set_ylabel("Accuracy")
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.suptitle(f"MobileNetV3-Small on CIFAR-10 subset ({N_TRAIN} train / {N_TEST} test, 96x96)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_transfer_learning.png", dpi=120)
    plt.close()

    table = md_table(rows, list(rows[0].keys()))
    print("\n" + table)
    save_json({"rows": rows, "results": results}, "part3_results.json")
    with open(f"{RESULTS_DIR}/part3_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

