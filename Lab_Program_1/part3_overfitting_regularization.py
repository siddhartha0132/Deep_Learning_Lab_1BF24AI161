"""
Part 3 - Overfitting, regularisation and early stopping.

To make overfitting visible we deliberately use a *small* training set
(2,000 images) and a *large* MLP (784-512-512-10, ~670k params) trained for
many epochs with Adam. We then compare:

    Baseline (no regularisation)
    Dropout p=0.3 / p=0.5
    L2 weight penalty lambda=1e-4 / 1e-3  (explicit lambda*||W||^2 in the loss)
    Data augmentation (random shift +-2px, rotation +-10 deg, horizontal flip)
    Early stopping on the baseline (patience 10, restore best weights)
    Combined: Dropout 0.3 + L2 1e-4 + augmentation + early stopping
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (MLP, RESULTS_DIR, augment_batch, load_fashion_mnist_subset,
                    md_table, save_json, set_seed, train_model)

EPOCHS, BATCH, LR = 100, 64, 1e-3

CONFIGS = {
    "Baseline": dict(),
    "Dropout 0.3": dict(dropout=0.3),
    "Dropout 0.5": dict(dropout=0.5),
    "L2 1e-4": dict(l2=1e-4),
    "L2 1e-3": dict(l2=1e-3),
    "Augmentation": dict(augment=True),
    "Baseline + EarlyStop": dict(es=10),
    "Dropout+L2+Aug + EarlyStop": dict(dropout=0.3, l2=1e-4, augment=True, es=10),
}


def save_augmentation_examples(data):
    torch.manual_seed(0)
    x = data["x_train"][:8]
    rows = [x] + [augment_batch(x) for _ in range(3)]
    fig, ax = plt.subplots(4, 8, figsize=(10, 5.3))
    for r, xb in enumerate(rows):
        for c in range(8):
            ax[r, c].imshow(xb[c, 0], cmap="gray"); ax[r, c].axis("off")
        ax[r, 0].set_title("original" if r == 0 else f"augmented #{r}", fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_augmentation_examples.png", dpi=110)
    plt.close()


def main():
    data = load_fashion_mnist_subset(n_train=2000, n_val=2000)
    save_augmentation_examples(data)

    results = {}
    for name, cfg in CONFIGS.items():
        set_seed(42)
        model = MLP(hidden=(512, 512), dropout=cfg.get("dropout", 0.0))
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        r = train_model(model, data, opt, EPOCHS, BATCH, augment=cfg.get("augment", False),
                        l2_lambda=cfg.get("l2", 0.0),
                        early_stopping_patience=cfg.get("es"))
        results[name] = r
        h = r["history"]
        print(f"{name:28s} | epochs {r['epochs_run']:3d} | train acc {h['train_acc'][-1]:.4f} "
              f"| val acc {h['val_acc'][-1]:.4f} | test acc {r['test_acc']:.4f}")

    # ---------------- plots ----------------
    names = list(CONFIGS)
    fig, ax = plt.subplots(2, 4, figsize=(20, 8), sharey=True)
    for a, name in zip(ax.flat, names):
        r = results[name]; h = r["history"]
        ep = range(1, len(h["val_loss"]) + 1)
        a.plot(ep, h["train_loss"], label="train loss")
        a.plot(ep, h["val_loss"], label="val loss")
        a.axvline(r["best_epoch"], color="gray", ls=":", label=f"min val loss (ep {r['best_epoch']})")
        if r["epochs_run"] < EPOCHS:
            a.axvline(r["epochs_run"], color="red", ls="--", label=f"early stop (ep {r['epochs_run']})")
        a.set_title(f"{name}\ntest acc = {r['test_acc']:.4f}")
        a.set_xlabel("Epoch"); a.set_ylim(0, 1.5); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0, 0].set_ylabel("Cross-entropy"); ax[1, 0].set_ylabel("Cross-entropy")
    plt.suptitle("Overfitting and regularisation (2k training images, MLP 784-512-512-10)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_loss_curves.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for name in names:
        h = results[name]["history"]
        ax[0].plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], label=name)
        gap = [t - v for t, v in zip(h["train_acc"], h["val_acc"])]
        ax[1].plot(range(1, len(gap) + 1), gap, label=name)
    ax[0].set_title("Validation accuracy"); ax[1].set_title("Generalisation gap (train acc - val acc)")
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_val_acc_and_gap.png", dpi=110)
    plt.close()

    fig, a = plt.subplots(figsize=(11, 4.5))
    tr = [results[n]["history"]["train_acc"][-1] for n in names]
    te = [results[n]["test_acc"] for n in names]
    xs = range(len(names))
    b1 = a.bar([i - 0.2 for i in xs], tr, 0.4, label="Train acc (final weights)")
    b2 = a.bar([i + 0.2 for i in xs], te, 0.4, label="Test acc")
    a.bar_label(b1, fmt="%.3f", fontsize=7); a.bar_label(b2, fmt="%.3f", fontsize=7)
    a.set_xticks(list(xs)); a.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    a.set_ylim(0.75, 1.02); a.legend(); a.set_title("Train vs test accuracy")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_train_vs_test.png", dpi=110)
    plt.close()

    # ---------------- summary ----------------
    rows = []
    for name in names:
        r = results[name]; h = r["history"]
        last = -1
        if r["epochs_run"] < EPOCHS:  # weights restored to best epoch
            last = r["best_epoch"] - 1
        rows.append({
            "Configuration": name,
            "Epochs run": r["epochs_run"],
            "Best epoch (min val loss)": r["best_epoch"],
            "Train acc": f"{h['train_acc'][last]:.4f}",
            "Val acc": f"{h['val_acc'][last]:.4f}",
            "Gap (train-val)": f"{h['train_acc'][last] - h['val_acc'][last]:.4f}",
            "Min val loss": f"{min(h['val_loss']):.4f}",
            "Final val loss": f"{h['val_loss'][last]:.4f}",
            "Test acc": f"{r['test_acc']:.4f}",
        })
    table = md_table(rows, list(rows[0].keys()))
    print(table)
    save_json(results, "part3_results.json")
    with open(f"{RESULTS_DIR}/part3_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

