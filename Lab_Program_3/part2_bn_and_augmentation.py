"""
Part 2 - Batch Normalization and Data Augmentation (2x2 controlled ablation).

Uses ResOrPlainCNN(depths=(2,2,2), widths=(16,32,64), residual=True) on a
10k CIFAR-10 training subset for 15 epochs with SGD+Nesterov (lr=0.05):
  1. No BN, No Augmentation
  2. + BatchNorm only
  3. + Augmentation only (random crop pad=4 + horizontal flip)
  4. + BatchNorm + Augmentation

Also saves the +BN+Aug checkpoint to results/rescnn_bn_aug.pt for Part 4.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS_DIR, ResOrPlainCNN, count_params, get_device,
                    load_cifar10_numpy, md_table, save_json, set_seed,
                    to_tensor_dataset, train_cnn)

EPOCHS = 15
BATCH = 128
N_SUBSET = 10000


def main():
    dev = get_device()
    data = load_cifar10_numpy()
    x_tr, y_tr = to_tensor_dataset(data["x_train"][:N_SUBSET], data["y_train"][:N_SUBSET], dev)
    x_te, y_te = to_tensor_dataset(data["x_test"], data["y_test"], dev)

    configs = [
        ("No BN, No Aug", False, False, 0.01),   # lr=0.01 because lr=0.05 without BN diverges
        ("+ BatchNorm only", True, False, 0.05),
        ("+ Augmentation only", False, True, 0.01),
        ("+ BatchNorm + Augmentation", True, True, 0.05),
    ]

    results, rows = {}, []
    for name, use_bn, use_aug, lr in configs:
        set_seed(42)
        model = ResOrPlainCNN(depths=(2, 2, 2), widths=(16, 32, 64),
                              residual=True, use_bn=use_bn).to(dev)
        params = count_params(model)
        print(f"\n--- {name} (lr={lr}, params={params:,}) ---")
        hist = train_cnn(model, x_tr, y_tr, x_te, y_te, epochs=EPOCHS, batch_size=BATCH,
                         lr=lr, use_augment=use_aug, tag=name[:18])
        results[name] = {"history": hist, "params": params, "lr": lr}
        gap = hist["train_acc"][-1] - hist["test_acc"][-1]
        rows.append({
            "Configuration": name,
            "LR": lr,
            "Final train acc": f"{hist['train_acc'][-1]:.4f}",
            "Best test acc": f"{max(hist['test_acc']):.4f}",
            "Final test acc": f"{hist['test_acc'][-1]:.4f}",
            "Gap (train-test)": f"{gap:.4f}",
            "Time (s)": f"{hist['time_s']:.1f}",
        })
        if use_bn and use_aug:
            torch.save(model.state_dict(), f"{RESULTS_DIR}/rescnn_bn_aug.pt")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ep = range(1, EPOCHS + 1)
    for name, _, _, _ in configs:
        h = results[name]["history"]
        ax[0].plot(ep, h["test_loss"], label=name)
        ax[1].plot(ep, h["test_acc"], label=f"{name} ({max(h['test_acc']):.3f})")
        gap_curve = [tr - te for tr, te in zip(h["train_acc"], h["test_acc"])]
        ax[2].plot(ep, gap_curve, label=name)
    ax[0].set_title("Test loss"); ax[0].set_ylabel("Cross-entropy")
    ax[1].set_title("Test accuracy"); ax[1].set_ylabel("Accuracy")
    ax[2].set_title("Generalization gap (train - test acc)"); ax[2].set_ylabel("Accuracy gap")
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.suptitle("Batch Normalization & Data Augmentation on ResCNN (CIFAR-10 10k subset)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_bn_augmentation.png", dpi=120)
    plt.close()

    table = md_table(rows, list(rows[0].keys()))
    print("\n" + table)
    save_json({"rows": rows, "results": results}, "part2_results.json")
    with open(f"{RESULTS_DIR}/part2_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

