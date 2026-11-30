"""
Part 1 - Plain vs Residual CNNs under controlled training conditions.

Compares Plain vs Residual CNNs at two depths:
  - Shallow (depths=(1,1,1) -> 8 conv layers)
  - Deep    (depths=(3,3,3) -> 20 conv layers)

Also records per-layer gradient norms at initialization (without BN so the
vanishing-gradient effect of depth in plain vs residual conv stacks is clear,
and with BN during training).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common import (RESULTS_DIR, ResOrPlainCNN, count_params, get_device,
                    load_cifar10_numpy, md_table, normalize, save_json,
                    set_seed, to_tensor_dataset, train_cnn)

EPOCHS = 12
BATCH = 128
N_SUBSET = 10000


def init_conv_grad_norms(depths=(3, 3, 3), residual=False, x=None, y=None):
    set_seed(42)
    m = ResOrPlainCNN(depths=depths, widths=(16, 32, 64), residual=residual, use_bn=False)
    m.train(); m.zero_grad()
    F.cross_entropy(m(normalize(x)), y).backward()
    return [mod.weight.grad.norm().item() for mod in m.modules()
            if isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (3, 3)]


def main():
    dev = get_device()
    data = load_cifar10_numpy()
    x_tr, y_tr = to_tensor_dataset(data["x_train"][:N_SUBSET], data["y_train"][:N_SUBSET], dev)
    x_te, y_te = to_tensor_dataset(data["x_test"], data["y_test"], dev)

    # Gradient norms at init (20-layer plain vs residual without BN)
    g_plain = init_conv_grad_norms((3, 3, 3), False, x_tr[:64].cpu(), y_tr[:64].cpu())
    g_res = init_conv_grad_norms((3, 3, 3), True, x_tr[:64].cpu(), y_tr[:64].cpu())

    configs = [
        ("Plain-8", (1, 1, 1), False),
        ("Residual-8", (1, 1, 1), True),
        ("Plain-20", (3, 3, 3), False),
        ("Residual-20", (3, 3, 3), True),
    ]

    results, rows = {}, []
    for name, depths, res in configs:
        set_seed(42)
        model = ResOrPlainCNN(depths=depths, widths=(16, 32, 64), residual=res, use_bn=True).to(dev)
        params = count_params(model)
        print(f"\n--- {name} (params={params:,}) ---")
        hist = train_cnn(model, x_tr, y_tr, x_te, y_te, epochs=EPOCHS, batch_size=BATCH,
                         lr=0.05, use_augment=True, tag=name)
        results[name] = {"history": hist, "params": params}
        rows.append({
            "Model": name,
            "Params": f"{params:,}",
            "Final train acc": f"{hist['train_acc'][-1]:.4f}",
            "Best test acc": f"{max(hist['test_acc']):.4f}",
            "Final test acc": f"{hist['test_acc'][-1]:.4f}",
            "Time (s)": f"{hist['time_s']:.1f}",
        })

    # Plot curves + init gradient norms
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ep = range(1, EPOCHS + 1)
    styles = {"Plain-8": ("tab:red", "--"), "Residual-8": ("tab:blue", "--"),
              "Plain-20": ("tab:red", "-"), "Residual-20": ("tab:blue", "-")}
    for name, _, _ in configs:
        h = results[name]["history"]
        c, ls = styles[name]
        ax[0].plot(ep, h["train_loss"], color=c, ls=ls, label=name)
        ax[1].plot(ep, h["test_acc"], color=c, ls=ls, label=f"{name} ({max(h['test_acc']):.3f})")
    ax[0].set_title("Train loss"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy")
    ax[1].set_title("Test accuracy"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy")

    ax[2].semilogy(range(1, len(g_plain) + 1), g_plain, "o-", color="tab:red", label="Plain-20 (no BN)")
    ax[2].semilogy(range(1, len(g_res) + 1), g_res, "o-", color="tab:blue", label="Residual-20 (no BN)")
    ax[2].set_title("3x3 Conv gradient norms @ init"); ax[2].set_xlabel("Conv layer index")
    ax[2].set_ylabel("||dL/dW||")

    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.suptitle("Plain vs Residual CNNs on CIFAR-10 (10k subset, controlled)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part1_plain_vs_residual_cnn.png", dpi=120)
    plt.close()

    table = md_table(rows, list(rows[0].keys()))
    print("\n" + table)
    save_json({"rows": rows, "results": results, "g_plain": g_plain, "g_res": g_res}, "part1_results.json")
    with open(f"{RESULTS_DIR}/part1_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

