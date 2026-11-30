"""
Part 4 - Plain vs Residual MLPs under controlled training conditions.

For each depth, a plain and a residual network are built with *identical*
layers, parameter count, initial weights (same seed), batch order, optimiser
(SGD+momentum 0.9, lr 0.01), batch size, epochs and data. The only difference
is the identity shortcut  h <- ReLU(h + F(h))  vs  h <- ReLU(F(h)).

We also record the per-layer gradient norm at initialisation to show why
deep plain networks are hard to train (vanishing gradients).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common import (DeepMLP, RESULTS_DIR, count_params, load_fashion_mnist_subset,
                    md_table, normalize, save_json, set_seed, train_model)

EPOCHS, BATCH, LR, WIDTH = 15, 64, 0.01, 128
N_BLOCKS = [2, 4, 8, 16]  # -> 6, 10, 18, 34 Linear layers


def init_grad_norms(model, data):
    """Gradient L2-norm of every Linear weight for one batch at initialisation."""
    model.train(); model.zero_grad()
    x, y = data["x_train"][:256], data["y_train"][:256]
    F.cross_entropy(model(normalize(x)), y).backward()
    return [m.weight.grad.norm().item() for m in model.modules()
            if isinstance(m, torch.nn.Linear)]


def main():
    data = load_fashion_mnist_subset(n_train=10000, n_val=2000)
    results, grad_norms = {}, {}
    for nb in N_BLOCKS:
        for residual in (False, True):
            name = f"{'Residual' if residual else 'Plain'}-{2 * nb + 2}"
            set_seed(42)
            model = DeepMLP(nb, WIDTH, residual)
            grad_norms[name] = init_grad_norms(model, data)
            set_seed(42)
            model = DeepMLP(nb, WIDTH, residual)  # fresh, identical init
            opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
            r = train_model(model, data, opt, EPOCHS, BATCH)
            r["params"] = count_params(model)
            r["depth"] = 2 * nb + 2
            r["residual"] = residual
            results[name] = r
            h = r["history"]
            print(f"{name:12s} params {r['params']:7d} | train loss {h['train_loss'][-1]:.4f} "
                  f"| val acc {h['val_acc'][-1]:.4f} | test acc {r['test_acc']:.4f}")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(2, len(N_BLOCKS), figsize=(5 * len(N_BLOCKS), 8))
    for j, nb in enumerate(N_BLOCKS):
        d = 2 * nb + 2
        for kind, c in (("Plain", "tab:red"), ("Residual", "tab:blue")):
            h = results[f"{kind}-{d}"]["history"]
            ep = range(1, EPOCHS + 1)
            ax[0, j].plot(ep, h["train_loss"], color=c, ls="--", label=f"{kind} train")
            ax[0, j].plot(ep, h["val_loss"], color=c, label=f"{kind} val")
            ax[1, j].plot(ep, h["val_acc"], color=c, label=kind)
        ax[0, j].set_title(f"{d} Linear layers"); ax[0, j].set_ylabel("Loss")
        ax[1, j].set_ylabel("Validation accuracy"); ax[1, j].set_xlabel("Epoch")
        ax[1, j].set_ylim(0, 0.95)
        for a in ax[:, j]:
            a.grid(alpha=.3); a.legend(fontsize=8)
    plt.suptitle("Plain vs Residual MLP (same params, init, optimiser, data, epochs)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_plain_vs_residual_curves.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    depths = [2 * nb + 2 for nb in N_BLOCKS]
    for kind, c in (("Plain", "tab:red"), ("Residual", "tab:blue")):
        ax[0].plot(depths, [results[f"{kind}-{d}"]["test_acc"] for d in depths], "o-",
                   color=c, label=kind)
    ax[0].set_xlabel("Number of Linear layers"); ax[0].set_ylabel("Test accuracy")
    ax[0].set_title("Test accuracy vs depth"); ax[0].grid(alpha=.3); ax[0].legend()
    d = depths[-1]
    for kind, c in (("Plain", "tab:red"), ("Residual", "tab:blue")):
        g = grad_norms[f"{kind}-{d}"]
        ax[1].semilogy(range(1, len(g) + 1), g, "o-", color=c, label=kind)
    ax[1].set_xlabel("Layer index (1 = input layer)"); ax[1].set_ylabel("||dL/dW|| at init")
    ax[1].set_title(f"Per-layer gradient norm at initialisation ({d} layers)")
    ax[1].grid(alpha=.3); ax[1].legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part4_depth_and_gradients.png", dpi=110)
    plt.close()

    # ---------------- summary ----------------
    rows = []
    for name, r in results.items():
        h = r["history"]; g = grad_norms[name]
        rows.append({
            "Model": name, "Params": r["params"],
            "Train loss (ep1)": f"{h['train_loss'][0]:.4f}",
            "Final train loss": f"{h['train_loss'][-1]:.4f}",
            "Final val acc": f"{h['val_acc'][-1]:.4f}",
            "Test acc": f"{r['test_acc']:.4f}",
            "Grad norm first/last layer @init": f"{g[0] / g[-1]:.2e}",
            "Time (s)": f"{r['time_s']:.1f}",
        })
    table = md_table(rows, list(rows[0].keys()))
    print(table)
    save_json({"results": results, "init_grad_norms": grad_norms}, "part4_results.json")
    with open(f"{RESULTS_DIR}/part4_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

