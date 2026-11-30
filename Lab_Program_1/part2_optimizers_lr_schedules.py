"""
Part 2 - Momentum-based vs adaptive optimisers, constant vs scheduled LR.

MLP 784-256-128-10 on a 10k-image subset of Fashion-MNIST.
Optimisers  : SGD+Momentum, SGD+Nesterov (momentum-based), RMSprop, Adam (adaptive)
LR schedules: Constant, StepLR (x0.1 every 8 epochs), Cosine annealing
Everything else (init weights, batch order, epochs, batch size) is held fixed.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (MLP, RESULTS_DIR, load_fashion_mnist_subset, md_table,
                    save_json, set_seed, train_model)

EPOCHS, BATCH = 20, 64

OPTIMIZERS = {
    "SGD+Momentum": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
    "SGD+Nesterov": lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
    "RMSprop": lambda p: torch.optim.RMSprop(p, lr=1e-3),
    "Adam": lambda p: torch.optim.Adam(p, lr=1e-3),
}
SCHEDULES = {
    "Constant": lambda o: None,
    "StepLR": lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=8, gamma=0.1),
    "Cosine": lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=EPOCHS),
}


def main():
    data = load_fashion_mnist_subset(n_train=10000, n_val=2000)
    results = {}
    for oname, make_opt in OPTIMIZERS.items():
        for sname, make_sched in SCHEDULES.items():
            set_seed(42)  # identical initial weights for every run
            model = MLP(hidden=(256, 128))
            opt = make_opt(model.parameters())
            r = train_model(model, data, opt, EPOCHS, BATCH, scheduler=make_sched(opt))
            results[(oname, sname)] = r
            h = r["history"]
            print(f"{oname:13s} {sname:9s} | train loss {h['train_loss'][-1]:.4f} | "
                  f"best val acc {max(h['val_acc']):.4f} | test acc {r['test_acc']:.4f}")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(2, 4, figsize=(20, 8), sharey="row")
    for j, oname in enumerate(OPTIMIZERS):
        for sname in SCHEDULES:
            h = results[(oname, sname)]["history"]
            ep = range(1, len(h["val_loss"]) + 1)
            ax[0, j].plot(ep, h["train_loss"], "--", lw=1)
            ax[0, j].plot(ep, h["val_loss"], label=sname, color=ax[0, j].lines[-1].get_color())
            ax[1, j].plot(ep, h["val_acc"], label=sname)
        ax[0, j].set_title(oname)
        ax[0, j].set_ylabel("Loss (dashed=train, solid=val)")
        ax[1, j].set_ylabel("Validation accuracy"); ax[1, j].set_xlabel("Epoch")
        ax[0, j].legend(); ax[1, j].legend()
        for a in ax[:, j]:
            a.grid(alpha=.3)
    ax[1, 0].set_ylim(0.70, 0.91)
    plt.suptitle("Optimisers x LR schedules (MLP on Fashion-MNIST subset)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_optimizers_curves.png", dpi=120)
    plt.close()

    # LR schedule shapes
    plt.figure(figsize=(6, 4))
    for sname in SCHEDULES:
        plt.plot(range(1, EPOCHS + 1), results[("Adam", sname)]["history"]["lr"], label=sname)
    plt.xlabel("Epoch"); plt.ylabel("LR (relative to base lr=1e-3)")
    plt.title("Learning-rate schedules"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_lr_schedules.png", dpi=120)
    plt.close()

    # grouped bar chart of test accuracy
    fig, a = plt.subplots(figsize=(9, 4.5))
    w = 0.25
    for k, sname in enumerate(SCHEDULES):
        vals = [results[(o, sname)]["test_acc"] for o in OPTIMIZERS]
        bars = a.bar([i + (k - 1) * w for i in range(len(OPTIMIZERS))], vals, w, label=sname)
        a.bar_label(bars, fmt="%.3f", fontsize=7)
    a.set_xticks(range(len(OPTIMIZERS))); a.set_xticklabels(OPTIMIZERS)
    a.set_ylim(0.84, 0.90); a.set_ylabel("Test accuracy"); a.legend()
    a.set_title("Test accuracy by optimiser and LR schedule"); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_test_accuracy.png", dpi=120)
    plt.close()

    # ---------------- summary ----------------
    rows = []
    for (o, s), r in results.items():
        h = r["history"]
        hit = [i + 1 for i, v in enumerate(h["val_acc"]) if v >= 0.85]
        rows.append({
            "Optimizer": o, "LR schedule": s,
            "Final train loss": f"{h['train_loss'][-1]:.4f}",
            "Final val loss": f"{h['val_loss'][-1]:.4f}",
            "Min val loss": f"{min(h['val_loss']):.4f}",
            "Best val acc": f"{max(h['val_acc']):.4f}",
            "Test acc": f"{r['test_acc']:.4f}",
            "Epoch val acc>=85%": hit[0] if hit else "-",
            "Time (s)": f"{r['time_s']:.1f}",
        })
    table = md_table(rows, list(rows[0].keys()))
    print(table)
    save_json({f"{o}|{s}": r for (o, s), r in results.items()}, "part2_results.json")
    with open(f"{RESULTS_DIR}/part2_summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

