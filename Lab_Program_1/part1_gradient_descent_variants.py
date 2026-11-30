"""
Part 1 - Batch vs Stochastic vs Mini-batch Gradient Descent (from scratch, NumPy).

Small dataset: 200 points of a noisy 1-D linear relation  y = 3x + 2 + eps.
Model: y_hat = w*x + b, loss: MSE. The three variants differ only in how many
samples are used to estimate the gradient for each parameter update:

    Batch GD       : all N samples  -> 1 update / epoch   (exact gradient)
    Stochastic GD  : 1 sample       -> N updates / epoch  (very noisy gradient)
    Mini-batch GD  : B samples      -> N/B updates / epoch (compromise)
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, md_table, save_json

SEED, N, LR, EPOCHS, MINI_BATCH = 0, 200, 0.05, 30, 16
W0, B0 = -4.0, 8.0  # deliberately bad initialisation


def make_data():
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-2, 2, N)
    y = 3.0 * x + 2.0 + rng.normal(0, 1.0, N)
    return x, y


def mse(w, b, x, y):
    return np.mean((w * x + b - y) ** 2)


def grads(w, b, x, y):
    err = w * x + b - y
    return 2 * np.mean(err * x), 2 * np.mean(err)


def gradient_descent(x, y, batch_size, lr=LR, epochs=EPOCHS, seed=SEED):
    rng = np.random.default_rng(seed)
    w, b = W0, B0
    path = [(w, b)]
    epoch_loss = [mse(w, b, x, y)]
    step_loss = [mse(w, b, x, y)]
    t0 = time.perf_counter()
    for _ in range(epochs):
        idx = rng.permutation(len(x))
        for i in range(0, len(x), batch_size):
            bi = idx[i:i + batch_size]
            gw, gb = grads(w, b, x[bi], y[bi])
            w, b = w - lr * gw, b - lr * gb
            path.append((w, b))
            step_loss.append(mse(w, b, x, y))
        epoch_loss.append(mse(w, b, x, y))
    return {
        "w": w, "b": b, "path": np.array(path),
        "epoch_loss": np.array(epoch_loss), "step_loss": np.array(step_loss),
        "updates": len(path) - 1, "time_ms": 1000 * (time.perf_counter() - t0),
    }


def main():
    x, y = make_data()
    # closed-form optimum (normal equation) as a reference
    X = np.c_[x, np.ones_like(x)]
    w_star, b_star = np.linalg.lstsq(X, y, rcond=None)[0]
    loss_star = mse(w_star, b_star, x, y)

    variants = {
        "Batch GD (B=N)": N,
        "Stochastic GD (B=1)": 1,
        f"Mini-batch GD (B={MINI_BATCH})": MINI_BATCH,
    }
    res = {name: gradient_descent(x, y, bs) for name, bs in variants.items()}
    colors = dict(zip(variants, ["tab:blue", "tab:red", "tab:green"]))

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for name, r in res.items():
        ax[0].plot(r["epoch_loss"], label=name, color=colors[name], lw=2)
        ax[1].plot(np.arange(len(r["step_loss"])), r["step_loss"], label=name,
                   color=colors[name], lw=1)
    for a in ax[:2]:
        a.axhline(loss_star, color="k", ls="--", lw=1, label="Optimal MSE")
        a.set_yscale("log"); a.set_ylabel("Full-dataset MSE"); a.legend(); a.grid(alpha=.3)
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Loss vs epochs")
    ax[1].set_xscale("symlog", linthresh=1); ax[1].set_xlim(left=0); ax[1].set_xlabel("Parameter updates (symlog)")
    ax[1].set_title("Loss vs number of updates")

    ws, bs = np.meshgrid(np.linspace(-5, 6, 200), np.linspace(-3, 10, 200))
    Z = np.mean((ws[..., None] * x + bs[..., None] - y) ** 2, axis=-1)
    ax[2].contour(ws, bs, Z, levels=np.logspace(0, 2.3, 20), cmap="gray", alpha=.6)
    for name, r in res.items():
        p = r["path"]
        ax[2].plot(p[:, 0], p[:, 1], "-", color=colors[name], lw=1,
                   alpha=.8 if "Batch" in name else .5, label=name)
    ax[2].plot(W0, B0, "ko", label="start")
    ax[2].plot(w_star, b_star, "k*", ms=15, label="optimum")
    ax[2].set_xlabel("w"); ax[2].set_ylabel("b"); ax[2].set_title("Parameter trajectories")
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part1_gd_variants.png", dpi=130)
    plt.close()

    # data + fitted lines
    plt.figure(figsize=(6, 4.5))
    plt.scatter(x, y, s=10, alpha=.5, label="data")
    xs = np.linspace(-2, 2, 10)
    for name, r in res.items():
        plt.plot(xs, r["w"] * xs + r["b"], color=colors[name], label=name)
    plt.plot(xs, w_star * xs + b_star, "k--", label="closed form")
    plt.legend(fontsize=8); plt.title("Dataset and fitted lines"); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part1_fits.png", dpi=130)
    plt.close()

    # ---------------- summary ----------------
    rows = []
    for name, r in res.items():
        # epochs needed to reach within 5% of optimal loss
        hit = np.where(r["epoch_loss"] <= 1.05 * loss_star)[0]
        last_epoch_std = np.std(r["step_loss"][-(r["updates"] // EPOCHS):])
        rows.append({
            "Variant": name,
            "Updates/epoch": r["updates"] // EPOCHS,
            "Total updates": r["updates"],
            "Final w": f"{r['w']:.3f}", "Final b": f"{r['b']:.3f}",
            "Final MSE": f"{r['epoch_loss'][-1]:.4f}",
            "Epochs to <=1.05*opt": int(hit[0]) if len(hit) else "not reached",
            "Loss std (last epoch)": f"{last_epoch_std:.4f}",
            "Time (ms)": f"{r['time_ms']:.1f}",
        })
    header = (f"Closed-form optimum: w*={w_star:.3f}, b*={b_star:.3f}, "
              f"MSE*={loss_star:.4f}  (lr={LR}, epochs={EPOCHS})")
    table = md_table(rows, list(rows[0].keys()))
    print(header); print(table)
    save_json({"optimum": {"w": w_star, "b": b_star, "mse": loss_star}, "rows": rows},
              "part1_summary.json")
    with open(f"{RESULTS_DIR}/part1_summary.md", "w") as f:
        f.write(header + "\n\n" + table + "\n")


if __name__ == "__main__":
    main()
