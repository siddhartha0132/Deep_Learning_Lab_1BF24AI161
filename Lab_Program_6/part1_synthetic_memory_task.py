"""
Part 1 - Synthetic Memory Task (Adding Problem): SimpleRNN vs LSTM vs GRU.

Each sequence of length T has 2 features per step: (x_t, m_t), where x_t ~ U(0,1)
and m_t = 1 at two random positions (one in [0, T/2), one in [T/2, T)), else 0.
Target: y = x_{t1} + x_{t2}  (trivial mean-predictor MSE = 1/6 ~= 0.1667).

Evaluated at T=25 and T=60 under identical training conditions.
"""

import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_adding_data(n, T, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n, T)).astype(np.float32)
    m = np.zeros((n, T), dtype=np.float32)
    t1 = rng.integers(0, T // 2, size=n)
    t2 = rng.integers(T // 2, T, size=n)
    m[np.arange(n), t1] = 1.0
    m[np.arange(n), t2] = 1.0
    X = np.stack([x, m], axis=-1)  # (n, T, 2)
    y = (x[np.arange(n), t1] + x[np.arange(n), t2]).astype(np.float32)[:, None]
    return torch.from_numpy(X), torch.from_numpy(y)


class MemoryModel(nn.Module):
    def __init__(self, kind="RNN", hidden=64):
        super().__init__()
        cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
        self.rnn = cls(2, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


def train_memory(kind, T, epochs=35, batch_size=128, lr=3e-3):
    X_tr, y_tr = make_adding_data(2500, T, seed=1)
    X_te, y_te = make_adding_data(500, T, seed=2)

    set_seed(42)
    model = MemoryModel(kind=kind, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(0)

    val_mse = []
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), generator=g)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            pred = model(X_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_mse.append(loss_fn(model(X_te), y_te).item())
    return val_mse, time.time() - t0


def main():
    lengths = [25, 60]
    kinds = ["RNN", "LSTM", "GRU"]
    results = {}
    rows = []

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for j, T in enumerate(lengths):
        for kind in kinds:
            mse_curve, dt = train_memory(kind, T)
            results[f"{kind}_T{T}"] = {"mse": mse_curve, "time_s": dt}
            ax[j].plot(range(1, len(mse_curve) + 1), mse_curve, lw=2,
                       label=f"{kind} (final {mse_curve[-1]:.4f})")
            rows.append({
                "Model": kind, "Seq Len T": T,
                "Final Test MSE": f"{mse_curve[-1]:.4f}",
                "Best Test MSE": f"{min(mse_curve):.4f}",
                "Solved (<0.02)": "YES" if min(mse_curve) < 0.02 else "NO",
                "Time (s)": f"{dt:.1f}",
            })
            print(f"T={T:2d} | {kind:4s} | final MSE {mse_curve[-1]:.4f} | best {min(mse_curve):.4f} | {dt:.1f}s")
        ax[j].axhline(1 / 6, color="gray", ls="--", lw=1, label="Random baseline (0.167)")
        ax[j].set_title(f"Adding Problem (T={T})"); ax[j].set_xlabel("Epoch")
        ax[j].set_ylabel("Test MSE"); ax[j].grid(alpha=0.3); ax[j].legend(fontsize=8)

    plt.suptitle("Synthetic Memory Task: SimpleRNN vs LSTM vs GRU")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part1_memory_task.png"), dpi=120)
    plt.close()

    md = ("| Model | Seq Len T | Final Test MSE | Best Test MSE | Solved (<0.02) | Time (s) |\n"
          "|---|---|---|---|---|---|\n" + "\n".join(
              f"| {r['Model']} | {r['Seq Len T']} | {r['Final Test MSE']} | {r['Best Test MSE']} | {r['Solved (<0.02)']} | {r['Time (s)']} |"
              for r in rows))
    with open(os.path.join(RESULTS_DIR, "part1_summary.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(RESULTS_DIR, "part1_results.json"), "w") as f:
        json.dump({"rows": rows, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()

