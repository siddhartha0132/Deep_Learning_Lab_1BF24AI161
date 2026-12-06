"""
Part 2 - Vanishing / Exploding Gradients & Gradient Clipping.

1. Vanishing gradients: computes ||dL/dh_t|| across t=0..T-1 (T=50) for
   SimpleRNN (tanh), LSTM, and GRU at initialization.
2. Exploding gradients & clipping: initializes a SimpleRNN with spectral radius
   > 1 (W_hh *= 1.35) on T=40 Adding Problem and trains:
     - Without gradient clipping (grad norm explodes, loss oscillates/diverges)
     - With gradient clipping (clip_grad_norm_(1.0) stabilizes training)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from part1_synthetic_memory_task import RESULTS_DIR, make_adding_data, set_seed


def measure_grad_flow(kind, T=50, H=64):
    set_seed(42)
    x = torch.randn(16, T, 2)
    cell_cls = {"RNN": nn.RNNCell, "LSTM": nn.LSTMCell, "GRU": nn.GRUCell}[kind]
    cell = cell_cls(2, H)

    h = torch.zeros(16, H)
    c = torch.zeros(16, H) if kind == "LSTM" else None
    hs = []
    for t in range(T):
        if kind == "LSTM":
            h, c = cell(x[:, t, :], (h, c))
        else:
            h = cell(x[:, t, :], h)
        h.retain_grad()
        hs.append(h)

    loss = (hs[-1] ** 2).sum()
    loss.backward()
    return [float(ht.grad.norm().item()) for ht in hs]


def exploding_and_clipping_demo(T=40, steps=80):
    X, y = make_adding_data(512, T, seed=9)
    loss_fn = nn.MSELoss()

    out = {}
    for clip in [None, 1.0]:
        set_seed(42)
        rnn = nn.RNN(2, 64, batch_first=True, nonlinearity="tanh")
        # Push recurrent eigenvalues > 1 to induce exploding gradients
        with torch.no_grad():
            rnn.weight_hh_l0.mul_(1.35)
        fc = nn.Linear(64, 1)
        params = list(rnn.parameters()) + list(fc.parameters())
        opt = torch.optim.SGD(params, lr=0.05)

        losses, grad_norms = [], []
        for s in range(steps):
            idx = torch.arange(s * 64, (s + 1) * 64) % len(X)
            h_seq, _ = rnn(X[idx])
            pred = fc(h_seq[:, -1, :])
            loss = loss_fn(pred, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()

            total_norm = float(torch.sqrt(sum(p.grad.norm() ** 2 for p in params)).item())
            grad_norms.append(total_norm)
            if clip is not None:
                nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            losses.append(float(loss.item()))
        out["clipped" if clip else "unclipped"] = {"losses": losses, "grad_norms": grad_norms}
    return out


def main():
    T = 50
    flows = {k: measure_grad_flow(k, T=T) for k in ["RNN", "LSTM", "GRU"]}
    exp = exploding_and_clipping_demo()

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for k, c in [("RNN", "tab:red"), ("LSTM", "tab:blue"), ("GRU", "tab:green")]:
        ax[0].semilogy(range(1, T + 1), flows[k], lw=2, color=c, label=k)
    ax[0].set_title("Vanishing Gradients (||dL/dh_t|| across T=50)")
    ax[0].set_xlabel("Time step t (1 = earliest)"); ax[0].set_ylabel("Gradient norm (log)")
    ax[0].grid(alpha=0.3); ax[0].legend()

    for key, label, c in [("unclipped", "No clipping", "tab:red"),
                          ("clipped", "Clip norm = 1.0", "tab:blue")]:
        ax[1].semilogy(exp[key]["grad_norms"], color=c, label=label)
        ax[2].plot(exp[key]["losses"], color=c, label=label)
    ax[1].set_title("Exploding Gradient Norms (W_hh * 1.35)")
    ax[1].set_xlabel("Step"); ax[1].set_ylabel("Pre-clip ||grad|| (log)")
    ax[2].set_title("Training Loss with vs without Clipping")
    ax[2].set_xlabel("Step"); ax[2].set_ylabel("MSE loss")
    for a in ax[1:]:
        a.grid(alpha=0.3); a.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part2_gradients_and_clipping.png"), dpi=120)
    plt.close()

    summary = {
        "grad_flow_ratio_t1_over_tT": {k: flows[k][0] / (flows[k][-1] + 1e-12) for k in flows},
        "unclipped_max_grad": max(exp["unclipped"]["grad_norms"]),
        "unclipped_final_loss": exp["unclipped"]["losses"][-1],
        "clipped_final_loss": exp["clipped"]["losses"][-1],
    }
    print("Gradient flow ratio (||dL/dh_1|| / ||dL/dh_T||):", summary["grad_flow_ratio_t1_over_tT"])
    print(f"Unclipped final loss: {summary['unclipped_final_loss']:.4f} | Clipped final loss: {summary['clipped_final_loss']:.4f}")
    with open(os.path.join(RESULTS_DIR, "part2_results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

