"""
Part 2 - Spoken Digit Classification (FSDD MFCCs) & Hidden-State Evolution.

Trains our from-scratch NumPy BasicRNN + NumPyAdam on 3,000 prepared MFCC
sequences (2,400 train / 600 test) for 35 epochs, then:
  - Plots training loss/accuracy curves & confusion matrix
  - Visualizes hidden-state evolution (h_t heatmap and ||h_t|| trajectory)
    alongside the input MFCC spectrogram for sample utterances.
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mfcc_utils import RESULTS_DIR, load_fsdd_mfcc
from numpy_rnn import BasicRNN, NumPyAdam


def evaluate(rnn, X, mask, y):
    logits, _ = rnn.forward(X, mask)
    preds = logits.argmax(axis=1)
    acc = (preds == y).mean()
    return acc, preds


def plot_hidden_evolution(rnn, data):
    # Pick 3 distinct digits from test set
    sample_indices = []
    for d in [0, 3, 7]:
        idx = int(np.where(data["y_test"] == d)[0][0])
        sample_indices.append(idx)

    fig, ax = plt.subplots(3, 3, figsize=(14, 9))
    for r, idx in enumerate(sample_indices):
        X_s = data["X_test"][idx:idx + 1]
        m_s = data["mask_test"][idx:idx + 1]
        L = int(data["len_test"][idx])
        digit = int(data["y_test"][idx])

        logits, cache = rnn.forward(X_s, m_s)
        pred = int(logits.argmax(1)[0])
        hs = cache["hs"][0, 1:L + 1, :]  # (L, H)

        # Col 0: Input MFCCs
        ax[r, 0].imshow(X_s[0, :L, :13].T, aspect="auto", origin="lower", cmap="coolwarm")
        ax[r, 0].set_title(f"Digit {digit} (pred {pred}) | MFCCs (13 coeffs, {L} frames)", fontsize=9)
        ax[r, 0].set_ylabel("MFCC coeff")

        # Col 1: Hidden-state evolution heatmap
        ax[r, 1].imshow(hs.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
        ax[r, 1].set_title(f"Hidden State h_t Evolution (64 units)", fontsize=9)
        ax[r, 1].set_ylabel("Hidden unit")

        # Col 2: ||h_t|| and ||h_t - h_{t-1}||
        norms = np.linalg.norm(hs, axis=1)
        diffs = np.linalg.norm(np.diff(hs, axis=0, prepend=0), axis=1)
        ax[r, 2].plot(range(1, L + 1), norms, "o-", ms=3, label="||h_t||")
        ax[r, 2].plot(range(1, L + 1), diffs, "s--", ms=3, label="||h_t - h_{t-1}||")
        ax[r, 2].set_title("Hidden State Norm & Step Change", fontsize=9)
        ax[r, 2].legend(fontsize=8); ax[r, 2].grid(alpha=0.3)
        if r == 2:
            for c in range(3):
                ax[r, c].set_xlabel("Time frame t")

    plt.suptitle("NumPy BasicRNN Hidden-State Evolution on Spoken Digit MFCCs")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part2_hidden_state_evolution.png"), dpi=120)
    plt.close()


def main():
    data = load_fsdd_mfcc(max_frames=45, test_ratio=0.2, seed=42)
    X_tr, m_tr, y_tr = data["X_train"], data["mask_train"], data["y_train"]
    X_te, m_te, y_te = data["X_test"], data["mask_test"], data["y_test"]
    print(f"FSDD MFCCs loaded: train {X_tr.shape}, test {X_te.shape}")

    rnn = BasicRNN(input_dim=26, hidden_dim=64, num_classes=10, seed=42)
    opt = NumPyAdam(rnn.params, lr=3e-3, clip_norm=5.0)
    epochs, batch_size = 35, 64
    rng = np.random.default_rng(0)

    hist = {"train_loss": [], "train_acc": [], "test_acc": []}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_tr))
        ep_loss = 0.0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            logits, cache = rnn.forward(X_tr[idx], m_tr[idx])
            loss, grads, _ = rnn.loss_and_backward(logits, y_tr[idx], cache, reg=1e-4)
            opt.step(rnn.params, grads)
            ep_loss += loss * len(idx)

        tr_acc, _ = evaluate(rnn, X_tr, m_tr, y_tr)
        te_acc, _ = evaluate(rnn, X_te, m_te, y_te)
        hist["train_loss"].append(ep_loss / len(X_tr))
        hist["train_acc"].append(tr_acc)
        hist["test_acc"].append(te_acc)
        if ep % 5 == 0 or ep == 1:
            print(f"  ep {ep:2d}/{epochs} | loss {hist['train_loss'][-1]:.4f} | "
                  f"train acc {tr_acc:.4f} | test acc {te_acc:.4f} | {time.time()-t0:.1f}s", flush=True)

    test_acc, preds = evaluate(rnn, X_te, m_te, y_te)
    print(f"\nFinal NumPy BasicRNN Spoken-Digit Test Accuracy: {test_acc*100:.2f}%")

    # Plot training curves & confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_te, preds):
        cm[t, p] += 1

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ep_r = range(1, epochs + 1)
    ax[0].plot(ep_r, hist["train_acc"], label="Train accuracy")
    ax[0].plot(ep_r, hist["test_acc"], label=f"Test accuracy (final {test_acc:.3f})")
    ax[0].set_title("NumPy BasicRNN on FSDD MFCCs"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Accuracy")
    ax[0].grid(alpha=0.3); ax[0].legend()

    im = ax[1].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    ax[1].set_xticks(range(10)); ax[1].set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            ax[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black", fontsize=8)
    ax[1].set_xlabel("Predicted digit"); ax[1].set_ylabel("True digit")
    ax[1].set_title(f"Confusion Matrix (Test Acc = {test_acc*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part2_spoken_digits_results.png"), dpi=120)
    plt.close()

    plot_hidden_evolution(rnn, data)
    with open(os.path.join(RESULTS_DIR, "part2_results.json"), "w") as f:
        json.dump({"test_acc": float(test_acc), "history": hist, "time_s": time.time() - t0}, f, indent=2)


if __name__ == "__main__":
    main()
