"""
Lab Program 4 - Multi-Kernel 1D CNN for AG News + Character-Word Feature Fusion.

Trains and evaluates 4 models under controlled conditions:
  1. MeanPoolBaseline
  2. MultiKernelWordCNN (k=3,4,5)
  3. CharOnlyCNN (k=3,5,7)                  [ablation]
  4. CharWordFusionCNN (Word + Char CNN)    [student-designed extension]

Evaluates all 4 on:
  - Clean AG News test set (7,600 samples)
  - Spelling-Noise AG News test set (25% of words >=4 chars perturbed)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CLASSES, RESULTS_DIR, CharOnlyCNN, CharWordFusionCNN,
                    MeanPoolBaseline, MultiKernelWordCNN, build_vocabs,
                    corrupt_spelling, count_params, encode_texts, evaluate,
                    load_ag_news, md_table, save_json, set_seed,
                    train_text_model)

EPOCHS = 8
BATCH = 128
LR = 2e-3


def plot_confusion(y_true, y_pred):
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    cm_n = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm_n[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("AG News Confusion Matrix (Char-Word Fusion CNN)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/agnews_confusion_matrix.png", dpi=120)
    plt.close()


def main():
    raw = load_ag_news(n_train=20000, n_val=3000, seed=42)
    word2id, char2id = build_vocabs(raw["train_text"], max_words=15000)
    print(f"Word vocab: {len(word2id):,} | Char vocab: {len(char2id)}")

    w_tr, c_tr = encode_texts(raw["train_text"], word2id, char2id)
    w_va, c_va = encode_texts(raw["val_text"], word2id, char2id)
    w_te, c_te = encode_texts(raw["test_text"], word2id, char2id)

    noisy_test_text = corrupt_spelling(raw["test_text"], word_prob=0.25, seed=42)
    w_te_noisy, c_te_noisy = encode_texts(noisy_test_text, word2id, char2id)

    y_tr = torch.from_numpy(raw["train_y"])
    y_va = torch.from_numpy(raw["val_y"])
    y_te = torch.from_numpy(raw["test_y"])
    data_tensors = (w_tr, c_tr, y_tr, w_va, c_va, y_va)

    builders = {
        "MeanPool Baseline": lambda: MeanPoolBaseline(len(word2id)),
        "Multi-Kernel Word CNN": lambda: MultiKernelWordCNN(len(word2id)),
        "Char-Only CNN (ablation)": lambda: CharOnlyCNN(len(char2id)),
        "Char-Word Fusion CNN (ext)": lambda: CharWordFusionCNN(len(word2id), len(char2id)),
    }

    results, rows = {}, []
    fusion_preds = None
    for name, make_model in builders.items():
        set_seed(42)
        model = make_model()
        params = count_params(model)
        print(f"\n--- {name} (params={params:,}) ---")
        hist = train_text_model(model, data_tensors, epochs=EPOCHS, batch_size=BATCH, lr=LR, tag=name[:20])
        clean_loss, clean_acc, preds = evaluate(model, w_te, c_te, y_te, return_preds=True)
        noisy_loss, noisy_acc = evaluate(model, w_te_noisy, c_te_noisy, y_te)
        drop = clean_acc - noisy_acc
        if "Fusion" in name:
            fusion_preds = preds
        results[name] = {
            "history": hist, "params": params,
            "clean_acc": clean_acc, "clean_loss": clean_loss,
            "noisy_acc": noisy_acc, "noisy_loss": noisy_loss, "drop": drop,
        }
        rows.append({
            "Model": name,
            "Params": f"{params:,}",
            "Best val acc": f"{max(hist['val_acc']):.4f}",
            "Clean test acc": f"{clean_acc:.4f}",
            "Noisy test acc": f"{noisy_acc:.4f}",
            "Robustness drop": f"-{drop*100:.2f}%",
            "Time (s)": f"{hist['time_s']:.1f}",
        })

    # Plots
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, EPOCHS + 1)
    for name, r in results.items():
        ax[0].plot(ep, r["history"]["val_acc"], "o-", label=f"{name} ({r['clean_acc']:.3f})")
    ax[0].set_title("Validation accuracy across epochs")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Accuracy"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)

    names = list(results.keys())
    clean_vals = [results[n]["clean_acc"] for n in names]
    noisy_vals = [results[n]["noisy_acc"] for n in names]
    xs = np.arange(len(names))
    w = 0.35
    b1 = ax[1].bar(xs - w / 2, clean_vals, w, label="Clean Test")
    b2 = ax[1].bar(xs + w / 2, noisy_vals, w, label="Spelling-Noise Test")
    ax[1].bar_label(b1, fmt="%.3f", fontsize=7.5)
    ax[1].bar_label(b2, fmt="%.3f", fontsize=7.5)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax[1].set_ylim(0.75, 0.95); ax[1].set_ylabel("Test accuracy")
    ax[1].set_title("Clean vs Spelling-Noise Accuracy (Ablation)"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/agnews_comparison_and_ablation.png", dpi=120)
    plt.close()

    if fusion_preds is not None:
        plot_confusion(raw["test_y"], fusion_preds)

    table = md_table(rows, list(rows[0].keys()))
    print("\n" + table)
    save_json({"rows": rows, "results": results}, "results.json")
    with open(f"{RESULTS_DIR}/summary.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()

