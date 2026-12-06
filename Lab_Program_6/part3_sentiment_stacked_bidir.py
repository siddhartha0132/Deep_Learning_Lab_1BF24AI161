"""
Part 3 - Sentiment Classifier (IMDB): Padding Masking, Stacked & Bidirectional RNNs.

Compares 5 models on an IMDB subset (8,000 train / 2,000 val / 4,000 test, max_len=160):
  1. 1-Layer LSTM (unmasked naive last step)
  2. 1-Layer LSTM (masked / pack_padded_sequence)
  3. 2-Layer Stacked LSTM (masked / packed)
  4. 1-Layer Bidirectional LSTM (masked / packed)
  5. 1-Layer Bidirectional GRU (masked / packed)

Reports test accuracy, parameter count, and training time.
"""

import json
import os
import re
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from part1_synthetic_memory_task import RESULTS_DIR, set_seed

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.environ.setdefault("HF_HOME", os.path.join(DATA_DIR, "hf_home"))

EPOCHS = 6
BATCH = 128
LR = 2e-3


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load_imdb_subset(n_train=8000, n_val=2000, n_test=4000, max_len=160, max_vocab=12000, seed=42):
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/imdb")
    rng = np.random.default_rng(seed)
    tr_perm = rng.permutation(len(ds["train"]))
    te_perm = rng.permutation(len(ds["test"]))[:n_test]

    tr_idx = tr_perm[:n_train].tolist()
    va_idx = tr_perm[n_train:n_train + n_val].tolist()
    te_idx = te_perm.tolist()

    tr_texts = [ds["train"][i]["text"] for i in tr_idx]
    va_texts = [ds["train"][i]["text"] for i in va_idx]
    te_texts = [ds["test"][i]["text"] for i in te_idx]

    counts = Counter()
    for t in tr_texts:
        counts.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, _ in counts.most_common(max_vocab - 2):
        vocab[w] = len(vocab)

    def encode(texts):
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        lens = np.zeros(len(texts), dtype=np.int64)
        for i, t in enumerate(texts):
            toks = tokenize(t)[:max_len]
            lens[i] = max(1, len(toks))
            for j, w in enumerate(toks):
                arr[i, j] = vocab.get(w, 1)
        return torch.from_numpy(arr), torch.from_numpy(lens)

    x_tr, l_tr = encode(tr_texts)
    x_va, l_va = encode(va_texts)
    x_te, l_te = encode(te_texts)
    y_tr = torch.tensor([ds["train"][i]["label"] for i in tr_idx], dtype=torch.long)
    y_va = torch.tensor([ds["train"][i]["label"] for i in va_idx], dtype=torch.long)
    y_te = torch.tensor([ds["test"][i]["label"] for i in te_idx], dtype=torch.long)
    return vocab, (x_tr, l_tr, y_tr), (x_va, l_va, y_va), (x_te, l_te, y_te)


class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden=64, num_layers=1,
                 bidirectional=False, kind="LSTM", use_mask=True, dropout=0.3):
        super().__init__()
        self.use_mask = use_mask
        self.bidirectional = bidirectional
        self.kind = kind
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = cls(
            embed_dim, hidden, num_layers=num_layers, batch_first=True,
            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 2)

    def forward(self, x, lengths):
        emb = self.drop(self.emb(x))
        if self.use_mask:
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, state = self.rnn(packed)
        else:
            out, state = self.rnn(emb)
            # Unmasked naive final time step (polluted by <pad> tokens!)
            feat = out[:, -1, :]
            return self.fc(self.drop(feat))

        h_n = state[0] if self.kind == "LSTM" else state
        if self.bidirectional:
            feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            feat = h_n[-1]
        return self.fc(self.drop(feat))


@torch.no_grad()
def evaluate(model, split, batch_size=256):
    x, l, y = split
    model.eval()
    loss_sum, corr = 0.0, 0
    for i in range(0, len(y), batch_size):
        out = model(x[i:i + batch_size], l[i:i + batch_size])
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        corr += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(y), corr / len(y)


def main():
    vocab, tr, va, te = load_imdb_subset()
    x_tr, l_tr, y_tr = tr
    print(f"IMDB subset loaded | vocab={len(vocab):,} | train={len(y_tr)} val={len(va[2])} test={len(te[2])}")

    configs = [
        ("LSTM-1 (unmasked)", dict(kind="LSTM", num_layers=1, bidirectional=False, use_mask=False)),
        ("LSTM-1 (masked)", dict(kind="LSTM", num_layers=1, bidirectional=False, use_mask=True)),
        ("Stacked LSTM-2 (masked)", dict(kind="LSTM", num_layers=2, bidirectional=False, use_mask=True)),
        ("BiLSTM-1 (masked)", dict(kind="LSTM", num_layers=1, bidirectional=True, use_mask=True)),
        ("BiGRU-1 (masked)", dict(kind="GRU", num_layers=1, bidirectional=True, use_mask=True)),
    ]

    results, rows = {}, []
    for name, kw in configs:
        set_seed(42)
        model = SentimentRNN(len(vocab), **kw)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        g = torch.Generator().manual_seed(0)

        hist = {"val_acc": [], "val_loss": []}
        t0 = time.time()
        print(f"\n--- {name} (params={params:,}) ---")
        for ep in range(1, EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(y_tr), generator=g)
            for i in range(0, len(y_tr), BATCH):
                idx = perm[i:i + BATCH]
                out = model(x_tr[idx], l_tr[idx])
                loss = F.cross_entropy(out, y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            vl, va_acc = evaluate(model, va)
            hist["val_loss"].append(vl); hist["val_acc"].append(va_acc)
            print(f"  [{name}] ep {ep}/{EPOCHS} | val loss {vl:.4f} acc {va_acc:.4f} | {time.time()-t0:.1f}s", flush=True)

        dt = time.time() - t0
        te_loss, te_acc = evaluate(model, te)
        results[name] = {"params": params, "time_s": dt, "test_acc": te_acc, "history": hist}
        rows.append({
            "Model": name,
            "Params": f"{params:,}",
            "Best val acc": f"{max(hist['val_acc']):.4f}",
            "Test acc": f"{te_acc:.4f}",
            "Time (s)": f"{dt:.1f}",
        })

    # Plot accuracy vs time/params
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    names = list(results.keys())
    accs = [results[n]["test_acc"] for n in names]
    times = [results[n]["time_s"] for n in names]
    b1 = ax[0].bar(range(len(names)), accs, color=["tab:gray", "tab:blue", "tab:cyan", "tab:green", "tab:orange"])
    ax[0].bar_label(b1, fmt="%.3f", fontsize=8)
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax[0].set_ylim(0.5, 0.90); ax[0].set_ylabel("Test accuracy"); ax[0].set_title("IMDB Test Accuracy")

    b2 = ax[1].bar(range(len(names)), times, color=["tab:gray", "tab:blue", "tab:cyan", "tab:green", "tab:orange"])
    ax[1].bar_label(b2, fmt="%.1fs", fontsize=8)
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax[1].set_ylabel("Training time (s)"); ax[1].set_title("Training Time (6 epochs)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "part3_sentiment_comparison.png"), dpi=120)
    plt.close()

    md = ("| Model | Params | Best val acc | Test acc | Time (s) |\n"
          "|---|---|---|---|---|\n" + "\n".join(
              f"| {r['Model']} | {r['Params']} | {r['Best val acc']} | {r['Test acc']} | {r['Time (s)']} |"
              for r in rows))
    print("\n" + md)
    with open(os.path.join(RESULTS_DIR, "part3_summary.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(RESULTS_DIR, "part3_results.json"), "w") as f:
        json.dump({"rows": rows, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()

