"""
Shared utilities and models for Lab Program 4 (AG News Text Classification).

Models:
  1. MeanPoolBaseline      - masked mean-pooling over word embeddings
  2. MultiKernelWordCNN    - parallel 1D convs (k=3,4,5) + global max-pooling
  3. CharOnlyCNN           - character-level multi-kernel 1D convs (k=3,5,7)
  4. CharWordFusionCNN     - student-designed extension fusing word & char CNNs

Includes a deterministic spelling-noise generator to evaluate robustness.
"""

import json
import os
import random
import re
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(DATA_DIR, "hf_home"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Data & Tokenization
# --------------------------------------------------------------------------- #
def tokenize_words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load_ag_news(n_train=20000, n_val=3000, seed=42):
    from datasets import load_dataset
    ds = load_dataset("fancyzhx/ag_news")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ds["train"]))
    tr_idx = perm[:n_train].tolist()
    va_idx = perm[n_train:n_train + n_val].tolist()
    return {
        "train_text": [ds["train"][i]["text"] for i in tr_idx],
        "train_y": np.array([ds["train"][i]["label"] for i in tr_idx], dtype=np.int64),
        "val_text": [ds["train"][i]["text"] for i in va_idx],
        "val_y": np.array([ds["train"][i]["label"] for i in va_idx], dtype=np.int64),
        "test_text": list(ds["test"]["text"]),
        "test_y": np.array(ds["test"]["label"], dtype=np.int64),
    }


def build_vocabs(texts, max_words=15000):
    counts = Counter()
    for t in texts:
        counts.update(tokenize_words(t))
    word2id = {"<pad>": 0, "<unk>": 1}
    for w, _ in counts.most_common(max_words - 2):
        word2id[w] = len(word2id)

    chars = list("abcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}")
    char2id = {"<pad>": 0, "<unk>": 1}
    for c in chars:
        char2id[c] = len(char2id)
    return word2id, char2id


def encode_texts(texts, word2id, char2id, max_word_len=60, max_char_len=240):
    n = len(texts)
    w_arr = np.zeros((n, max_word_len), dtype=np.int64)
    c_arr = np.zeros((n, max_char_len), dtype=np.int64)
    for i, t in enumerate(texts):
        ws = tokenize_words(t)[:max_word_len]
        for j, w in enumerate(ws):
            w_arr[i, j] = word2id.get(w, 1)
        cs = t.lower()[:max_char_len]
        for j, c in enumerate(cs):
            c_arr[i, j] = char2id.get(c, 1)
    return torch.from_numpy(w_arr), torch.from_numpy(c_arr)


def corrupt_spelling(texts, word_prob=0.25, seed=0):
    """Inject realistic typos (swap, drop, substitute) into `word_prob` of words >=4 chars."""
    rng = random.Random(seed)
    alpha = "abcdefghijklmnopqrstuvwxyz"
    out = []
    for t in texts:
        tokens = t.split()
        new_tokens = []
        for tok in tokens:
            if len(tok) >= 4 and rng.random() < word_prob:
                op = rng.choice(["swap", "drop", "sub"])
                idx = rng.randint(1, len(tok) - 2)
                if op == "swap":
                    tok = tok[:idx] + tok[idx + 1] + tok[idx] + tok[idx + 2:]
                elif op == "drop":
                    tok = tok[:idx] + tok[idx + 1:]
                else:
                    tok = tok[:idx] + rng.choice(alpha) + tok[idx + 1:]
            new_tokens.append(tok)
        out.append(" ".join(new_tokens))
    return out


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class MeanPoolBaseline(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, dropout=0.3, n_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, n_classes)

    def forward(self, w_ids, _c_ids=None):
        mask = (w_ids != 0).unsqueeze(-1).float()
        emb = self.emb(w_ids) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


class MultiKernelBlock1D(nn.Module):
    """Parallel 1D convolutions across multiple kernel sizes + global max pooling."""

    def __init__(self, vocab_size, embed_dim, num_filters=64, kernels=(3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in kernels
        ])
        self.out_dim = num_filters * len(kernels)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)  # (B, E, L)
        feats = [F.relu(conv(x)).max(dim=2).values for conv in self.convs]
        return torch.cat(feats, dim=1)


class MultiKernelWordCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_filters=64, kernels=(3, 4, 5),
                 dropout=0.3, n_classes=4):
        super().__init__()
        self.encoder = MultiKernelBlock1D(vocab_size, embed_dim, num_filters, kernels)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.encoder.out_dim, n_classes)

    def forward(self, w_ids, _c_ids=None):
        return self.fc(self.drop(self.encoder(w_ids)))


class CharOnlyCNN(nn.Module):
    def __init__(self, char_vocab_size, char_dim=32, num_filters=64, kernels=(3, 5, 7),
                 dropout=0.3, n_classes=4):
        super().__init__()
        self.encoder = MultiKernelBlock1D(char_vocab_size, char_dim, num_filters, kernels)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.encoder.out_dim, n_classes)

    def forward(self, _w_ids, c_ids):
        return self.fc(self.drop(self.encoder(c_ids)))


class CharWordFusionCNN(nn.Module):
    """Student-designed extension: Character-Word Feature Fusion 1D CNN."""

    def __init__(self, word_vocab_size, char_vocab_size, word_dim=64, char_dim=32,
                 num_filters=64, word_kernels=(3, 4, 5), char_kernels=(3, 5, 7),
                 dropout=0.3, n_classes=4):
        super().__init__()
        self.word_enc = MultiKernelBlock1D(word_vocab_size, word_dim, num_filters, word_kernels)
        self.char_enc = MultiKernelBlock1D(char_vocab_size, char_dim, num_filters, char_kernels)
        fused_dim = self.word_enc.out_dim + self.char_enc.out_dim
        self.norm = nn.LayerNorm(fused_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, w_ids, c_ids):
        wf = self.word_enc(w_ids)
        cf = self.char_enc(c_ids)
        return self.head(self.norm(torch.cat([wf, cf], dim=1)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Train / Eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, w_ids, c_ids, y, batch_size=512, return_preds=False):
    model.eval()
    loss_sum, corr, preds = 0.0, 0, []
    for i in range(0, len(y), batch_size):
        out = model(w_ids[i:i + batch_size], c_ids[i:i + batch_size])
        yb = y[i:i + batch_size]
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        p = out.argmax(1)
        corr += (p == yb).sum().item()
        if return_preds:
            preds.append(p.cpu())
    res = (loss_sum / len(y), corr / len(y))
    return res + (torch.cat(preds).numpy(),) if return_preds else res


def train_text_model(model, data_tensors, epochs=8, batch_size=128, lr=2e-3, seed=0, tag=""):
    w_tr, c_tr, y_tr, w_va, c_va, y_va = data_tensors
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(y_tr), generator=g)
        rl, rc = 0.0, 0
        for i in range(0, len(y_tr), batch_size):
            idx = perm[i:i + batch_size]
            out = model(w_tr[idx], c_tr[idx])
            yb = y_tr[idx]
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rl += loss.item() * len(idx)
            rc += (out.argmax(1) == yb).sum().item()
        sched.step()
        tl, ta = rl / len(y_tr), rc / len(y_tr)
        vl, va = evaluate(model, w_va, c_va, y_va)
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tl, ta, vl, va]):
            hist[k].append(v)
        print(f"  [{tag}] ep {ep}/{epochs} | train {tl:.4f}/{ta:.4f} | val {vl:.4f}/{va:.4f} | {time.time()-t0:.0f}s", flush=True)
    hist["time_s"] = time.time() - t0
    return hist


def save_json(obj, name):
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, default=str)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)

