# Lab Program 6 – RNN vs LSTM vs GRU, Gradients & Clipping, & Sentiment Classifier (Continuous Evaluation)

**USN:** 1BF24AI161

> Compare SimpleRNN, LSTM, and GRU on a synthetic memory task. Investigate vanishing/exploding gradients and gradient clipping. Extend a sentiment classifier to stacked or bidirectional recurrent layers, with masking for padded sequences. Compare performance, parameter count, and training time.

## Files

| File | Purpose |
|---|---|
| [part1_synthetic_memory_task.py](part1_synthetic_memory_task.py) | Adding Problem (`T=25` and `T=60`) comparing `SimpleRNN`, `LSTM`, and `GRU` |
| [part2_gradients_and_clipping.py](part2_gradients_and_clipping.py) | Vanishing gradient flow `||dL/dh_t||` (`T=50`) + exploding gradient (`W_hh * 1.35`) with/without `clip_grad_norm_` |
| [part3_sentiment_stacked_bidir.py](part3_sentiment_stacked_bidir.py) | IMDB sentiment classifier comparing unmasked vs masked (`pack_padded_sequence`), stacked, and bidirectional RNNs |
| [run_all.py](run_all.py) | Runs all three parts in sequence |
| [results/](results/) | Plots, markdown summaries, and JSON logs |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py
```

---

## Part 1 – Synthetic Memory Task (Adding Problem)

| Model | Seq Len T | Final Test MSE | Best Test MSE | Solved (<0.02) | Time (s) |
|---|---|---|---|---|---|
| RNN | 25 | 0.1538 | 0.1518 | NO | 1.0 |
| LSTM | 25 | 0.0057 | 0.0057 | YES | 3.1 |
| GRU | 25 | **0.0007** | **0.0007** | YES | 2.3 |
| RNN | 60 | 0.1775 | 0.1765 | NO | 2.0 |
| LSTM | 60 | 0.1759 | 0.1759 | NO | 7.1 |
| **GRU** | 60 | **0.0023** | **0.0022** | **YES** | 5.0 |

![Memory Task](results/part1_memory_task.png)

**Observations:** `SimpleRNN` fails at both `T=25` and `T=60` (stuck near the `0.167` trivial-mean baseline). `GRU` solves both `T=25` (`0.0007` MSE) and `T=60` (`0.0023` MSE) within 35 epochs, while `LSTM` solves `T=25` (`0.0057`) but needs longer training or forget-gate bias initialization at `T=60`.

---

## Part 2 – Vanishing / Exploding Gradients & Gradient Clipping

![Gradients and Clipping](results/part2_gradients_and_clipping.png)

- **Vanishing gradients (`T=50`):** Ratio `||dL/dh_1|| / ||dL/dh_50||` is `3.80e-12` for `SimpleRNN`, compared to `9.44e-11` for `LSTM` and `1.56e-10` for `GRU` (an order-of-magnitude+ better gradient preservation).
- **Exploding gradients (`W_hh *= 1.35`):** Pre-clip gradient norms spike sharply without clipping, whereas `clip_grad_norm_(1.0)` bounds step updates and stabilizes optimization.

---

## Part 3 – IMDB Sentiment Classification (Masking, Stacked & Bidirectional)

Evaluated on an IMDB subset (`8,000` train / `2,000` val / `4,000` test, `max_len=160`, `vocab=12,000`, 6 epochs):

| Model | Params | Best val acc | Test acc | Time (s) |
|---|---|---|---|---|
| LSTM-1 (unmasked) | 801,410 | 0.6155 | 0.6195 | 13.3 |
| LSTM-1 (masked) | 801,410 | 0.7825 | 0.7605 | 48.9 |
| Stacked LSTM-2 (masked) | 834,690 | 0.7555 | 0.7390 | 95.4 |
| BiLSTM-1 (masked) | 834,818 | 0.7785 | 0.7063 | 99.9 |
| **BiGRU-1 (masked)** | 818,178 | **0.8105** | **0.7970** | 66.7 |

![Sentiment Comparison](results/part3_sentiment_comparison.png)

**Observations:**
- **Padding masking (`pack_padded_sequence`) is critical:** Removing `<pad>` pollution from the final hidden state boosts `LSTM-1` test accuracy by **+14.1 percentage points** (`61.95% -> 76.05%`).
- **`BiGRU-1 (masked)`** achieves the highest test accuracy (**`79.70%`**) while running **1.5× faster** than `BiLSTM-1` (`66.7s` vs `99.9s`) and `Stacked LSTM-2` (`95.4s`).
