# Lab Program 5 – NumPy Basic RNN, BPTT, Gradient Verification & Spoken Digits (Continuous Evaluation)

**USN:** 1BF24AI161

> Implement a basic RNN and backpropagation through time using NumPy. Verify gradients numerically, visualize hidden-state evolution, and classify spoken digits using prepared MFCC sequences.

## Files

| File | Purpose |
|---|---|
| [numpy_rnn.py](numpy_rnn.py) | From-scratch NumPy `BasicRNN` (`tanh` cell, padding mask support, exact BPTT) and `NumPyAdam` optimizer |
| [mfcc_utils.py](mfcc_utils.py) | Pure NumPy + SciPy MFCC + delta extractor for the Free Spoken Digit Dataset (FSDD, 3,000 `.wav` recordings) |
| [part1_bptt_grad_check.py](part1_bptt_grad_check.py) | Central finite-difference numerical gradient verification across all 5 parameter tensors |
| [part2_spoken_digits_and_hidden_states.py](part2_spoken_digits_and_hidden_states.py) | Trains NumPy `BasicRNN` on FSDD MFCCs, plots confusion matrix & hidden-state evolution |
| [run_all.py](run_all.py) | Runs both parts in sequence |
| [results/](results/) | Gradient check tables, training curves, confusion matrix, hidden-state plots, JSON logs |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py
```

---

## Part 1 – BPTT Numerical Gradient Verification

Verified analytical BPTT gradients against central finite differences (`eps = 1e-5`) on a masked batch (`N=4, T=8, D=5, H=6, C=3`, `reg=1e-4`):

| Parameter | Shape | Max abs diff | Max rel error | Status |
|---|---|---|---|---|
| `W_xh` | (5, 6) | 6.79e-11 | 2.66e-10 | PASS |
| `W_hh` | (6, 6) | 2.33e-11 | 1.17e-10 | PASS |
| `b_h` | (6,) | 2.54e-11 | 1.22e-10 | PASS |
| `W_hy` | (6, 3) | 1.24e-11 | 6.54e-11 | PASS |
| `b_y` | (3,) | 1.89e-12 | 1.30e-11 | PASS |

All analytical gradients match numerical finite differences within `~1e-10` relative error.

---

## Part 2 – Spoken Digit Classification (FSDD MFCCs) & Hidden-State Evolution

- **Dataset:** Free Spoken Digit Dataset (FSDD) — 3,000 recordings of digits `0–9` (2,400 train / 600 test, stratified).
- **Features:** 13 MFCCs + 13 delta-MFCCs (`26` features/frame), per-utterance normalized, padded/truncated to `T_max = 45` frames with binary sequence masks.
- **Model:** Pure NumPy `BasicRNN(D=26, H=64, C=10)` trained with `NumPyAdam` (`lr=3e-3`, `clip_norm=5.0`, 35 epochs, `6.2s` total).
- **Results:** **88.17% peak / 86.17% final test accuracy** (97.21% train accuracy).

![Spoken Digits Results](results/part2_spoken_digits_results.png)

### Hidden-State Evolution

Visualized the 64-unit hidden state `h_t` alongside the 13 input MFCCs and step-wise norms `||h_t||`, `||h_t - h_{t-1}||`:

![Hidden-State Evolution](results/part2_hidden_state_evolution.png)

**Observations:**
- Different hidden units specialize to distinct acoustic/phonetic transitions (high `||h_t - h_{t-1}||` spikes during active speech onset/formant shifts).
- Masking preserves the final valid hidden state `h_L` across trailing padded frames without corrupting the classification representation.

