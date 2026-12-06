"""
Part 1 - Numerical Gradient Verification for NumPy BPTT.

Compares analytical BPTT gradients against central finite differences:
    grad_num = (L(theta + eps) - L(theta - eps)) / (2 * eps)
across all 5 parameter tensors (W_xh, W_hh, b_h, W_hy, b_y) with padding mask.
"""

import json
import os

import numpy as np

from mfcc_utils import RESULTS_DIR
from numpy_rnn import BasicRNN


def numerical_gradient(rnn, X, mask, y, param_name, eps=1e-5, reg=1e-4):
    param = rnn.params[param_name]
    num_grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = param[idx]

        param[idx] = orig + eps
        l_pos, cache_p = rnn.forward(X, mask)
        loss_p, _, _ = rnn.loss_and_backward(l_pos, y, cache_p, reg=reg)

        param[idx] = orig - eps
        l_neg, cache_n = rnn.forward(X, mask)
        loss_n, _, _ = rnn.loss_and_backward(l_neg, y, cache_n, reg=reg)

        param[idx] = orig
        num_grad[idx] = (loss_p - loss_n) / (2.0 * eps)
        it.iternext()
    return num_grad


def main():
    rng = np.random.default_rng(7)
    N, T, D, H, C = 4, 8, 5, 6, 3
    X = rng.normal(0, 1.0, (N, T, D))
    mask = np.ones((N, T), dtype=np.float64)
    mask[0, 5:] = 0.0  # test masked/padded steps too
    mask[2, 6:] = 0.0
    y = rng.integers(0, C, size=N)

    rnn = BasicRNN(D, H, C, seed=42)
    logits, cache = rnn.forward(X, mask)
    loss, grads, dh_norms = rnn.loss_and_backward(logits, y, cache, reg=1e-4)

    print(f"BPTT Gradient Check (N={N}, T={T}, D={D}, H={H}, C={C}, loss={loss:.4f}):")
    rows = []
    for name in ["W_xh", "W_hh", "b_h", "W_hy", "b_y"]:
        ng = numerical_gradient(rnn, X, mask, y, name, eps=1e-5, reg=1e-4)
        ag = grads[name]
        rel_err = np.abs(ag - ng).max() / (np.maximum(np.abs(ag), np.abs(ng)).max() + 1e-12)
        max_abs = np.abs(ag - ng).max()
        assert rel_err < 1e-7, f"Gradient check failed for {name}: rel_err={rel_err}"
        rows.append({
            "Parameter": name,
            "Shape": str(ag.shape),
            "Max abs diff": f"{max_abs:.2e}",
            "Max rel error": f"{rel_err:.2e}",
            "Status": "PASS",
        })
        print(f"  {name:5s} {str(ag.shape):10s} | max abs {max_abs:.2e} | rel err {rel_err:.2e} | PASS")

    md = ("| Parameter | Shape | Max abs diff | Max rel error | Status |\n"
          "|---|---|---|---|---|\n" + "\n".join(
              f"| {r['Parameter']} | {r['Shape']} | {r['Max abs diff']} | {r['Max rel error']} | {r['Status']} |"
              for r in rows))
    with open(os.path.join(RESULTS_DIR, "part1_grad_check.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(RESULTS_DIR, "part1_grad_check.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()

