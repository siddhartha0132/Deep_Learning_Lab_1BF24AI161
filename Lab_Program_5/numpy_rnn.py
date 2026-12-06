"""
From-scratch Basic RNN and Backpropagation Through Time (BPTT) in NumPy.

Architecture (many-to-one sequence classification):
    h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)     for t = 0 .. T-1
    logits = h_T @ W_hy + b_y
    loss = mean cross-entropy(softmax(logits), y)

Supports sequence masks (N, T) so padded time steps carry h_{t-1} unchanged
and receive zero gradient from the masked step.
"""

import numpy as np


class BasicRNN:
    def __init__(self, input_dim, hidden_dim, num_classes, seed=42):
        rng = np.random.default_rng(seed)
        self.D = input_dim
        self.H = hidden_dim
        self.C = num_classes

        self.params = {
            "W_xh": rng.normal(0, np.sqrt(1.0 / input_dim), (input_dim, hidden_dim)),
            "W_hh": rng.normal(0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim)),
            "b_h": np.zeros(hidden_dim),
            "W_hy": rng.normal(0, np.sqrt(1.0 / hidden_dim), (hidden_dim, num_classes)),
            "b_y": np.zeros(num_classes),
        }

    def forward(self, X, mask=None):
        """
        X    : (N, T, D)
        mask : (N, T) float in {0, 1}, optional
        Returns (logits (N, C), cache dict)
        """
        N, T, _ = X.shape
        if mask is None:
            mask = np.ones((N, T), dtype=np.float64)

        W_xh, W_hh, b_h = self.params["W_xh"], self.params["W_hh"], self.params["b_h"]
        W_hy, b_y = self.params["W_hy"], self.params["b_y"]

        hs = np.zeros((N, T + 1, self.H), dtype=np.float64)
        for t in range(T):
            pre = X[:, t, :] @ W_xh + hs[:, t, :] @ W_hh + b_h
            h_cand = np.tanh(pre)
            m = mask[:, t:t + 1]
            hs[:, t + 1, :] = m * h_cand + (1.0 - m) * hs[:, t, :]

        logits = hs[:, T, :] @ W_hy + b_y
        cache = {"X": X, "mask": mask, "hs": hs}
        return logits, cache

    def loss_and_backward(self, logits, y, cache, reg=0.0):
        """Softmax cross-entropy loss + exact BPTT gradients."""
        N = logits.shape[0]
        X, mask, hs = cache["X"], cache["mask"], cache["hs"]
        T = X.shape[1]

        # Stable softmax + cross-entropy
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        if reg > 0:
            loss += 0.5 * reg * sum((self.params[k] ** 2).sum() for k in ("W_xh", "W_hh", "W_hy"))

        # Output layer gradients
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        dW_hy = hs[:, T, :].T @ dlogits
        db_y = dlogits.sum(axis=0)
        dh_next = dlogits @ self.params["W_hy"].T  # (N, H)

        # Backpropagation Through Time (BPTT)
        dW_xh = np.zeros_like(self.params["W_xh"])
        dW_hh = np.zeros_like(self.params["W_hh"])
        db_h = np.zeros_like(self.params["b_h"])
        dh_norms = np.zeros(T, dtype=np.float64)

        W_xh = self.params["W_xh"]
        W_hh = self.params["W_hh"]
        b_h = self.params["b_h"]

        for t in reversed(range(T)):
            dh_norms[t] = np.linalg.norm(dh_next, axis=1).mean()
            m = mask[:, t:t + 1]

            # If m == 0, h_{t+1} = h_t, so gradient passes straight to h_t
            dh_cand = m * dh_next
            dh_carry = (1.0 - m) * dh_next

            # Recompute tanh activation for masked step (exact even if m=0)
            h_cand = np.tanh(X[:, t, :] @ W_xh + hs[:, t, :] @ W_hh + b_h)
            dpre = dh_cand * (1.0 - h_cand ** 2)

            dW_xh += X[:, t, :].T @ dpre
            dW_hh += hs[:, t, :].T @ dpre
            db_h += dpre.sum(axis=0)
            dh_next = dpre @ W_hh.T + dh_carry

        if reg > 0:
            dW_xh += reg * self.params["W_xh"]
            dW_hh += reg * self.params["W_hh"]
            dW_hy += reg * self.params["W_hy"]

        grads = {
            "W_xh": dW_xh, "W_hh": dW_hh, "b_h": db_h,
            "W_hy": dW_hy, "b_y": db_y,
        }
        return loss, grads, dh_norms


class NumPyAdam:
    """Adam optimizer in pure NumPy with optional global gradient-norm clipping."""

    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8, clip_norm=5.0):
        self.lr, self.b1, self.b2, self.eps, self.clip_norm = lr, beta1, beta2, eps, clip_norm
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        if self.clip_norm is not None:
            total_norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
            if total_norm > self.clip_norm:
                scale = self.clip_norm / (total_norm + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}

        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

