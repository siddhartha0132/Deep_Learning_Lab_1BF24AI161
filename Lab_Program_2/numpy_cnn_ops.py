"""
Convolution and max-pooling implemented from scratch in NumPy.

Conventions (same as PyTorch):
    input  x : (N, C_in, H, W)
    weight w : (C_out, C_in, kH, kW)
    bias   b : (C_out,)
    output   : (N, C_out, H_out, W_out)

    H_out = floor((H + 2*padding - kH) / stride) + 1      (same for W)

Note: like every deep-learning library, "convolution" here is actually
cross-correlation (the kernel is not flipped).
"""

import numpy as np
from numpy.lib.stride_tricks import as_strided


def output_size(n, k, stride=1, padding=0):
    """Spatial output size of a conv / pool layer."""
    return (n + 2 * padding - k) // stride + 1


def resolve_padding(k, padding):
    if padding == "same":   # only exact for stride 1 and odd k
        return k // 2
    if padding == "valid":
        return 0
    return int(padding)


def pad_input(x, p, mode="constant"):
    """Pad the two spatial dims of an NCHW array. mode: constant(zero)/reflect/edge."""
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=mode)


# --------------------------------------------------------------------------- #
# Convolution
# --------------------------------------------------------------------------- #
def conv2d_naive(x, w, b=None, stride=1, padding=0, pad_mode="constant"):
    """Direct definition with explicit loops - easy to read, slow.

        out[n, o, i, j] = b[o] + sum_{c, u, v} x_pad[n, c, i*s + u, j*s + v] * w[o, c, u, v]
    """
    N, C, H, W = x.shape
    O, C2, kh, kw = w.shape
    assert C == C2, "channel mismatch"
    p = resolve_padding(kh, padding)
    xp = pad_input(x, p, pad_mode)
    Ho, Wo = output_size(H, kh, stride, p), output_size(W, kw, stride, p)
    out = np.zeros((N, O, Ho, Wo), dtype=np.float64)
    for n in range(N):
        for o in range(O):
            for i in range(Ho):
                for j in range(Wo):
                    r, c = i * stride, j * stride
                    out[n, o, i, j] = np.sum(xp[n, :, r:r + kh, c:c + kw] * w[o])
            if b is not None:
                out[n, o] += b[o]
    return out


def _windows(xp, kh, kw, stride):
    """Zero-copy view of all sliding windows: (N, C, Ho, Wo, kh, kw)."""
    N, C, H, W = xp.shape
    Ho, Wo = (H - kh) // stride + 1, (W - kw) // stride + 1
    sN, sC, sH, sW = xp.strides
    return as_strided(xp, shape=(N, C, Ho, Wo, kh, kw),
                      strides=(sN, sC, sH * stride, sW * stride, sH, sW), writeable=False)


def im2col(x, kh, kw, stride=1, padding=0, pad_mode="constant"):
    """Unfold input into columns: (N, Ho, Wo, C*kh*kw)."""
    xp = pad_input(x, padding, pad_mode)
    win = _windows(xp, kh, kw, stride)                      # N,C,Ho,Wo,kh,kw
    N, C, Ho, Wo = win.shape[:4]
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(N, Ho, Wo, C * kh * kw)


def conv2d(x, w, b=None, stride=1, padding=0, pad_mode="constant"):
    """Vectorised convolution via im2col + one matrix multiplication (GEMM)."""
    O, C, kh, kw = w.shape
    p = resolve_padding(kh, padding)
    cols = im2col(x, kh, kw, stride, p, pad_mode)           # N,Ho,Wo,C*kh*kw
    out = cols @ w.reshape(O, -1).T                         # N,Ho,Wo,O
    if b is not None:
        out = out + b
    return out.transpose(0, 3, 1, 2)


# --------------------------------------------------------------------------- #
# Max pooling
# --------------------------------------------------------------------------- #
def maxpool2d_naive(x, k=2, stride=None, padding=0):
    stride = stride or k
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding,) * 2, (padding,) * 2),
                constant_values=-np.inf) if padding else x
    Ho, Wo = output_size(H, k, stride, padding), output_size(W, k, stride, padding)
    out = np.empty((N, C, Ho, Wo), dtype=x.dtype)
    for i in range(Ho):
        for j in range(Wo):
            out[:, :, i, j] = xp[:, :, i * stride:i * stride + k, j * stride:j * stride + k].max(axis=(2, 3))
    return out


def maxpool2d(x, k=2, stride=None, padding=0, return_indices=False):
    """Vectorised max-pooling using a strided window view."""
    stride = stride or k
    xp = np.pad(x, ((0, 0), (0, 0), (padding,) * 2, (padding,) * 2),
                constant_values=-np.inf) if padding else np.ascontiguousarray(x)
    win = _windows(xp, k, k, stride)                         # N,C,Ho,Wo,k,k
    out = win.max(axis=(4, 5))
    if return_indices:  # flat argmax inside each window (useful for backprop)
        return out, win.reshape(*win.shape[:4], -1).argmax(-1)
    return out


def avgpool2d(x, k=2, stride=None):
    stride = stride or k
    return _windows(np.ascontiguousarray(x), k, k, stride).mean(axis=(4, 5))


def relu(x):
    return np.maximum(x, 0)


# --------------------------------------------------------------------------- #
# Classic hand-crafted kernels
# --------------------------------------------------------------------------- #
def gaussian_kernel(k, sigma=None):
    sigma = sigma or 0.3 * ((k - 1) * 0.5 - 1) + 0.8   # OpenCV default
    ax = np.arange(k) - (k - 1) / 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return g / g.sum()


KERNELS = {
    "Identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),
    "Box blur": np.ones((3, 3)) / 9,
    "Gaussian blur": gaussian_kernel(3, 1.0),
    "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "Sobel X (vertical edges)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "Sobel Y (horizontal edges)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "Laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
    "Emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], float),
}

