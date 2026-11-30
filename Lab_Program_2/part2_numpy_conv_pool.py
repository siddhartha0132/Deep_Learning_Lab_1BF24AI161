"""
Part 2 - Convolution and max-pooling implemented with NumPy.

  a) A small worked example printed step by step (useful for the lab record)
  b) Correctness check of our NumPy ops against PyTorch for many settings
  c) Speed: naive loops vs vectorised im2col vs PyTorch
  d) Hand-crafted kernels (blur, sharpen, Sobel, Laplacian...) applied to images
  e) A tiny "CNN forward pass" in NumPy: conv -> ReLU -> max-pool
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, RESULTS_DIR, load_cifar10_numpy, md_table, save_json
from numpy_cnn_ops import (KERNELS, conv2d, conv2d_naive, maxpool2d, maxpool2d_naive,
                           output_size, relu)

LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


def to_gray(img_uint8):
    return (img_uint8 @ np.array([0.299, 0.587, 0.114])) / 255.0


def shapes_image(n=64):
    """Synthetic grayscale image with a square, a circle and a diagonal bar."""
    img = np.zeros((n, n))
    img[10:30, 8:28] = 1.0
    yy, xx = np.mgrid[:n, :n]
    img[(yy - 42) ** 2 + (xx - 42) ** 2 < 13 ** 2] = 0.6
    img[np.abs(yy - (n - 1 - xx)) < 2] = 0.3
    return img


def worked_example():
    log("## a) Worked example\n")
    x = np.array([[1, 2, 0, 1, 3],
                  [0, 1, 3, 2, 1],
                  [2, 1, 0, 1, 0],
                  [1, 0, 2, 3, 1],
                  [3, 1, 1, 0, 2]], float)
    k = np.array([[1, 0, -1],
                  [1, 0, -1],
                  [1, 0, -1]], float)
    log("Input X (5x5):\n```\n" + str(x.astype(int)) + "\n```")
    log("Kernel K (3x3, vertical-edge detector):\n```\n" + str(k.astype(int)) + "\n```")
    y = conv2d(x[None, None], k[None, None])[0, 0]
    log(f"Y[0,0] = sum(X[0:3,0:3] * K) = {np.sum(x[:3, :3] * k):.0f}")
    log(f"Output size = (5 - 3 + 2*0)/1 + 1 = {output_size(5, 3)}  ->  Y (stride 1, no padding):\n```\n"
        + str(y.astype(int)) + "\n```")
    y2 = conv2d(x[None, None], k[None, None], stride=2, padding=1)[0, 0]
    log(f"Stride 2, padding 1: size = (5 - 3 + 2)/2 + 1 = {output_size(5, 3, 2, 1)}  ->\n```\n"
        + str(y2.astype(int)) + "\n```")
    m = np.array([[1, 3, 2, 4], [5, 6, 1, 2], [7, 2, 9, 0], [1, 8, 3, 4]], float)
    log("Max-pool 2x2 / stride 2 on\n```\n" + str(m.astype(int)) + "\n```\n-> \n```\n"
        + str(maxpool2d(m[None, None], 2)[0, 0].astype(int)) + "\n```")


def correctness():
    log("\n## b) Correctness vs PyTorch\n")
    rng = np.random.default_rng(0)
    rows = []
    for (k, s, p) in [(1, 1, 0), (3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (5, 2, 0), (7, 3, 3)]:
        x = rng.standard_normal((4, 3, 32, 32))
        w = rng.standard_normal((8, 3, k, k))
        b = rng.standard_normal(8)
        ours = conv2d(x, w, b, stride=s, padding=p)
        naive = conv2d_naive(x[:1], w, b, stride=s, padding=p)
        ref = F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b),
                       stride=s, padding=p).numpy()
        rows.append({"Op": "conv2d", "k": k, "stride": s, "padding": p,
                     "Output shape": str(ours.shape),
                     "max |im2col - torch|": f"{np.abs(ours - ref).max():.1e}",
                     "max |naive - torch|": f"{np.abs(naive - ref[:1]).max():.1e}"})
    for (k, s, p) in [(2, 2, 0), (3, 2, 0), (3, 1, 1), (3, 2, 1), (4, 4, 0)]:
        x = rng.standard_normal((4, 3, 32, 32))
        ours = maxpool2d(x, k, s, p)
        naive = maxpool2d_naive(x, k, s, p)
        ref = F.max_pool2d(torch.from_numpy(x), k, s, p).numpy()
        rows.append({"Op": "maxpool2d", "k": k, "stride": s, "padding": p,
                     "Output shape": str(ours.shape),
                     "max |im2col - torch|": f"{np.abs(ours - ref).max():.1e}",
                     "max |naive - torch|": f"{np.abs(naive - ref).max():.1e}"})
    log(md_table(rows, list(rows[0].keys())))
    return rows


def timing():
    log("\n## c) Speed comparison (x: 8x3x32x32, w: 16x3x3x3, padding 1)\n")
    rng = np.random.default_rng(1)
    x, w = rng.standard_normal((8, 3, 32, 32)), rng.standard_normal((16, 3, 3, 3))
    xt, wt = torch.from_numpy(x).float(), torch.from_numpy(w).float()

    def bench(fn, reps):
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return 1000 * (time.perf_counter() - t0) / reps

    t = {"NumPy naive loops": bench(lambda: conv2d_naive(x, w, padding=1), 1),
         "NumPy im2col + GEMM": bench(lambda: conv2d(x, w, padding=1), 20),
         "PyTorch F.conv2d": bench(lambda: F.conv2d(xt, wt, padding=1), 50)}
    rows = [{"Implementation": k, "Time (ms)": f"{v:.2f}",
             "Speed-up vs naive": f"{t['NumPy naive loops'] / v:.0f}x"} for k, v in t.items()]
    log(md_table(rows, list(rows[0].keys())))
    return rows


def kernels_demo(data):
    imgs = {"Synthetic shapes (64x64)": shapes_image(),
            f"CIFAR-10 '{CLASSES[data['y_test'][7]]}' (32x32)": to_gray(data["x_test"][7])}
    fig, ax = plt.subplots(len(imgs), len(KERNELS), figsize=(2.3 * len(KERNELS), 5))
    for r, (iname, img) in enumerate(imgs.items()):
        for c, (kname, k) in enumerate(KERNELS.items()):
            out = conv2d(img[None, None], k[None, None], padding=1)[0, 0]
            ax[r, c].imshow(out, cmap="gray"); ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(kname, fontsize=8)
        ax[r, 0].text(-0.15, 0.5, iname, transform=ax[r, 0].transAxes, rotation=90,
                      va="center", ha="right", fontsize=8)
    plt.suptitle("Hand-crafted 3x3 kernels applied with our NumPy conv2d")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_kernels.png", dpi=120)
    plt.close()


def forward_pass_demo(data):
    """conv (4 edge kernels) -> ReLU -> maxpool 2x2, applied to an RGB CIFAR image."""
    img = data["x_test"][3].astype(float) / 255.0          # 32x32x3
    x = img.transpose(2, 0, 1)[None]                         # 1x3x32x32
    ks = [KERNELS["Sobel X (vertical edges)"], -KERNELS["Sobel X (vertical edges)"],
          KERNELS["Sobel Y (horizontal edges)"], KERNELS["Laplacian"]]
    w = np.stack([np.stack([k / 3] * 3) for k in ks])       # 4x3x3x3 (same kernel on R,G,B)
    z = conv2d(x, w, padding=1)
    a = relu(z)
    p = maxpool2d(a, 2)
    names = ["Sobel X +", "Sobel X -", "Sobel Y", "Laplacian"]
    fig, ax = plt.subplots(3, 5, figsize=(12, 7.5))
    for r in range(3):
        ax[r, 0].axis("off")
    ax[0, 0].imshow(img); ax[0, 0].set_title(f"input {x.shape[1:]}", fontsize=9)
    for j in range(4):
        for r, (t, arr) in enumerate([("conv", z), ("ReLU", a), ("maxpool", p)]):
            ax[r, j + 1].imshow(arr[0, j], cmap="gray"); ax[r, j + 1].axis("off")
            ax[r, j + 1].set_title(f"{t} | {names[j]}\n{arr.shape[2]}x{arr.shape[3]}", fontsize=8)
    plt.suptitle("A tiny CNN layer in NumPy: conv(3->4, k3, p1) -> ReLU -> maxpool(2)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part2_numpy_forward_pass.png", dpi=120)
    plt.close()
    log(f"\n## e) NumPy forward pass shapes\ninput {x.shape} -> conv {z.shape} -> ReLU {a.shape} "
        f"-> maxpool {p.shape}")


def main():
    data = load_cifar10_numpy()
    worked_example()
    corr = correctness()
    tim = timing()
    log("\n## d) Hand-crafted kernels -> results/part2_kernels.png")
    kernels_demo(data)
    forward_pass_demo(data)
    save_json({"correctness": corr, "timing": tim}, "part2_summary.json")
    with open(f"{RESULTS_DIR}/part2_numpy_conv_pool.md", "w") as f:
        f.write("# Part 2 - NumPy convolution & max-pooling (script output)\n\n" + "\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()

