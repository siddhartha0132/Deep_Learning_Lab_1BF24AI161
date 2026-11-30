"""
Part 3 - Exploring kernel size, stride and padding.

1. Analytical & visual exploration using our NumPy `conv2d` on a 32x32 image:
   - Output spatial dimensions: H_out = floor((H + 2*p - k) / s) + 1
   - Kernel size (3x3 vs 5x5 vs 7x7): receptive field, smoothing vs detail, parameter count
   - Stride (1 vs 2 vs 4): spatial downsampling factor
   - Padding (valid vs same, zero vs reflect): border preservation vs shrinkage
2. Controlled CNN ablation on CIFAR-10 (10k train subset, 10 epochs, MPS/CPU)
   comparing:
   - kernel_size = 3 vs 5 vs 7 (with padding='same')
   - padding = 'same' vs 'valid' (with kernel_size=3)
   - downsample = 'maxpool' (stride 1 conv + MaxPool 2x2) vs 'stride' (strided conv s=2)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (BasicCNN, RESULTS_DIR, count_params, feature_map_shapes,
                    get_device, load_cifar10_numpy, md_table, save_json,
                    set_seed, to_tensor_dataset, train)
from numpy_cnn_ops import conv2d, gaussian_kernel, output_size

EPOCHS = 10
BATCH = 128
N_SUBSET = 10000


def explore_dimensions_and_visuals(data):
    """Show how kernel size, stride and padding affect output size and features."""
    img = (data["x_test"][7] @ np.array([0.299, 0.587, 0.114])) / 255.0  # 32x32
    x = img[None, None]

    # 1. Output size table for 32x32 input
    dim_rows = []
    for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 0), (5, 1, 2), (5, 2, 2), (7, 1, 3), (7, 4, 3)]:
        ho = output_size(32, k, s, p)
        dim_rows.append({
            "Input": "32x32", "Kernel k": f"{k}x{k}", "Stride s": s, "Padding p": p,
            "Output": f"{ho}x{ho}", "Params (3->32)": 3 * 32 * k * k
        })

    # 2. Visual comparison grid: kernel size (Gaussian blur), stride, padding
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))

    # Row 0: Kernel size (Gaussian smoothing k=1,3,5,7)
    for c, k in enumerate([1, 3, 5, 7]):
        ker = np.ones((1, 1)) if k == 1 else gaussian_kernel(k, sigma=k / 3.0)
        out = conv2d(x, ker[None, None], padding="same")[0, 0]
        ax[0, c].imshow(out, cmap="gray"); ax[0, c].axis("off")
        ax[0, c].set_title(f"Kernel {k}x{k} (same)\nout: {out.shape[0]}x{out.shape[1]}", fontsize=9)
    ax[0, 0].text(-0.12, 0.5, "Kernel size\n(Gaussian)", transform=ax[0, 0].transAxes,
                  rotation=90, va="center", ha="right", fontsize=9, fontweight="bold")

    # Row 1: Stride (Sobel-like edge filter, k=3, p=1, stride=1,2,3,4)
    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    for c, s in enumerate([1, 2, 3, 4]):
        out = conv2d(x, sobel[None, None], stride=s, padding=1)[0, 0]
        ax[1, c].imshow(out, cmap="gray"); ax[1, c].axis("off")
        ax[1, c].set_title(f"Stride s={s} (k=3, p=1)\nout: {out.shape[0]}x{out.shape[1]}", fontsize=9)
    ax[1, 0].text(-0.12, 0.5, "Stride\n(Downsampling)", transform=ax[1, 0].transAxes,
                  rotation=90, va="center", ha="right", fontsize=9, fontweight="bold")

    # Row 2: Padding (valid vs same vs reflect, k=7)
    box7 = np.ones((7, 7)) / 49.0
    pad_configs = [
        ("valid (p=0)", 0, "constant"),
        ("same zero (p=3)", 3, "constant"),
        ("same reflect (p=3)", 3, "reflect"),
        ("same edge (p=3)", 3, "edge"),
    ]
    for c, (label, p, mode) in enumerate(pad_configs):
        out = conv2d(x, box7[None, None], padding=p, pad_mode=mode)[0, 0]
        ax[2, c].imshow(out, cmap="gray"); ax[2, c].axis("off")
        ax[2, c].set_title(f"{label}\nout: {out.shape[0]}x{out.shape[1]}", fontsize=9)
    ax[2, 0].text(-0.12, 0.5, "Padding\n(k=7 box)", transform=ax[2, 0].transAxes,
                  rotation=90, va="center", ha="right", fontsize=9, fontweight="bold")

    plt.suptitle("Effect of Kernel Size, Stride, and Padding (NumPy conv2d on 32x32 image)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_kernel_stride_padding_visual.png", dpi=120)
    plt.close()
    return dim_rows


def run_ablations(data):
    dev = get_device()
    x_tr, y_tr = to_tensor_dataset(data["x_train"][:N_SUBSET], data["y_train"][:N_SUBSET], dev)
    x_te, y_te = to_tensor_dataset(data["x_test"], data["y_test"], dev)

    configs = {
        "k=3, same, MaxPool (baseline)": dict(kernel_size=3, padding="same", downsample="maxpool"),
        "k=5, same, MaxPool": dict(kernel_size=5, padding="same", downsample="maxpool"),
        "k=7, same, MaxPool": dict(kernel_size=7, padding="same", downsample="maxpool"),
        "k=3, valid, MaxPool": dict(kernel_size=3, padding="valid", downsample="maxpool"),
        "k=3, same, Strided Conv (s=2)": dict(kernel_size=3, padding="same", downsample="stride"),
    }

    results = {}
    rows = []
    for name, kw in configs.items():
        set_seed(42)
        model = BasicCNN(channels=(32, 64, 128), two_convs=False, **kw).to(dev)
        shapes = feature_map_shapes(model)
        last_shape = shapes[-1][1]
        params = count_params(model)
        print(f"\n--- {name} (params={params:,}, final feat={last_shape}) ---")
        hist = train(model, x_tr, y_tr, x_te, y_te, epochs=EPOCHS, batch_size=BATCH,
                     lr=0.05, verbose=True, tag=name[:18])
        results[name] = {"history": hist, "params": params, "shapes": shapes}
        rows.append({
            "Configuration": name,
            "Params": f"{params:,}",
            "Final feat map": f"{last_shape[1]}x{last_shape[2]}x{last_shape[0]}",
            "Best test acc": f"{max(hist['test_acc']):.4f}",
            "Final test acc": f"{hist['test_acc'][-1]:.4f}",
            "Time (s)": f"{hist['time_s']:.1f}",
        })

    # Plot ablation curves
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, EPOCHS + 1)
    for name, r in results.items():
        h = r["history"]
        ax[0].plot(ep, h["test_loss"], label=name)
        ax[1].plot(ep, h["test_acc"], label=f"{name} ({max(h['test_acc']):.3f})")
    ax[0].set_title("Test loss"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
    ax[1].set_title("Test accuracy"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.suptitle(f"Kernel size, padding & stride ablation (CIFAR-10 {N_SUBSET//1000}k subset, {EPOCHS} epochs)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/part3_ablation_curves.png", dpi=120)
    plt.close()

    return rows, results


def main():
    data = load_cifar10_numpy()
    dim_rows = explore_dimensions_and_visuals(data)
    ablation_rows, results = run_ablations(data)

    md = ("# Part 3 - Kernel Size, Stride, and Padding\n\n"
          "## Output dimensions formula: `floor((H + 2*p - k) / s) + 1`\n\n"
          + md_table(dim_rows, list(dim_rows[0].keys()))
          + f"\n\n## Controlled CNN Ablation (CIFAR-10 10k subset, {EPOCHS} epochs)\n\n"
          + md_table(ablation_rows, list(ablation_rows[0].keys())) + "\n")
    print("\n" + md)
    with open(f"{RESULTS_DIR}/part3_summary.md", "w") as f:
        f.write(md)
    save_json({"dimensions": dim_rows, "ablation": ablation_rows, "results": results}, "part3_results.json")


if __name__ == "__main__":
    main()

