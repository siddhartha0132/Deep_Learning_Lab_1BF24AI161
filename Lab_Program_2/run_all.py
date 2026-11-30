"""Run all four parts of Lab Program 2 in sequence."""

import time

import part1_huggingface_hub as p1
import part2_numpy_conv_pool as p2
import part3_kernel_stride_padding as p3
import part4_cifar10_cnn as p4

if __name__ == "__main__":
    for title, mod in [
        ("Part 1: Hugging Face Hub, Datasets & Model Cards", p1),
        ("Part 2: NumPy Convolution & Max-Pooling", p2),
        ("Part 3: Kernel Size, Stride & Padding", p3),
        ("Part 4: Basic CNN for CIFAR-10", p4),
    ]:
        print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)
        t0 = time.time()
        mod.main()
        print(f"-- done in {time.time() - t0:.1f}s")

