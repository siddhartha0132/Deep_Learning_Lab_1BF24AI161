"""Run all four parts of Lab Program 3 in sequence."""

import time

import part1_plain_vs_residual_cnn as p1
import part2_bn_and_augmentation as p2
import part3_transfer_learning as p3
import part4_feature_maps_gradcam as p4

if __name__ == "__main__":
    for title, mod in [
        ("Part 1: Plain vs Residual CNNs", p1),
        ("Part 2: BatchNorm & Data Augmentation", p2),
        ("Part 3: Frozen vs Partial Fine-Tuning (MobileNetV3)", p3),
        ("Part 4: Feature Maps & Grad-CAM", p4),
    ]:
        print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)
        t0 = time.time()
        mod.main()
        print(f"-- done in {time.time() - t0:.1f}s")

