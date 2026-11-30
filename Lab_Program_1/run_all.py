"""Run every part of Lab Program 1 in sequence. Outputs go to ./results/."""

import time

import part1_gradient_descent_variants as p1
import part2_optimizers_lr_schedules as p2
import part3_overfitting_regularization as p3
import part4_plain_vs_residual as p4

if __name__ == "__main__":
    for title, mod in [("Part 1: GD variants", p1), ("Part 2: Optimizers & LR schedules", p2),
                       ("Part 3: Overfitting & regularisation", p3),
                       ("Part 4: Plain vs Residual MLP", p4)]:
        print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)
        t0 = time.time()
        mod.main()
        print(f"-- done in {time.time() - t0:.1f}s")

