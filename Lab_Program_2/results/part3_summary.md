# Part 3 - Kernel Size, Stride, and Padding

## Output dimensions formula: `floor((H + 2*p - k) / s) + 1`

| Input | Kernel k | Stride s | Padding p | Output | Params (3->32) |
|---|---|---|---|---|---|
| 32x32 | 3x3 | 1 | 0 | 30x30 | 864 |
| 32x32 | 3x3 | 1 | 1 | 32x32 | 864 |
| 32x32 | 3x3 | 2 | 1 | 16x16 | 864 |
| 32x32 | 5x5 | 1 | 0 | 28x28 | 2400 |
| 32x32 | 5x5 | 1 | 2 | 32x32 | 2400 |
| 32x32 | 5x5 | 2 | 2 | 16x16 | 2400 |
| 32x32 | 7x7 | 1 | 3 | 32x32 | 4704 |
| 32x32 | 7x7 | 4 | 3 | 8x8 | 4704 |

## Controlled CNN Ablation (CIFAR-10 10k subset, 10 epochs)

| Configuration | Params | Final feat map | Best test acc | Final test acc | Time (s) |
|---|---|---|---|---|---|
| k=3, same, MaxPool (baseline) | 94,762 | 4x4x128 | 0.5909 | 0.5909 | 52.9 |
| k=5, same, MaxPool | 260,138 | 4x4x128 | 0.6202 | 0.6202 | 88.5 |
| k=7, same, MaxPool | 508,202 | 4x4x128 | 0.6401 | 0.6401 | 135.1 |
| k=3, valid, MaxPool | 94,762 | 2x2x128 | 0.6473 | 0.6473 | 34.8 |
| k=3, same, Strided Conv (s=2) | 94,762 | 4x4x128 | 0.5247 | 0.5247 | 41.8 |
