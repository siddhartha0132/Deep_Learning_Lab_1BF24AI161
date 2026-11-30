| Configuration | LR | Final train acc | Best test acc | Final test acc | Gap (train-test) | Time (s) |
|---|---|---|---|---|---|---|
| No BN, No Aug | 0.01 | 0.4372 | 0.4357 | 0.4357 | 0.0015 | 478.7 |
| + BatchNorm only | 0.05 | 0.9949 | 0.6940 | 0.6940 | 0.3009 | 500.5 |
| + Augmentation only | 0.01 | 0.3636 | 0.3842 | 0.3747 | -0.0111 | 489.8 |
| + BatchNorm + Augmentation | 0.05 | 0.7630 | 0.7205 | 0.7205 | 0.0425 | 527.6 |
