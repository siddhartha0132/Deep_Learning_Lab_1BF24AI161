| Optimizer | LR schedule | Final train loss | Final val loss | Min val loss | Best val acc | Test acc | Epoch val acc>=85% | Time (s) |
|---|---|---|---|---|---|---|---|---|
| SGD+Momentum | Constant | 0.1665 | 0.5274 | 0.4289 | 0.8650 | 0.8428 | 10 | 1.1 |
| SGD+Momentum | StepLR | 0.1311 | 0.4095 | 0.3931 | 0.8740 | 0.8658 | 9 | 1.1 |
| SGD+Momentum | Cosine | 0.0731 | 0.4711 | 0.4126 | 0.8715 | 0.8653 | 7 | 1.1 |
| SGD+Nesterov | Constant | 0.1193 | 0.5255 | 0.4142 | 0.8650 | 0.8535 | 6 | 1.2 |
| SGD+Nesterov | StepLR | 0.1066 | 0.4165 | 0.3862 | 0.8735 | 0.8657 | 6 | 1.2 |
| SGD+Nesterov | Cosine | 0.0516 | 0.5048 | 0.4172 | 0.8705 | 0.8668 | 7 | 1.2 |
| RMSprop | Constant | 0.2207 | 0.6548 | 0.3838 | 0.8700 | 0.8182 | 3 | 1.4 |
| RMSprop | StepLR | 0.1453 | 0.3870 | 0.3728 | 0.8745 | 0.8652 | 3 | 1.4 |
| RMSprop | Cosine | 0.0943 | 0.4172 | 0.3821 | 0.8740 | 0.8652 | 3 | 1.4 |
| Adam | Constant | 0.0939 | 0.5126 | 0.3850 | 0.8810 | 0.8524 | 4 | 1.5 |
| Adam | StepLR | 0.1411 | 0.3745 | 0.3625 | 0.8775 | 0.8636 | 4 | 1.5 |
| Adam | Cosine | 0.0926 | 0.3915 | 0.3668 | 0.8810 | 0.8641 | 4 | 1.5 |
