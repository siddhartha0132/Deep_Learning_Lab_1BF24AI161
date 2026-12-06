| Model | Params | Best val acc | Clean test acc | Noisy test acc | Robustness drop | Time (s) |
|---|---|---|---|---|---|---|
| MeanPool Baseline | 960,260 | 0.8793 | 0.8770 | 0.8542 | -2.28% | 1.3 |
| Multi-Kernel Word CNN | 1,010,116 | 0.8750 | 0.8695 | 0.8476 | -2.18% | 58.9 |
| Char-Only CNN (ablation) | 33,924 | 0.8610 | 0.8528 | 0.8367 | -1.61% | 158.2 |
| Char-Word Fusion CNN (ext) | 1,093,060 | 0.8630 | 0.8562 | 0.8300 | -2.62% | 231.8 |
