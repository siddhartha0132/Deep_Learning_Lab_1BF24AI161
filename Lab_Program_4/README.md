# Lab Program 4 – Multi-Kernel 1D CNN for AG News & Character–Word Fusion (Continuous Evaluation)

**USN:** 1BF24AI161

> Build a multi-kernel 1D CNN for AG News text classification and compare it with a mean-pooled embedding baseline. Implement one student-designed extension, such as character–word feature fusion, gated convolution, or robustness to spelling errors. Evaluate the contribution of the extension through an ablation.

## Files

| File | Purpose |
|---|---|
| [common.py](common.py) | `fancyzhx/ag_news` loader, word & char tokenizers, spelling-noise generator, `MeanPoolBaseline`, `MultiKernelWordCNN`, `CharOnlyCNN`, `CharWordFusionCNN` |
| [run_experiments.py](run_experiments.py) | Controlled training & evaluation on both clean and spelling-noise AG News test sets |
| [run_all.py](run_all.py) | Entry point running all experiments |
| [results/](results/) | Comparison & ablation plots, confusion matrix, `summary.md`, `results.json` |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py
```

---

## Experimental Setup & Student-Designed Extension

- **Dataset:** AG News (`fancyzhx/ag_news`, 4 classes: World, Sports, Business, Sci/Tech) — 20,000 train / 3,000 val / 7,600 official test articles.
- **Controlled training:** `AdamW(lr=2e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, 8 epochs, batch size 128, `seed=42`.
- **Student-designed extension (`CharWordFusionCNN`):** Combines a word-level multi-kernel 1D CNN (`k=3,4,5`) with a character-level multi-kernel 1D CNN (`k=3,5,7`) via `LayerNorm` + MLP fusion head, evaluated against `CharOnlyCNN` and `MultiKernelWordCNN` in a 4-way ablation on both **clean** and **spelling-noise** (25% of words ≥ 4 chars perturbed with character swap/drop/substitution) test sets.

## Results & Ablation

| Model | Params | Best val acc | Clean test acc | Noisy test acc | Robustness drop | Time (s) |
|---|---|---|---|---|---|---|
| MeanPool Baseline | 960,260 | 0.8793 | **0.8770** | **0.8542** | -2.28% | 1.3 |
| Multi-Kernel Word CNN | 1,010,116 | 0.8750 | 0.8695 | 0.8476 | -2.18% | 58.9 |
| Char-Only CNN (ablation) | **33,924** | 0.8610 | 0.8528 | 0.8367 | **-1.61%** | 158.2 |
| Char-Word Fusion CNN (ext) | 1,093,060 | 0.8630 | 0.8562 | 0.8300 | -2.62% | 231.8 |

![AG News Comparison & Ablation](results/agnews_comparison_and_ablation.png)
![AG News Confusion Matrix](results/agnews_confusion_matrix.png)

**Observations:**
- **MeanPool Baseline** is remarkably strong and fast (`87.70%` in `1.3s`) on AG News because news-topic classification relies heavily on global unigram keywords rather than strict word order.
- **Char-Only CNN** uses **30× fewer parameters** (`33,924` vs `1.01M`) and exhibits the **smallest accuracy drop under spelling noise** (`-1.61%`), confirming that character n-grams provide subword resilience.
- **Char-Word Fusion CNN** improves over `Char-Only CNN` on clean text (`85.62%` vs `85.28%`), though with 1.09M parameters on 20k training articles it overfits faster (train acc `98.84%`, val loss rising after epoch 2) than the simpler `MultiKernelWordCNN` (`86.95%`).
