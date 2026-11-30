# Lab Program 1 – Optimisation & Regularisation of MLPs (Continuous Evaluation)

**USN:** 1BF24AI161

> Demonstrate batch, stochastic, and mini-batch gradient descent on a small dataset. Using an MLP on a subset of
> Fashion-MNIST, compare selected momentum-based and adaptive optimizers with constant and scheduled learning rates.
> Investigate overfitting, evaluate dropout, L2 regularization, and data augmentation, apply early stopping, and compare
> plain and residual MLPs under controlled training conditions.

## Files

| File | Purpose |
|---|---|
| [common.py](common.py) | Data loading (Fashion-MNIST subset), augmentation, MLP / Plain / Residual models, training loop (LR scheduler, L2, augmentation, early stopping) |
| [part1_gradient_descent_variants.py](part1_gradient_descent_variants.py) | Batch vs stochastic vs mini-batch GD, written from scratch in NumPy |
| [part2_optimizers_lr_schedules.py](part2_optimizers_lr_schedules.py) | SGD+Momentum, Nesterov, RMSprop, Adam × Constant / StepLR / Cosine LR |
| [part3_overfitting_regularization.py](part3_overfitting_regularization.py) | Overfitting, Dropout, L2, data augmentation, early stopping |
| [part4_plain_vs_residual.py](part4_plain_vs_residual.py) | Plain vs residual MLPs at 6 / 10 / 18 / 34 layers |
| [run_all.py](run_all.py) | Runs all four parts |
| [results/](results/) | Every plot, a markdown table and JSON for each part |

## How to run

```bash
pip install -r ../requirements.txt
python run_all.py            # or run any partX_*.py on its own
```

Runs on a CPU in about 3 minutes in total. Seeds are fixed, so the numbers below can be reproduced.

## Experimental setup (controlled conditions)

* **Data:** Fashion-MNIST, a random subset of the training images split into train/validation. Testing uses the official 10k test set. Inputs are normalised (mean 0.286, std 0.353).
* **Every comparison is controlled:** each run uses `set_seed(42)` before building the model, so initial weights are identical. A seeded generator gives every run the same mini-batch order. Epochs, batch size (64) and data are also fixed. Only the factor being studied changes.
* Train accuracy and loss are measured on the clean training set in `eval()` mode, so the train–val gap fairly measures overfitting.

---

## Part 1 – Batch vs Stochastic vs Mini-batch Gradient Descent

Dataset: 200 points, `y = 3x + 2 + N(0,1)`. Model `ŷ = wx + b`, MSE loss, lr = 0.05, 30 epochs, poor initial values (w,b) = (−4, 8).

![GD variants](results/part1_gd_variants.png)

| Variant | Updates/epoch | Total updates | Final w | Final b | Final MSE | Epochs to ≤1.05×opt | Loss std (last epoch) |
|---|---|---|---|---|---|---|---|
| Batch GD (B=N) | 1 | 30 | 2.792 | 2.283 | 1.1878 | not reached | 0.0000 |
| Stochastic GD (B=1) | 200 | 6000 | 2.680 | 1.822 | 1.1569 | 1 | 0.1621 |
| Mini-batch GD (B=16) | 13 | 390 | 2.925 | 1.922 | 1.0423 | 3 | 0.0047 |

Closed-form optimum: w* = 2.937, b* = 1.921, MSE* = 1.0421.

**Observations**
* **Batch GD** uses the exact gradient, so its path is smooth and the loss falls every step. It makes only one update per epoch, so it is the slowest per epoch and does not reach the optimum within 30 epochs.
* **SGD** makes N updates per epoch and gets near the optimum within the first epoch. Its gradient is very noisy, though: with a constant LR it keeps bouncing around the minimum (the red cloud in the trajectory plot) and never settles. Its final MSE is worse than mini-batch.
* **Mini-batch GD** gets the best of both: it converges fast, reaches the optimum almost exactly, has low variance, and suits vectorised hardware.
* Plotted against the *number of updates*, all three curves nearly coincide. The difference is how much computation and noise each update costs.

---

## Part 2 – Momentum-based vs Adaptive Optimisers, Constant vs Scheduled LR

MLP 784-256-128-10, 10k training images, 2k validation, 20 epochs, batch 64.
SGD-family base lr = 0.05 (momentum 0.9). Adaptive base lr = 1e-3.
Schedules: **Constant**, **StepLR** (×0.1 every 8 epochs), **Cosine annealing** (to 0 at epoch 20).

![Optimiser curves](results/part2_optimizers_curves.png)

| Optimizer | LR schedule | Final train loss | Final val loss | Min val loss | Best val acc | Test acc | Epoch val acc ≥ 85% |
|---|---|---|---|---|---|---|---|
| SGD+Momentum | Constant | 0.1665 | 0.5274 | 0.4289 | 0.8650 | 0.8428 | 10 |
| SGD+Momentum | StepLR | 0.1311 | 0.4095 | 0.3931 | 0.8740 | 0.8658 | 9 |
| SGD+Momentum | Cosine | 0.0731 | 0.4711 | 0.4126 | 0.8715 | 0.8653 | 7 |
| SGD+Nesterov | Constant | 0.1193 | 0.5255 | 0.4142 | 0.8650 | 0.8535 | 6 |
| SGD+Nesterov | StepLR | 0.1066 | 0.4165 | 0.3862 | 0.8735 | 0.8657 | 6 |
| SGD+Nesterov | Cosine | 0.0516 | 0.5048 | 0.4172 | 0.8705 | **0.8668** | 7 |
| RMSprop | Constant | 0.2207 | 0.6548 | 0.3838 | 0.8700 | 0.8182 | 3 |
| RMSprop | StepLR | 0.1453 | 0.3870 | 0.3728 | 0.8745 | 0.8652 | 3 |
| RMSprop | Cosine | 0.0943 | 0.4172 | 0.3821 | 0.8740 | 0.8652 | 3 |
| Adam | Constant | 0.0939 | 0.5126 | 0.3850 | **0.8810** | 0.8524 | 4 |
| Adam | StepLR | 0.1411 | 0.3745 | **0.3625** | 0.8775 | 0.8636 | 4 |
| Adam | Cosine | 0.0926 | 0.3915 | 0.3668 | **0.8810** | 0.8641 | 4 |

![Test accuracy](results/part2_test_accuracy.png)

**Observations**
* **Adaptive optimisers converge faster.** RMSprop and Adam pass 85% validation accuracy by epoch 3–4, against epochs 6–10 for SGD+Momentum. Adam reaches the lowest validation loss of any optimiser.
* **Nesterov momentum** converges faster and more steadily than classical momentum at the same LR (85% at epoch 6 instead of 10, with lower train loss), because it looks one step ahead.
* **LR scheduling matters more than the choice of optimiser.** With a *constant* LR, every optimiser oscillates at the end of training (validation accuracy jumps by 2–4%). RMSprop is the clearest case: its final test accuracy is 81.8%, even though it reached 87.0% validation accuracy earlier. Both **StepLR** and **Cosine** shrink the step size near the end, so the weights settle into a minimum. That improves final test accuracy by 1–5 points for every optimiser and makes all eight scheduled runs land at 86.4–86.7%.
* StepLR's sudden drop gives a visible jump at epoch 9. Cosine decays smoothly and reaches the lowest *training* loss, which leaves a slightly larger train–val gap.

---

## Part 3 – Overfitting, Dropout, L2, Data Augmentation, Early Stopping

To make overfitting obvious: only **2,000 training images**, a large **MLP 784-512-512-10 (~670k parameters)**, Adam (lr 1e-3), 100 epochs.
L2 is added explicitly as `λ·Σ‖W‖²` (biases excluded). Augmentation means a random shift of ±2 px, rotation of ±10° and horizontal flip ([examples](results/part3_augmentation_examples.png)). Early stopping watches validation loss with patience 10 and restores the best weights.

![Loss curves](results/part3_loss_curves.png)

| Configuration | Epochs run | Best epoch | Train acc | Val acc | Gap (train−val) | Min val loss | Final val loss | Test acc |
|---|---|---|---|---|---|---|---|---|
| Baseline | 100 | 9 | 1.0000 | 0.8385 | 0.1615 | 0.4850 | **1.3361** | 0.8246 |
| Dropout 0.3 | 100 | 6 | 0.9935 | 0.8430 | 0.1505 | 0.4715 | 1.0189 | 0.8222 |
| Dropout 0.5 | 100 | 8 | 0.9870 | 0.8390 | 0.1480 | 0.4806 | 0.9075 | 0.8208 |
| L2 1e-4 | 100 | 6 | 1.0000 | 0.8345 | 0.1655 | 0.4837 | 0.9919 | 0.8270 |
| L2 1e-3 | 100 | 8 | 1.0000 | 0.8340 | 0.1660 | 0.4758 | 0.7066 | 0.8179 |
| Augmentation | 100 | 24 | 0.9295 | 0.8255 | 0.1040 | 0.5085 | 0.7444 | 0.8094 |
| Baseline + EarlyStop | 19 | 9 | 0.9460 | 0.8435 | 0.1025 | 0.4850 | 0.4850 | 0.8266 |
| Dropout+L2+Aug + EarlyStop | 69 | 59 | 0.8565 | 0.8200 | **0.0365** | 0.4968 | 0.4968 | 0.8099 |

(For the early-stopping rows, the metrics are those of the restored best epoch.)

![Gap](results/part3_val_acc_and_gap.png)

**Observations**
* **Overfitting is clear in the baseline.** Validation loss is lowest at epoch 9 (0.485). After that the training loss falls to ≈0 and train accuracy reaches 100%, while validation loss climbs to 1.34, almost 3× its minimum. The network memorises the 2k images and becomes confidently wrong on unseen ones.
* **Dropout** (0.3 → 0.5) slows memorisation (train accuracy stays below 100%) and reduces the late rise in validation loss (1.34 → 1.02 → 0.91).
* **L2** keeps the weights small, so predictions are less over-confident. λ = 1e-3 halves the final validation loss (1.34 → 0.71). With Adam, a loss-based L2 term is partly cancelled by the per-parameter scaling, so strong λ (≥1e-2 in a side sweep) starts to underfit; AdamW-style decoupled weight decay is the usual fix.
* **Data augmentation** gives the most *stable* validation curve and the smallest gap of the single methods (0.104). Its best epoch moves from 9 to 24, because the model sees a "new" dataset every epoch.
* **Early stopping** is the cheapest and most effective fix here. It stops at epoch 19, restores the epoch-9 weights, and matches the best test accuracy of all runs (0.827) while using a fifth of the computation.
* **Combining** dropout, L2, augmentation and early stopping shrinks the generalisation gap from 16.2% to **3.7%**, the most robust model.
* **Caveat (honest reading):** with only 2k training images, re-running with a different seed moves test accuracy by about ±0.5–1%. That is the same size as the differences between the regularisers. The clear, repeatable effects of regularisation in this experiment are on **validation loss, confidence and the train–val gap**, not on top-1 accuracy. The ±10° rotation and flip augmentations are fairly strong for a 2k-sample MLP and cost a little accuracy within 100 epochs (shift-only augmentation got 0.815–0.825 in a side sweep).

---

## Part 4 – Plain vs Residual MLPs (controlled)

For each depth, both networks have **exactly the same layers and parameter count, the same initial weights (seed 42), the same batch order, optimiser (SGD+momentum 0.9, lr 0.01), 15 epochs and the same data** (10k train). The *only* difference is the identity shortcut:

```
plain    block:  h ← ReLU(W2·ReLU(W1·h))
residual block:  h ← ReLU(h + W2·ReLU(W1·h))
```

![Plain vs residual](results/part4_plain_vs_residual_curves.png)

| Model | Params | Train loss (ep1) | Final train loss | Final val acc | Test acc | ‖∇W₁‖/‖∇W_last‖ at init |
|---|---|---|---|---|---|---|
| Plain-6 | 167,818 | 1.2167 | 0.2233 | 0.8465 | 0.8529 | 1.8e+00 |
| Residual-6 | 167,818 | 0.5347 | 0.1682 | 0.8570 | 0.8531 | 2.9e+00 |
| Plain-10 | 233,866 | 2.3026 | 0.4673 | 0.8000 | 0.7984 | 4.7e-02 |
| Residual-10 | 233,866 | 0.5293 | 0.1565 | 0.8615 | 0.8544 | 2.7e+00 |
| Plain-18 | 365,962 | 2.3026 | 2.3025 | 0.0940 | 0.1000 | 3.6e-05 |
| Residual-18 | 365,962 | 0.5021 | 0.1341 | 0.8675 | **0.8583** | 2.1e+00 |
| Plain-34 | 630,154 | 2.3026 | 2.3024 | 0.1005 | 0.1000 | 2.0e-11 |
| Residual-34 | 630,154 | 0.4585 | 0.1496 | 0.8655 | 0.8576 | 1.8e+00 |

![Depth and gradients](results/part4_depth_and_gradients.png)

**Observations**
* **At small depth (6 layers)** the two are equivalent in accuracy (85.3%). The residual network still trains faster in epoch 1 (0.53 vs 1.22 train loss).
* **The plain network degrades as depth grows.** At 10 layers it learns slowly (79.8%). At 18 and 34 layers it **does not train at all**: the loss stays at ln(10) = 2.3026 and accuracy is chance (10%). This happens even though the network has *more* capacity, so it is an optimisation problem, not overfitting.
* **Cause – vanishing gradients:** at initialisation, the 34-layer plain network's gradient norm decays geometrically towards the input. The first layer's gradient is about 10⁻¹² of the last layer's, so the early layers receive almost no learning signal.
* **Residual networks do not degrade.** The identity shortcut gives the gradient a direct path (`∂h_{l+1}/∂h_l = I + ∂F/∂h_l`), so per-layer gradient norms stay roughly constant across all 34 layers. Accuracy *improves slightly* with depth (85.3% → 85.8%), and the 34-layer residual network trains as easily as the 6-layer one.

---

## Overall conclusions

1. **Mini-batch GD** is the practical choice: it updates far more often than batch GD with much less noise than SGD.
2. **Adaptive optimisers (Adam/RMSprop)** converge fastest. **Nesterov** improves on classical momentum. A **decaying LR schedule** (StepLR/Cosine) matters about as much as the optimiser and removes late-training oscillation.
3. With little data, a large MLP **overfits**. Dropout, L2 and augmentation all slow memorisation and reduce validation loss and the generalisation gap. **Early stopping** is the simplest effective tool, and combining all of them gives the smallest gap.
4. **Residual connections** are what make deep MLPs trainable. Under identical conditions, plain networks of 18 or more layers fail completely because of vanishing gradients, while residual networks train normally at 34 layers.
