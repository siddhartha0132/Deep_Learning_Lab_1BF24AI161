Closed-form optimum: w*=2.937, b*=1.921, MSE*=1.0421  (lr=0.05, epochs=30)

| Variant | Updates/epoch | Total updates | Final w | Final b | Final MSE | Epochs to <=1.05*opt | Loss std (last epoch) | Time (ms) |
|---|---|---|---|---|---|---|---|---|
| Batch GD (B=N) | 1 | 30 | 2.792 | 2.283 | 1.1878 | not reached | 0.0000 | 0.4 |
| Stochastic GD (B=1) | 200 | 6000 | 2.680 | 1.822 | 1.1569 | 1 | 0.1621 | 40.2 |
| Mini-batch GD (B=16) | 13 | 390 | 2.925 | 1.922 | 1.0423 | 3 | 0.0047 | 2.9 |
