**Share of normal test recordings whose own score rises, k = 3**

| Method | Raw signal cut to 85% | Same share of windows removed at random |
|---|---|---|
| Z-distance | 0.438 | 0.276 |
| PCA reconstruction | 0.450 | 0.275 |
| kNN bank | 0.459 | 0.274 |
| DTW | 0.852 | 0.976 |
| EB-norm (no labels) | 0.445 | 0.273 |
| LR-global | 0.393 | 0.276 |
| CORAL + LR | 0.393 | 0.274 |
| MLP-norm | 0.410 | 0.276 |
| DANN | 0.423 | 0.274 |
| Ours-A | 0.387 | 0.278 |
| Ours-B | 0.387 | 0.281 |
| Ours-C | 0.382 | 0.189 |
