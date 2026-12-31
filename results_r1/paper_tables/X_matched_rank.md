**AP and rank before and after length matching, k = 3**

| Method | AP | Rank | AP, matched | Rank, matched |
|---|---|---|---|---|
| Z-distance | 0.113 | 11 | 0.115 | 11 |
| PCA reconstruction | 0.123 | 10 | 0.138 | 9 |
| kNN bank | 0.187 | 9 | 0.210 | 8 |
| DTW | 0.243 | 8 | 0.112 | 12 |
| EB-norm (no labels) | 0.097 | 12 | 0.123 | 10 |
| LR-global | 0.519 | 3 | 0.556 | 3 |
| CORAL + LR | 0.617 | 1 | 0.645 | 1 |
| MLP-norm | 0.445 | 6 | 0.452 | 6 |
| DANN | 0.391 | 7 | 0.425 | 7 |
| Ours-A | 0.451 | 5 | 0.481 | 5 |
| Ours-B | 0.553 | 2 | 0.579 | 2 |
| Ours-C | 0.512 | 4 | 0.542 | 4 |
