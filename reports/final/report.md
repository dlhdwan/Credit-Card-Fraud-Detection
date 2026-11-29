Model: `hgb`, imbalance: `none`, threshold strategy: `max_f1` (threshold = 0.1808, chosen on validation)

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.9792 | 0.9453 |
| ROC-AUC | 0.9997 | 0.9985 |
| Precision @ threshold | 0.9531 | 0.9294 |
| Recall @ threshold | 0.9209 | 0.8531 |
| F1 @ threshold | 0.9367 | 0.8896 |
| False-positive rate | 0.00029 | 0.00025 |
| Alerts per 1,000 txns | 6.09 | 3.54 |
| Recall @ FPR ≤ 0.1% | 0.9610 | 0.9268 |
| Recall @ FPR ≤ 1% | 0.9916 | 0.9786 |
