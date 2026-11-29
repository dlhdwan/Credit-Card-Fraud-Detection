Model: `lightgbm`, imbalance: `smote`, threshold strategy: `max_f1` (threshold = 0.2389, chosen on validation)

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.9821 | 0.9584 |
| ROC-AUC | 0.9995 | 0.9983 |
| Precision @ threshold | 0.9649 | 0.9579 |
| Recall @ threshold | 0.9272 | 0.8695 |
| F1 @ threshold | 0.9457 | 0.9115 |
| False-positive rate | 0.00021 | 0.00015 |
| Alerts per 1,000 txns | 6.05 | 3.50 |
| Recall @ FPR ≤ 0.1% | 0.9673 | 0.9436 |
| Recall @ FPR ≤ 1% | 0.9937 | 0.9851 |
