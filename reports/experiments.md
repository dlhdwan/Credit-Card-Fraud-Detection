All numbers are on the **validation** period; test is untouched.

| Model | Imbalance | PR-AUC | Recall@FPR≤0.1% | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| hgb | none | 0.9792 | 0.9610 | 0.9531 | 0.9209 | 0.9367 | 0.00029 |
| hgb | class_weight | 0.9764 | 0.9610 | 0.9289 | 0.9378 | 0.9333 | 0.00045 |
| logreg | none | 0.5716 | 0.4800 | 0.7605 | 0.4789 | 0.5877 | 0.00096 |
| logreg | class_weight | 0.3016 | 0.2089 | 0.4131 | 0.4641 | 0.4372 | 0.00418 |
