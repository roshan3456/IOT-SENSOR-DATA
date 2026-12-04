# DEMO ONLY – NOT RESEARCH RESULTS

Source: `/mnt/data/roshan_execution/Roshan_Predictive_Maintenance_Full_Implementation/data/demo/DEMO_NOT_UCI.csv`; SHA256 `6b0f08e8f9d5d929a755dd6b21c51cf3999f532febfa45335a576900a2dfc3eb`.

Model selected: **Random Forest**; decision threshold **0.16**.

| Held-out test metric | Score |
|---|---:|
| accuracy | 0.9067 |
| precision | 0.3778 |
| recall | 1.0000 |
| f1 | 0.5484 |
| f2 | 0.7522 |
| roc_auc | 0.9751 |
| average_precision | 0.7567 |

Test confusion matrix: TP=17, FP=28, FN=0, TN=255.

**Interpretation:** these are hold-out classification results on a synthetic data-generating process, not measured equipment downtime savings or early-warning lead time. Random splitting cannot guarantee generalization to independent machines or future periods.
