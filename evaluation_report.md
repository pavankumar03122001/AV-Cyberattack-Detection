# Evaluation report

Dataset: CICIoV2024 (decimal)  
Split: chronological 70/15/15 blocks inside every recording  
Rows: train 985,750 / validation 211,234 / test 211,235  
Final models: selected settings refitted on train + validation, tested once on test  
Test rows with a message pattern never seen in the final fit: 15,554

## Held-out test results

### Binary

| Model | Settings | Accuracy | Precision | Recall | F1 | False-positive rate | F1 on unseen patterns |
|---|---|---:|---:|---:|---:|---:|---:|
| Majority-class baseline | strategy=always predict the most common class | 0.8690 | 0.0000 | 0.0000 | 0.0000 | 0.000000 | 0.0000 |
| ID-only tree (shortcut check) | inputs=CAN ID only | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000000 | 1.0000 |
| Decision Tree **(selected)** | features=raw, max_depth=12, class_weight=None | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000000 | 1.0000 |
| Random Forest | features=raw, n_estimators=100, max_depth=None, class_weight=balanced_subsample | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000000 | 1.0000 |

### Multiclass

| Model | Settings | Accuracy | Macro-F1 | Weighted-F1 | False-positive rate | Macro-F1 on unseen patterns |
|---|---|---:|---:|---:|---:|---:|
| Majority-class baseline | strategy=always predict the most common class | 0.8690 | 0.1550 | 0.8081 | 0.000000 | 0.0258 |
| ID-only tree (shortcut check) | inputs=CAN ID only | 0.9752 | 0.6264 | 0.9658 | 0.000000 | 1.0000 |
| Decision Tree **(selected)** | features=raw, max_depth=6, class_weight=balanced | 1.0000 | 1.0000 | 1.0000 | 0.000000 | 1.0000 |
| Random Forest | features=raw, n_estimators=100, max_depth=12, class_weight=balanced_subsample | 0.9764 | 0.8609 | 0.9760 | 0.000000 | 0.6667 |

### Per-class results of the selected attack-type model (test set)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| BENIGN | 1.0000 | 1.0000 | 1.0000 | 183,561 |
| DoS | 1.0000 | 1.0000 | 1.0000 | 11,200 |
| GAS | 1.0000 | 1.0000 | 1.0000 | 1,499 |
| RPM | 1.0000 | 0.9996 | 0.9998 | 8,235 |
| SPEED | 1.0000 | 1.0000 | 1.0000 | 3,743 |
| STEERING_WHEEL | 1.0000 | 1.0000 | 1.0000 | 2,997 |

## Sensitivity check: random split (NOT used for any decision)

Same settings, random stratified 85/15 split: detection F1 1.00000, attack-type macro-F1 0.99999. The gap to the chronological test shows how much a random split would overstate performance.

## Transparency check: selected settings fitted on the training block only

Detection F1 1.00000; attack-type macro-F1 0.83162 (unseen messages: 0.56258). The difference to the final model shows the value of refitting on train + validation, which contains the newer RPM/SPEED attack behaviour.


## Inference latency

```
{
  "batch_rows": 211235,
  "batch_seconds": 0.085,
  "microseconds_per_row_batch": 0.4,
  "single_row_ms_median": 5.65,
  "single_row_ms_p95": 8.97,
  "hardware": "Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (20 logical CPUs)"
}
```
