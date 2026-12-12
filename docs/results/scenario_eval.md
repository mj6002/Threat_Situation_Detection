# Multi-Scenario Threat Evaluation (Out-of-Fold, Leak-Free)

- **Evaluated Videos:** 450 (18061 x 3s windows)
- **Pooled Video-Level ROC-AUC (Threat vs. Normal):** `0.8756`
- **Pooled 5-Class Accuracy:** `0.5622`
- **Pooled 5-Class Macro-F1:** `0.4633`
- **Any-Threat Recall (Threat classified != Normal):** `0.8633`
- **Temporal Alert Trigger Rate on Threat Videos:** `0.5000`
- **Temporal Alert Rate on CV Normal Videos:** `0.0733`

## Scenario-Wise Breakdown

| Scenario | Videos | Windows | Mean Peak MIL | Exact Recall | Threat-Pred Rate | Alert Videos | Alert Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 150 | 8639 | `0.1858` | `0.7067` | `0.2933` | 11 | `0.0733` |
| Abuse | 50 | 2163 | `0.6939` | `0.3200` | `0.8400` | 21 | `0.4200` |
| Assault | 50 | 1453 | `0.8363` | `0.3000` | `0.8800` | 24 | `0.4800` |
| Fighting | 50 | 2886 | `0.8505` | `0.3400` | `0.9200` | 30 | `0.6000` |
| RoadAccidents | 150 | 2920 | `0.7606` | `0.6600` | `0.8467` | 75 | `0.5000` |

## 5-Class Confusion Matrix (Rows = True, Cols = Predicted)

| True \\ Pred | Normal | Abuse | Assault | Fighting | RoadAccidents |
|---|---:|---:|---:|---:|---:|
| **Normal** | 106 | 10 | 8 | 4 | 22 |
| **Abuse** | 8 | 16 | 7 | 11 | 8 |
| **Assault** | 6 | 8 | 15 | 16 | 5 |
| **Fighting** | 4 | 10 | 13 | 17 | 6 |
| **RoadAccidents** | 23 | 9 | 11 | 8 | 99 |

## Frozen Holdout (`Testing_Normal_Videos_Anomaly`)

- **Videos:** 150 (6.0317 hours)
- **Threshold Used (Best Fold 4):** `0.6863`
- **False Alerts:** 21
- **False Alarms / Hour:** `3.4816`
