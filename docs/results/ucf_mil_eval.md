# UCF-Crime MIL + Threat Classifier Evaluation

Generated from leak-free 5-fold cross-validation (`src/threat_detection/evaluation/cv_runner.py`) on Kaggle dual T4 GPUs (`03_kaggle_extract_train.ipynb`), with `r3d_18` 512-d L2-normalised 3-second window features (`3` clips × `16` frames, stride `2`).

## 1. Feature Extraction Summary

| Split Role | Folders | Videos | Windows | Failures |
|---|---|---:|---:|---:|
| CV Threat | `Abuse` (`50`), `Assault` (`50`), `Fighting` (`50`), `RoadAccidents` (`150`) | 300 | 9,422 | 0 |
| CV Normal | `Training_Normal_Videos_Anomaly` (`100`, `seed=42`), `z_Normal_Videos_event` (`50`) | 150 | 8,639 | 0 |
| Frozen Holdout | `Testing_Normal_Videos_Anomaly` | 150 | 7,238 | 0 |
| **Total** | | **600** | **25,299** | **0** |

## 2. Cross-Validation Summary (`450` CV Videos)

- **Folds:** 5 (`360` train / `90` val per fold; `Testing_Normal_Videos_Anomaly` strictly excluded)
- **Mean Val ROC-AUC:** `0.8839`
- **Mean Val Accuracy:** `0.5622`
- **Mean Val Macro-F1:** `0.4655`
- **Mean Val False Alarms / Hour (`quantile=0.98`):** `3.0089`
- **Exported Production Bundle:** Fold `4` (`val_roc_auc=0.9011`, `val_threshold=0.6863`, `val_fa_per_hr=1.7291`) → `models/ucf_bundle.pt`

| Fold | Train | Val | Val ROC-AUC | Val Threshold | Val Accuracy | Val Macro-F1 | Val FA/hr |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 360 | 90 | `0.8606` | `0.9996` | `0.4444` | `0.3338` | `3.3058` |
| 1 | 360 | 90 | `0.8939` | `0.3756` | `0.6444` | `0.5460` | `2.7219` |
| 2 | 360 | 90 | `0.8872` | `0.0125` | `0.6778` | `0.5682` | `3.6669` |
| 3 | 360 | 90 | `0.8767` | `0.9999` | `0.5222` | `0.4132` | `3.6210` |
| 4 | 360 | 90 | `0.9011` | `0.6863` | `0.5222` | `0.4665` | `1.7291` |

### Per-Class Validation Metrics (Pooled Across Folds)

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 150 | `0.7211` | `0.7067` | `0.7138` |
| Abuse | 50 | `0.3019` | `0.3200` | `0.3107` |
| Assault | 50 | `0.2778` | `0.3000` | `0.2885` |
| Fighting | 50 | `0.3036` | `0.3400` | `0.3208` |
| RoadAccidents | 150 | `0.7071` | `0.6600` | `0.6828` |

## 3. Frozen Holdout Evaluation (`Testing_Normal_Videos_Anomaly`)

Single-pass evaluation run after freezing Fold `4` (`threshold=0.6863`, `PersistenceAlerter(min_consecutive=3, cooldown_seconds=30.0)`):

- **`Testing_Normal_Videos_Anomaly` videos:** `150`
- **Total duration (hours):** `6.0317`
- **False alerts:** `21`
- **False alarms / hour:** `3.4816`
