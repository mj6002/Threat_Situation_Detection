# Crowd & Stampede Detector Evaluation

> Metrics below are populated exclusively from `outputs/results/crowd_eval.json`, `outputs/results/crowd_eval_tuned.json`, `outputs/results/crowd_tuning_suggestion.yaml`, `outputs/scores/crowd_umn_57473f51.csv`, and `outputs/failures/crowd/`.

## 1. Setup

- **Primary dataset**: UMN unusual crowd activity — 1 concatenated video (`data/raw/umn/Crowd-Activity-All.avi`, 30 fps) split into 11 sequences across 3 scenes (`scene_1` lawn: 2 clips, `scene_2` indoor: 6 clips, `scene_3` plaza: 3 clips) at visually verified cut frames `625, 1453, 2002, 2687, 3455, 4018, 4929, 5596, 6254, 6931` (`data/raw/umn/clips/umn_s<scene>_q<NN>.avi`).
- **Clip annotations**: [data/labels/umn_events.csv](file:///d:/pwskills/project/CV-minor-project/data/labels/umn_events.csv) (template in [data/labels/umn_events.template.csv](file:///d:/pwskills/project/CV-minor-project/data/labels/umn_events.template.csv)).
- **Segmentation (sliding-window evaluation)**: window `6` frames × `0.5` s (`2.5` s span), hop `0.5` s (`crowd.eval_hop_s: 0.5`), yielding **466 segments** across all 11 clips (`388` normal, `78` abnormal).
- **Segment labelling**: A segment is labelled `abnormal` (`1`) if it overlaps `[abnormal_start_s, abnormal_end_s]` by `>= 0.5` (`crowd.label_min_overlap_fraction`).
- **Evaluation split**: Leave-one-scene-out (LOSO) across the 3 UMN scenes — tune on 2 scenes, test on the 1 held-out scene. Main metrics report held-out test performance only.
- **Baseline**: Threshold on raw mean flow speed (`baseline_speed`, px/s) alone, with the threshold chosen on each fold's 2 tuning scenes.
- **Low-confidence policy (`fusion.min_confidence = 0.3`)**: Reported both ways:
  1. Counting low-confidence segments as "no alert" (`0`).
  2. Excluding low-confidence segments (`excluded_count` reported).

## 2. Main Results (Leave-One-Scene-Out Test)

Source files: `outputs/results/crowd_eval.json` (provisional `configs/default.yaml`, `eval_threshold = 0.5`) and `outputs/results/crowd_eval_tuned.json` (per-fold LOSO tuned parameters from `tune_crowd.py`, `eval_threshold = 0.4`).

### 2a. Low-confidence counted as "no alert"

| Model | Fold (Held-out) | Normal P | Normal R | Normal F1 | Abnormal P | Abnormal R | Abnormal F1 | Confusion (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `CrowdDetector` (provisional, `th=0.5`) | `scene_1` | 0.852 | 1.000 | 0.920 | 0.000 | 0.000 | 0.000 | 75 / 0 / 13 / 0 |
| `CrowdDetector` (provisional, `th=0.5`) | `scene_2` | 0.775 | 1.000 | 0.873 | 0.000 | 0.000 | 0.000 | 193 / 0 / 56 / 0 |
| `CrowdDetector` (provisional, `th=0.5`) | `scene_3` | 0.930 | 1.000 | 0.964 | 0.000 | 0.000 | 0.000 | 120 / 0 / 9 / 0 |
| **`CrowdDetector` (provisional Mean Test)** | **All 3** | **0.853** | **1.000** | **0.919** | **0.000** | **0.000** | **0.000** | **—** |
| `CrowdDetector` (LOSO-tuned, `th=0.4`) | `scene_1` | 0.914 | 0.987 | 0.949 | 0.857 | 0.462 | 0.600 | 74 / 1 / 7 / 6 |
| `CrowdDetector` (LOSO-tuned, `th=0.4`) | `scene_2` | 0.785 | 0.984 | 0.874 | 0.571 | 0.071 | 0.127 | 190 / 3 / 52 / 4 |
| `CrowdDetector` (LOSO-tuned, `th=0.4`) | `scene_3` | 0.930 | 1.000 | 0.964 | 0.000 | 0.000 | 0.000 | 120 / 0 / 9 / 0 |
| **`CrowdDetector` (LOSO-tuned Mean Test)** | **All 3** | **0.876** | **0.990** | **0.929** | **0.476** | **0.178** | **0.242** | **—** |
| Speed-only baseline | `scene_1` | 1.000 | 0.613 | 0.760 | 0.310 | 1.000 | 0.473 | 46 / 29 / 0 / 13 |
| Speed-only baseline | `scene_2` | 0.891 | 0.508 | 0.647 | 0.317 | 0.786 | 0.451 | 98 / 95 / 12 / 44 |
| Speed-only baseline | `scene_3` | 0.200 | 0.008 | 0.016 | 0.040 | 0.556 | 0.075 | 1 / 119 / 4 / 5 |
| **Speed-only baseline (Mean Test)** | **All 3** | **0.697** | **0.376** | **0.474** | **0.222** | **0.780** | **0.333** | **—** |

### 2b. Low-confidence segments excluded (`confidence < fusion.min_confidence`)

| Model | Fold (Held-out) | Excluded / Total | Normal F1 | Abnormal F1 |
|---|---|---:|---:|---:|
| `CrowdDetector` (provisional) | `scene_1` | 0 / 88 | 0.920 | 0.000 |
| `CrowdDetector` (provisional) | `scene_2` | 10 / 249 | 0.867 | 0.000 |
| `CrowdDetector` (provisional) | `scene_3` | 0 / 129 | 0.964 | 0.000 |
| **`CrowdDetector` (provisional Mean Test)** | **All 3** | **10 / 466** | **0.917** | **0.000** |
| `CrowdDetector` (LOSO-tuned) | `scene_1` | 0 / 88 | 0.949 | 0.600 |
| `CrowdDetector` (LOSO-tuned) | `scene_2` | 10 / 249 | 0.867 | 0.127 |
| `CrowdDetector` (LOSO-tuned) | `scene_3` | 0 / 129 | 0.964 | 0.000 |
| **`CrowdDetector` (LOSO-tuned Mean Test)** | **All 3** | **10 / 466** | **0.927** | **0.242** |

## 3. Detection Latency & False Alarms per Hour

Source files: `outputs/results/crowd_eval.json` and `outputs/results/crowd_eval_tuned.json` (`PersistenceAlerter` uses `configs/default.yaml` `alerts`: `threshold=0.6`, `min_consecutive=3`, `cooldown_seconds=30`).

| Model | Seg Lat (with `q11`, n=11) | Seg Misses (with `q11`) | Seg Lat (excl. `q11`, n=10) | Seg Misses (excl. `q11`) | Alert Lat (`PersistenceAlerter`, with `q11`) | Alert Misses (with `q11`) | Alert Lat (excl. `q11`) | Alert Misses (excl. `q11`) | False Alarms / Hour (Normal) |
|---|---|---|---|---|---|---|---|---|---:|
| `CrowdDetector` (provisional) | miss | 11 | miss | 10 | miss | 11 | miss | 10 | 0.00 |
| `CrowdDetector` (LOSO-tuned) | 1.70 s (pooled) / 1.55 s (fold mean) | 8 | 1.70 s (pooled) | 7 | miss | 11 | miss | 10 | 26.37 |
| Speed-only baseline | 0.33 s (fold mean) | 0 | 0.36 s | 0 | N/A | N/A | N/A | N/A | 3210.24 |

- **Truncated clip (`umn_s3_q11.avi`)**: segment latency = `miss`, alert-level latency = `miss` (*truncated panic (about 2 s of footage)*).

## 4. Inference Time

Source file: `outputs/results/crowd_eval.json` (measured over `466` segments in `outputs/scores/crowd_umn_57473f51.csv`).

- **Frame size used after resizing (`max_width = 320`)**: `320 x 240`
- **Mean inference time per segment (mean across 3 folds)**: `193.59` ms (`scene_1`: `192.83` ms, `scene_2`: `189.26` ms, `scene_3`: `198.69` ms)
- **p95 inference time per segment (mean across 3 folds)**: `207.04` ms (`scene_1`: `206.30` ms, `scene_2`: `203.01` ms, `scene_3`: `211.82` ms)

## 5. Tuned Settings & Reasoning

Source file: `outputs/results/crowd_tuning_suggestion.yaml` (`144` grid combinations per fold).

| Parameter | Provisional Default (`configs/default.yaml`) | `scene_1` Fold Best | `scene_2` Fold Best | `scene_3` Fold Best | Suggested Median | Notes / Reasoning |
|---|---:|---:|---:|---:|---:|---|
| `eval_threshold` | `0.5` | `0.4` | `0.4` | `0.4` | `0.4` | Lowered from `0.5` because sparse UMN crowds yield sub-`0.5` sigmoid logits |
| `score_bias` | `-3.0` | `-2.5` | `-2.5` | `-2.5` | `-2.5` | Raised to shift baseline logit up; all 3 folds agreed identically |
| `w_rise` | `0.7` | `0.8` | `0.8` | `0.8` | `0.8` | Upweights z-score speed surge over calm baseline |
| `w_div` | `2.0` | `2.5` | `2.5` | `2.5` | `2.5` | Upweights radial outward expansion |
| `w_ent` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | Retained full directional entropy weight |
| `w_abs` | `2.0` | `2.5` | `2.5` | `2.5` | `2.5` | Upweights absolute speed term |
| `min_speed_px_s` | `5.0` | Fixed | Fixed | Fixed | `5.0` | Kept fixed during fast feature-cache tuning |

- **Why alert-level latency is still a miss even after tuning**: `tune_crowd.py` optimised `eval_threshold = 0.4` and reached the upper edge of its small grid (`score_bias = -2.5`, `w_abs = 2.5`), while `PersistenceAlerter` requires `score >= alerts.threshold (0.6)` for `3` consecutive segments; `abs_speed_ref = 80.0` px/s also remains conservative relative to UMN speeds at `320` px width. Meanwhile, the speed-only baseline (`threshold ~ 10.5–11.7` px/s) achieves `0.780` recall only at the cost of `3210.24` false alarms/hour (`Norm F1 = 0.474`).

## 6. Failure Cases

Top false negatives dumped under `outputs/failures/crowd/` (at `configs/default.yaml`, `dumped_fp=0`, `dumped_fn=4`):

1. **Failure Case 1 (False Negative)**:
   - Image strip: `outputs/failures/crowd/fn_01_umn_s2_q05_seg42_s0.08_c0.86.png` (`score=0.08`, `conf=0.86`)
   - JSON sidecar: `outputs/failures/crowd/fn_01_umn_s2_q05_seg42_s0.08_c0.86.json`
   - Explanation: `TBD`
2. **Failure Case 2 (False Negative)**:
   - Image strip: `outputs/failures/crowd/fn_02_umn_s2_q03_seg30_s0.08_c0.66.png` (`score=0.08`, `conf=0.66`)
   - JSON sidecar: `outputs/failures/crowd/fn_02_umn_s2_q03_seg30_s0.08_c0.66.json`
   - Explanation: `TBD`
3. **Failure Case 3 (False Negative)**:
   - Image strip: `outputs/failures/crowd/fn_03_umn_s2_q05_seg41_s0.09_c0.85.png` (`score=0.09`, `conf=0.85`)
   - JSON sidecar: `outputs/failures/crowd/fn_03_umn_s2_q05_seg41_s0.09_c0.85.json`
   - Explanation: `TBD`
4. **Failure Case 4 (False Negative)**:
   - Image strip: `outputs/failures/crowd/fn_04_umn_s2_q03_seg29_s0.09_c0.69.png` (`score=0.09`, `conf=0.69`)
   - JSON sidecar: `outputs/failures/crowd/fn_04_umn_s2_q03_seg29_s0.09_c0.69.json`
   - Explanation: `TBD`

## 7. Optional Proxy Evaluation: Violent Flows

Source file: `outputs/results/violent_flows_eval.json` (`TBD — run scripts/eval_violent_flows.py` if `data/raw/violent_flows/` is available).

- **Overall Video-Level Abnormal F1**: `TBD`

## 8. Limitations

- **UMN dataset constraints**: UMN is small and staged (11 clips across 3 scenes, fixed camera, sparse staged crowds). Results on UMN may not transfer to real, dense, unstructured public crowds, moving cameras, or outdoor lighting changes.
- **Truncated clip (`umn_s3_q11`)**: `umn_s3_q11`: the panic is truncated by the end of the original recording (about 2 s after onset), giving only 1 abnormal segment.
- **Small `scene_3` abnormal sample size**: The `scene_3` held-out fold has only `9` abnormal segments in total (`4` in `q09`, `4` in `q10`, `1` in `q11`), so its test metrics are noisy.
- **Violent Flows proxy nature**: Violent Flows is low-resolution and captures crowd violence rather than stampede/evacuation events, so it is strictly a proxy test of abnormal crowd motion rather than a direct stampede benchmark.
- **Optical-flow assumptions**: Dense Farneback optical flow reacts to global camera motion, sudden illumination changes, and compression artefacts, which is why human review remains required before taking action.
