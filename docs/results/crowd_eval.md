# Crowd & Stampede Detector Evaluation

> Status: **Template** — fill in metrics ONLY from outputs actually produced by `scripts/eval_crowd.py`, `scripts/tune_crowd.py`, and `scripts/dump_crowd_failures.py`. Do not enter estimated or uncomputed numbers.

## 1. Setup

- **Primary dataset**: UMN unusual crowd activity — 1 concatenated video (`data/raw/umn/Crowd-Activity-All.avi`, 30 fps) split into 11 sequences across 3 scenes (`scene_1` lawn: 2 clips, `scene_2` indoor: 6 clips, `scene_3` plaza: 3 clips) at visually verified cut frames `625, 1453, 2002, 2687, 3455, 4018, 4929, 5596, 6254, 6931` (`data/raw/umn/clips/umn_s<scene>_q<NN>.avi`).
- **Clip annotations**: `data/labels/umn_events.csv` (template in `data/labels/umn_events.template.csv`).
- **Segment sampling**: `sampling.every_seconds` = `0.5` s, `sampling.frames_per_segment` = `6` (from `configs/default.yaml`, via `threat_detection.io.video.iter_segments`).
- **Segment labelling**: A segment is labelled `abnormal` (`1`) if it overlaps `[abnormal_start_s, abnormal_end_s]` by `>= 0.5` (`crowd.label_min_overlap_fraction`).
- **Evaluation split**: Leave-one-scene-out (LOSO) across the 3 UMN scenes — tune on 2 scenes, test on the 1 held-out scene. Main metrics report held-out test performance only.
- **Baseline**: Threshold on raw mean flow speed (`speed`, px/s) alone, with the threshold chosen on each fold's 2 tuning scenes.
- **Low-confidence policy (`fusion.min_confidence = 0.3`)**: Reported both ways:
  1. Counting low-confidence segments as "no alert" (`0`).
  2. Excluding low-confidence segments (with `excluded_count` reported).

## 2. Main Results (Leave-One-Scene-Out Test)

Source file: `outputs/results/crowd_eval.json` (`TBD — run scripts/eval_crowd.py`).

### 2a. Low-confidence counted as "no alert"

| Model | Fold (Held-out) | Normal P | Normal R | Normal F1 | Abnormal P | Abnormal R | Abnormal F1 | Confusion (TN / FP / FN / TP) |
|---|---|---|---|---|---|---|---|---|
| `CrowdDetector` | `scene_1` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| `CrowdDetector` | `scene_2` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| `CrowdDetector` | `scene_3` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| **`CrowdDetector` (Mean Test)** | **All 3** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **—** |
| Speed-only baseline | `scene_1` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| Speed-only baseline | `scene_2` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| Speed-only baseline | `scene_3` | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD | TBD | TBD |
| **Speed-only baseline (Mean Test)** | **All 3** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **—** |

### 2b. Low-confidence segments excluded (`confidence < fusion.min_confidence`)

| Model | Fold (Held-out) | Excluded / Total | Normal F1 | Abnormal F1 |
|---|---|---|---|---|
| `CrowdDetector` | `scene_1` | TBD — run `scripts/eval_crowd.py` | TBD | TBD |
| `CrowdDetector` | `scene_2` | TBD — run `scripts/eval_crowd.py` | TBD | TBD |
| `CrowdDetector` | `scene_3` | TBD — run `scripts/eval_crowd.py` | TBD | TBD |
| **`CrowdDetector` (Mean Test)** | **All 3** | **TBD** | **TBD** | **TBD** |

## 3. Detection Latency & False Alarms per Hour

Source file: `outputs/results/crowd_eval.json` (`TBD — run scripts/eval_crowd.py`).

| Model | Mean Segment Latency (s) | Segment Misses | Mean Alert Latency (`PersistenceAlerter`, s) | Alert Misses | False Alarms / Hour (Normal) |
|---|---|---|---|---|---|
| `CrowdDetector` (Mean Test) | TBD — run `scripts/eval_crowd.py` | TBD | TBD | TBD | TBD |
| Speed-only baseline (Mean Test) | TBD — run `scripts/eval_crowd.py` | TBD | N/A | N/A | TBD |

## 4. Inference Time

Source file: `outputs/results/crowd_eval.json` (`TBD — run scripts/eval_crowd.py`).

- **Frame size used after resizing (`max_width = 320`)**: `TBD`
- **Mean inference time per segment**: `TBD — run scripts/eval_crowd.py` ms
- **p95 inference time per segment**: `TBD — run scripts/eval_crowd.py` ms

## 5. Tuned Settings & Reasoning

Source file: `outputs/results/crowd_tuning_suggestion.yaml` (`TBD — run scripts/tune_crowd.py`).

| Parameter | Provisional Default (`configs/default.yaml`) | Fold 1 Best | Fold 2 Best | Fold 3 Best | Suggested Median | Notes / Reasoning |
|---|---|---|---|---|---|---|
| `eval_threshold` | `0.5` | TBD | TBD | TBD | TBD | TBD — run `scripts/tune_crowd.py` |
| `score_bias` | `-3.0` | TBD | TBD | TBD | TBD | TBD |
| `w_rise` | `0.7` | TBD | TBD | TBD | TBD | TBD |
| `w_div` | `2.0` | TBD | TBD | TBD | TBD | TBD |
| `w_ent` | `1.0` | TBD | TBD | TBD | TBD | TBD |
| `w_abs` | `2.0` | TBD | TBD | TBD | TBD | TBD |
| `min_speed_px_s` | `5.0` | Fixed | Fixed | Fixed | `5.0` | Kept fixed during fast feature-cache tuning |

## 6. Failure Cases

Run `scripts/dump_crowd_failures.py` to populate image strips and JSON sidecars under `outputs/failures/crowd/`, then fill in observations below:

1. **Failure Case 1 (False Positive — e.g. camera shake / lighting change)**:
   - Image strip: `outputs/failures/crowd/TBD`
   - Sidecar metrics (`score`, `confidence`, features): `TBD`
   - Explanation: `TBD`
2. **Failure Case 2 (False Positive — e.g. dense but calm crowd / single fast foreground person)**:
   - Image strip: `outputs/failures/crowd/TBD`
   - Sidecar metrics: `TBD`
   - Explanation: `TBD`
3. **Failure Case 3 (False Negative — e.g. late onset / low flow contrast / warm-up boundary)**:
   - Image strip: `outputs/failures/crowd/TBD`
   - Sidecar metrics: `TBD`
   - Explanation: `TBD`
4. **Failure Case 4 (False Negative / Edge Case)**:
   - Image strip: `outputs/failures/crowd/TBD`
   - Sidecar metrics: `TBD`
   - Explanation: `TBD`

## 7. Optional Proxy Evaluation: Violent Flows

Source file: `outputs/results/violent_flows_eval.json` (`TBD — run scripts/eval_violent_flows.py` if `data/raw/violent_flows/` is available).

- **Overall Video-Level Abnormal F1**: `TBD`

## 8. Limitations

- **UMN dataset constraints**: UMN is small and staged (11 clips across 3 scenes, fixed camera, sparse staged crowds). Results on UMN may not transfer to real, dense, unstructured public crowds, moving cameras, or outdoor lighting changes.
- **Violent Flows proxy nature**: Violent Flows is low-resolution and captures crowd violence rather than stampede/evacuation events, so it is strictly a proxy test of abnormal crowd motion rather than a direct stampede benchmark.
- **Optical-flow assumptions**: Dense Farneback optical flow reacts to global camera motion, sudden illumination changes, and compression artefacts, which is why human review remains required before taking action.

