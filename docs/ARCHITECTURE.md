# Architecture

## Data flow

1. **Frame sampler** (`io/video.py`): reads a video and groups sampled frames into `Segment`s (about 3 s).
2. **Person detection + tracking** (`detection/`, `tracking/`): fills `segment.tracks` as `{track_id: [(t, x1, y1, x2, y2), ...]}`.
3. **Pose + motion features** (`features/`): fills `segment.poses`.
4. **Detectors** (`detectors/`): each returns a `DetectorOutput`.
   - `violence`: action-recognition model on the frames (or pose sequences).
   - `harassment_risk`: rules on tracks + pose (approach speed, surrounding, one person retreating).
   - `crowd`: density and optical-flow features on raw frames. Independent of tracking, so it can be built first.
5. **Fusion** (`fusion/threat_score.py`): combines outputs. Default `max` mode so one strong detector can raise an alert; `weighted_mean` is available for comparison (ablation).
6. **Temporal persistence** (`alerts/temporal.py`): alert only after N consecutive high scores, then a cooldown.
7. **Alert log + dashboard**: SQLite + Streamlit, for human review.

## Contracts

```python
Segment(frames, timestamps, tracks=None, poses=None)
DetectorOutput(name, score, confidence, meta={})   # score and confidence in [0, 1]
Detector.predict(segment) -> DetectorOutput
```

## Design decisions to record here

When you make a decision that the other person needs to know (threshold, model choice, dataset split), add a dated line below.

- (empty)

## Proposed Alert Log Schema (PENDING AGREEMENT WITH A)

Every confirmed or threshold-triggered event written to `outputs/alerts.db` (SQLite, WAL mode) or `outputs/alerts.csv` uses the schema below (`PENDING AGREEMENT WITH A`):

| Column | Type | Notes |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY` | Auto-incremented alert identifier |
| `created_at` | `TEXT` | UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) |
| `source` | `TEXT` | Video path, uploaded clip name, or webcam identifier |
| `segment_start` | `REAL` | Segment start timestamp in seconds |
| `segment_end` | `REAL` | Segment end timestamp in seconds |
| `detector` | `TEXT` | Contract detector key (`"crowd"`, `"harassment_risk"`, `"violence"`) |
| `score` | `REAL` | Detector score in `[0, 1]` |
| `confidence` | `REAL` | Detector confidence in `[0, 1]` |
| `fused_score` | `REAL` | Fused threat score in `[0, 1]` from `pipeline.py` |
| `status` | `TEXT` | One of `new \| confirmed \| false_alarm \| dismissed` |
| `reviewer_note` | `TEXT` | Optional human reviewer note |
