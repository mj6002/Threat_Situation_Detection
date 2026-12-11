# Running the Pipeline & Crowd Evaluation (Windows PowerShell)

Commands below assume you are at the repository root (`CV-minor-project`) in Windows PowerShell.

## 1. Set up the virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -r requirements.txt
```

## 2. Run tests and linter

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check .
```

## 3. Split UMN (`Crowd-Activity-All.avi`) into 11 clips

Place `Crowd-Activity-All.avi` under `data/raw/umn/`, inspect cut thumbnails first if needed, then write the clips:

```powershell
.venv\Scripts\python.exe scripts/split_umn.py --video data/raw/umn/Crowd-Activity-All.avi --mode auto --known-cuts "625,1453,2002,2687,3455,4929,5596"
.venv\Scripts\python.exe scripts/split_umn.py --video data/raw/umn/Crowd-Activity-All.avi --cuts "625,1453,2002,2687,3455,4018,4929,5596,6254,6931" --write --scenes "1,1,2,2,2,2,2,2,3,3,3"
```

## 4. Scrub clips and generate segment labels

Uses sliding windows (`crowd.eval_hop_s: 0.5` s in `configs/default.yaml`; pass `--hop 0` for non-overlapping) and checks `>= 3` abnormal segments per clip (with `crowd.eval_truncated_clips` exceptions).

```powershell
.venv\Scripts\python.exe scripts/scrub_video.py --all
# Annotate abnormal_start_s (and optional abnormal_end_s) in data/labels/umn_events.csv
.venv\Scripts\python.exe scripts/make_segment_labels.py --events data/labels/umn_events.csv --config configs/default.yaml --out outputs/labels/umn_segments.csv
```

## 5. Score the dataset (cache features and predictions)

```powershell
.venv\Scripts\python.exe scripts/score_crowd_dataset.py --events data/labels/umn_events.csv --config configs/default.yaml
```

Note the `<config_hash>` printed in `outputs/scores/crowd_umn_<config_hash>.csv` for the steps below.

## 6. Tune parameters (leave-one-scene-out)

```powershell
.venv\Scripts\python.exe scripts/tune_crowd.py --scores outputs/scores/crowd_umn_<config_hash>.csv --labels outputs/labels/umn_segments.csv --events data/labels/umn_events.csv --config configs/default.yaml --out-yaml outputs/results/crowd_tuning_suggestion.yaml
```

## 7. Evaluate (leave-one-scene-out)

```powershell
.venv\Scripts\python.exe scripts/eval_crowd.py --scores outputs/scores/crowd_umn_<config_hash>.csv --labels outputs/labels/umn_segments.csv --events data/labels/umn_events.csv --config configs/default.yaml --out-json outputs/results/crowd_eval.json
# Optional: evaluate per-fold tuned parameters on held-out scenes
.venv\Scripts\python.exe scripts/eval_crowd.py --scores outputs/scores/crowd_umn_<config_hash>.csv --labels outputs/labels/umn_segments.csv --events data/labels/umn_events.csv --config configs/default.yaml --tuning-yaml outputs/results/crowd_tuning_suggestion.yaml --out-json outputs/results/crowd_eval_tuned.json
```

## 8. Dump top-k failure strips

```powershell
.venv\Scripts\python.exe scripts/dump_crowd_failures.py --scores outputs/scores/crowd_umn_<config_hash>.csv --labels outputs/labels/umn_segments.csv --config configs/default.yaml --k 4
```

## 9. Run `CrowdDetector` standalone on one video

```powershell
.venv\Scripts\python.exe scripts/run_crowd_on_video.py --video data/raw/umn/clips/umn_s1_q01.avi --config configs/default.yaml
```

## 10. Run the crowd-only `ThreatPipeline` demo on one video

```powershell
.venv\Scripts\python.exe scripts/demo_pipeline.py --video data/raw/umn/clips/umn_s1_q01.avi --config configs/default.yaml
# Optional: apply tuned weights in memory without modifying configs/default.yaml
.venv\Scripts\python.exe scripts/demo_pipeline.py --video data/raw/umn/clips/umn_s1_q01.avi --config configs/default.yaml --crowd-override-yaml outputs/results/crowd_tuning_suggestion.yaml
```

## Not yet available

- **Violence detector** (owned by A — `src/threat_detection/detectors/violence.py` stub)
- **Risk-pattern detector** (B6 — `src/threat_detection/detectors/harassment.py` stub)
- **Alert log and Streamlit review dashboard** (B8 — `app/`)
- **Shared pipeline runner** (config-driven builder/CLI entrypoint — pending shared-file issue)