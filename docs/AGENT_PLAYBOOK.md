# Agent Playbook

Operational guide accompanying `AGENTS.md`. If anything here conflicts with `AGENTS.md`, stop and ask the user.

## Phases & Acceptance Checks

### Phase 0: Repo & Environment Audit
- Inspect existing source files, tests, configs, `UCF_ROOT` (`/content/ucf`), and `FEATURE_DIR` (`/content/drive/MyDrive/threat_project/features`).
- Verify `nvidia-smi`, `df -h /content`, `types.py` contracts, and `PersistenceAlerter`.
- Check B's modules (when present) for cross-validation fold leakage before relying on them.
- **Accept when:** Exact file/data inventory is reported with no assumptions.

### Phase 1: Dataset Audit & Leakage-Free Splits
- Scan `UCF_ROOT` for supported threat folders (`Abuse`, `Assault`, `Fighting`, `RoadAccidents`) and normal folders (`Training_Normal_Videos_Anomaly`, `Testing_Normal_Videos_Anomaly`, `z_Normal_Videos_event`).
- Exclude out-of-scope classes (`Arrest`, `Robbery`, `Shooting`, `Burglary`) from all training splits.
- Keep `Testing_Normal_Videos_Anomaly` isolated in `final_test_normal` (never used for training, tuning, or threshold calibration).
- Build deterministic, video-level stratified CV splits (`data/splits/`), committing IDs only.
- **Accept when:** Zero overlap across folds/splits, `Testing_Normal_Videos_Anomaly` isolated, out-of-scope classes excluded from training, and unit tests pass.

### Phase 2: Window Labels
- Parse UCA / verified event windows for `Abuse`, `Assault`, `Fighting`, and user-verified `RoadAccidents`.
- Store verified windows as IDs + `[start_s, end_s]` intervals only (no raw UCA dumps or videos committed).
- **Accept when:** Verified window intervals align with 3 s feature windows and pass schema validation.

### Phase 3: Cached Video Feature Extraction
- Use `src/threat_detection/features/extract.py` (3 s windows, 3 clips of 16 frames, stride 2, 512-d, L2-normalised `float32`).
- Write `<FEATURE_DIR>/<Folder>/<video>.npy` (`n_windows x 512`, `float32`) and `<FEATURE_DIR>/<Folder>/<video>.json` atomically so runs resume cleanly after disconnects.
- **Stop-and-ask gate:** Run `--scan`, then `--limit 5`, report `seconds per window` + disk/GPU status, and wait for explicit approval before full extraction.
- **Accept when:** All split videos have valid `.npy` + `.json` pairs with L2 norms near 1.0 and matching window counts.

### Phase 4: MIL Anomaly Scorer
- Train Multiple Instance Learning (MIL) anomaly scorer per CV fold using only that fold's training videos (`Threat` bags vs `Training_Normal_Videos_Anomaly` bags).
- Output uncalibrated ranking scores; calibrate alert thresholds exclusively on validation normals inside each fold.
- **Accept when:** Fold-level ROC-AUC and validation normal score distributions are logged without leakage.

### Phase 5: Threat Classifier, Fusion & Alerts
- Integrate MIL anomaly scorer and threat classifier behind `Detector` (`types.py`), `ThreatPipeline`, and `PersistenceAlerter(threshold, min_consecutive, cooldown_seconds)`.
- **Stop-and-ask gate:** Show diffs before modifying any of B's modules.
- **Accept when:** End-to-end pipeline unit and integration tests pass and per-class CV metrics are reported.

### Phase 6: Frozen Evaluation & Wrap-Up
- **Stop-and-ask gate:** Confirm configuration is frozen before running the single final pass on `Testing_Normal_Videos_Anomaly` and out-of-scope stress tests.
- Report false alarms per hour, per-class precision/recall/F1, and inference timing.
- Export git patches cleanly for the user if working in Colab.

## Standard Phase Report Format
After each phase, report concisely:
1. **Phase & status** (done / blocked / awaiting gate)
2. **Risks / observations** (leakage, missing data, runtime limits)
3. **Artifacts & commands run** (exact paths and observed outputs only)
4. **Next step / gate question** (at most one question)
