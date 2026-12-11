# Risk-Pattern Detector Evaluation (`harassment_risk`)

> Results below are computed directly by [scripts/run_risk_on_tracks.py](file:///d:/pwskills/project/CV-minor-project/scripts/run_risk_on_tracks.py) using `RiskPatternDetector` (`DetectorOutput.name = "harassment_risk"`, UI label `"Risk-pattern"`) and [configs/default.yaml](file:///d:/pwskills/project/CV-minor-project/configs/default.yaml) (`harassment_risk:` section).

No public benchmark for harassment-risk patterns exists in our data; results are on synthetic scenarios and staged clips (Phase 8). Assault and Abuse clips are used only for qualitative illustration, not as harassment accuracy.

## 1. Synthetic Benchmark Scenarios ([tests/fixtures/make_tracks.py](file:///d:/pwskills/project/CV-minor-project/tests/fixtures/make_tracks.py))

All scenarios use 10 fps contract tracks `{track_id: [(t, x1, y1, x2, y2), ...]}` over a `3.0` s window (`30` steps), with box-height normalisation and moving-average trajectory smoothing (`smooth_window = 3`).

| Scenario | Expected | Actual Score | Confidence | Rules Fired | Involved IDs | Result |
|---|---|---:|---:|---|---|---|
| (a) Two people walking past each other | LOW | `0.000` | `0.983` | `—` | `—` | Pass (LOW) |
| (b) One person rapidly approaching another | HIGH | `0.863` | `0.983` | `rapid_approach` | `1, 2` | Pass (HIGH) |
| (c) Three+ people forming a ring around one | HIGH | `0.950` | `0.983` | `surrounding` | `1, 2, 3, 4, 5` | Pass (HIGH) |
| (d) One person moving away while another follows | HIGH | `0.900` | `0.983` | `retreat_and_follow` | `1, 2` | Pass (HIGH) |
| (e) Single person walking alone | LOW | `0.000` | `0.500` | `—` | `—` | Pass (LOW) |
| (f) No tracks present | LOW | `0.000` | `0.000` | `—` | `—` | Pass (LOW, zero conf) |
| (g) Four people walking together (false-alarm guard) | LOW | `0.000` | `0.983` | `—` | `—` | Pass (LOW) |

## 2. Rule & Calibration Summary

- **Rule 1 (`rapid_approach`)**: evaluates relative closing speed normalised by pair mean box height (`>= 0.35 H/s`) AND small final separation (`<= 1.35 H`). Parallel passing trajectories separate at the end (`d_final` large), keeping Rule 1 at `0.000`.
- **Rule 2 (`surrounding`)**: requires `>= 3` neighbours within `1.85 H` radius with angular span exceeding `195.0°` sustained for `>= 4` frames, rejecting abreast walking groups whose angular coverage stays `<= 180°`.
- **Rule 3 (`retreat_and_follow`)**: requires both retreating and following velocities aligned within `cos >= 0.75` of the pair axis (`>= 0.25 H/s`) for `>= 6` consecutive steps, rejecting side-by-side walking where velocity is orthogonal to lateral spacing.
- **Noisy-OR combination**: `score = 1 - prod(1 - w_i * r_i)` with `w_approach = 0.90`, `w_surrounding = 0.95`, `w_follow = 0.90`.

## 3. Real Video Tracks Status

- Checked `data/processed/tracks/*.json`: **no real exported tracks exist yet** (`detection/person_detector.py` and `tracking/tracker.py` are still unimplemented stubs owned by Role A).
- Once tracked JSONs are exported into `data/processed/tracks/`, re-run `.venv\Scripts\python.exe scripts/run_risk_on_tracks.py` to evaluate real footage without changing detector code.

