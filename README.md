<div align="center">

# Sentinel Vision 🛡️

### AI-Powered Threat Situation Detection & Safety Intelligence

*Computer Vision Based Detection of Threat Situations for Public and Women's Safety*

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/SQLite-WAL_Mode-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Status](https://img.shields.io/badge/Status-Active_Development-F59E0B?style=for-the-badge)](#team--academic-information)

*A modular video-analysis pipeline and dark-mode review console that flags crowd panics, interaction risk patterns, and violence indicators for **human verification**.*

> **Hero Preview:** Add a screenshot or GIF of the running dashboard at `docs/screenshots/sentinel_hero.png` and link it below:
>
> `![Sentinel Vision Dashboard](docs/screenshots/sentinel_hero.png)`

</div>

---

## 📑 Table of Contents

- [What is Sentinel Vision?](#-what-is-sentinel-vision)
- [Key Features](#-key-features)
- [How It Works](#️-how-it-works)
- [Three Detection Modules](#-three-detection-modules)
- [Dashboard Preview](#️-dashboard-preview)
- [Tech Stack](#️-tech-stack)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Project Evaluation](#-project-evaluation)
- [Future Enhancements](#-future-enhancements)
- [Important Disclaimer](#️-important-disclaimer)
- [Team & Academic Information](#-team--academic-information)
- [Acknowledgements](#-acknowledgements)

---

## 🎯 What is Sentinel Vision?

Public spaces and CCTV monitoring rooms often suffer from operator overload, making it difficult to spot sudden threats such as crowd stampedes, targeted stalking/harassment-risk behaviour, or physical altercations in time. **Sentinel Vision** processes sampled video windows through specialised computer-vision detectors built on a single shared contract (`Segment -> DetectorOutput`) and routes fused, temporally persistent indicators into an interactive review console. Simple motion thresholds alone generate thousands of false alarms per hour; Sentinel Vision pairs multi-feature optical flow, geometric interaction rules, and persistence filtering to keep human reviewers focused on genuine anomalies.

---

## ✨ Key Features

- 🎥 **Video Analysis** *(Implemented)* — Upload local clips (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) or select benchmark samples with OpenCV validation, sliding-window sampling, and live pause/resume/stop controls.
- 👊 **Violence Detection** *(In Development — Role A)* — Interface and config fusion wired (`ViolenceDetector`), awaiting trained action-recognition weights (`models/violence_lr.joblib`) and normal baseline data.
- 🛡️ **Harassment-Risk Indicators** *(Rule Engine Ready — Awaiting Video Tracks)* — Evaluates height-normalised `rapid_approach`, `surrounding`, and `retreat_and_follow` rules via noisy-OR (`harassment_risk` / UI label `Risk-pattern`); verified on synthetic tracks while Role A's YOLOv8/ByteTrack pipeline is completed.
- 👥 **Crowd Risk Analysis** *(Implemented & Evaluated)* — Farneback optical flow + Gaussian divergence + 12-bin directional entropy + temporal motion energy measured against a rolling calm baseline.
- 🚨 **Smart Alert System** *(Implemented)* — Combines detector outputs via `max` or `weighted_mean` confidence-gated fusion (`min_confidence: 0.3`) and `PersistenceAlerter` (`min_consecutive: 3`, `cooldown_seconds: 30`).
- 📊 **Interactive Dashboard** *(Implemented)* — Dark-mode 7-page Streamlit interface (`app.py`) with Plotly charts, module readiness cards, architecture guide, and diagnostic checks (`scripts/check_all.py`).
- 📝 **Alert History** *(Implemented)* — Persists alerts, evidence frames, review statuses (`new`, `confirmed`, `false_alarm`, `dismissed`), and reviewer notes in SQLite (WAL mode) with CSV fallback and export.
- 🔍 **Explainable Results** *(Implemented)* — Displays per-detector `score`, `confidence`, triggered rule IDs, flow-feature telemetry, and captured segment frames on every flagged event.

---

## ⚙️ How It Works

```mermaid
flowchart TD
    A["Video Input (MP4 / AVI / Upload)"] --> B["Frame Sampling (every 0.5s, 6 frames -> Segment)"]
    B --> C["Person Detection (YOLOv8 person class - Role A stub)"]
    C --> D["Object Tracking (ByteTrack IDs -> segment.tracks - Role A stub)"]
    D --> E["Pose & Motion Features (keypoints -> segment.poses - Role A stub)"]
    B --> F3["Crowd & Stampede Module (Optical Flow + Motion Energy)"]
    E --> F1["Violence / Abuse Module (Action Recognition)"]
    E --> F2["Risk-Pattern Module (3 Geometric Rules)"]
    F1 --> G["Threat Score Fusion (Confidence-filtered max / weighted_mean)"]
    F2 --> G
    F3 --> G
    G --> H["Temporal Persistence (threshold >= 0.6 for 3 hits, 30s cooldown)"]
    H --> I["SQLite WAL Alert Store & Sentinel Vision Dashboard"]
```

1. **Frame Sampling** ([`io/video.py`](src/threat_detection/io/video.py), [`crowd_eval_utils.py`](src/threat_detection/detectors/crowd_eval_utils.py)): Samples frames every `0.5` s into `6`-frame `Segment` windows (`0.5` s evaluation hop).
2. **Person Detection, Tracking & Pose** ([`detection/`](src/threat_detection/detection/), [`tracking/`](src/threat_detection/tracking/), [`features/`](src/threat_detection/features/)): Role A modules planned to populate `segment.tracks` (`{track_id: [(t, x1, y1, x2, y2), ...]}`) and `segment.poses`.
3. **Three Detection Modules** ([`detectors/`](src/threat_detection/detectors/)): Each detector implements `Detector.predict(segment) -> DetectorOutput(name, score, confidence, meta)`. Full contract details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
4. **Threat Score Fusion** ([`fusion/threat_score.py`](src/threat_detection/fusion/threat_score.py)): Ignores outputs below `fusion.min_confidence` (`0.3`) and applies weighted `max` (default) or `weighted_mean` fusion.
5. **Temporal Persistence & Alert Store** ([`alerts/temporal.py`](src/threat_detection/alerts/temporal.py), [`app/alert_store.py`](app/alert_store.py)): Requires sustained hits above `alerts.threshold` (`0.6`) before writing alerts to SQLite (`outputs/alerts.db`) for human triage.

---

## 🧠 Three Detection Modules

### 1. 👊 Violence / Abuse Detection (`detectors/violence.py`)
- **Status:** In Development *(Owner A — stub defined, model pending)*
- **Technique:** Video-based spatiotemporal action classification over sampled `Segment` frame sequences. Flags physical strikes or struggles without identifying individuals.

### 2. 🛡️ Harassment-Risk Interaction Detection (`detectors/harassment.py` · UI label: `Risk-pattern`)
- **Status:** Rule Engine Implemented *(verified on synthetic tracks; awaits live/cached tracks from Owner A)*
- **Technique:** Box-height normalised geometric rules (`rapid_approach`, `surrounding` coverage `> 195°`, `retreat_and_follow` over `>= 6` aligned steps) smoothed by a moving average and combined via noisy-OR (`1 - prod(1 - w_i * r_i)`). *Risk indicators never confirm harassment.*

### 3. 👥 Stampede-Prone Crowd Condition Detection (`detectors/crowd.py`)
- **Status:** Implemented & Evaluated *(Owner B)*
- **Technique:** Farneback dense optical flow extracting `speed`, rolling calm-baseline z-score `speed_rise`, positive radial `divergence`, 12-bin Shannon `direction_entropy`, and `motion_energy` / `motion_energy_rise` to detect sudden crowd panic and outward scattering.

---

## 🖥️ Dashboard Preview

To display screenshots on GitHub, run the app locally, save PNG captures into `docs/screenshots/`, and commit those non-sensitive UI captures (`docs/screenshots/`):

| Page | Purpose | Screenshot Placeholder |
|---|---|---|
| **1. Overview** | KPI summary cards, detection timeline, recent runs & readiness | `![Overview Dashboard](docs/screenshots/01_overview.png)` |
| **2. Live Monitoring** | Video upload/samples, real pause/stop controls, live HUD & 9-stage trace | `![Live Monitoring](docs/screenshots/02_live_monitoring.png)` |
| **3. Detection Modules** | Status cards for all 3 detectors & interactive synthetic rule test | `![Detection Modules](docs/screenshots/03_detection_modules.png)` |
| **4. Alert Centre** | Colour-coded risk table, evidence frame viewer & human review actions | `![Alert Centre](docs/screenshots/04_alert_centre.png)` |
| **5. Analytics** | Interactive Plotly charts (alert counts, distributions & UMN metrics) | `![Analytics](docs/screenshots/05_analytics.png)` |

> **Privacy note:** Never capture or commit screenshots containing identifiable UCF-Crime violence clips or private staged participants ([data/README.md](data/README.md), [app/README.md](app/README.md)).

---

## 🛠️ Tech Stack

| Layer | Technologies Used in Repository |
|---|---|
| **Language & Config** | Python 3.11+, PyYAML (`configs/default.yaml`) |
| **Computer Vision** | OpenCV (`opencv-python`), Dense Farneback Optical Flow, `imageio-ffmpeg` (H.264 export) |
| **Data & ML** | NumPy, Pandas, scikit-learn (Logistic Regression calibration & metrics), Matplotlib |
| **Dashboard & Charts** | Streamlit (`app.py`, custom dark CSS + Lucide SVGs), Plotly (`analytics.py`) |
| **Storage & Tooling** | SQLite3 (WAL mode + parameterised queries), CSV fallback, `pytest`, `ruff`, `gdown` |
| **Planned ML Extras** | PyTorch, torchvision, Ultralytics YOLOv8 + ByteTrack ([`requirements-ml.txt`](requirements-ml.txt), pending Role A integration) |

---

## 🚀 Getting Started

### Windows (PowerShell)

```powershell
git clone https://github.com/mj6002/Threat_Situation_Detection.git
cd Threat_Situation_Detection
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r requirements.txt
pytest -q
ruff check .
streamlit run app.py
```

### Linux / macOS (Bash)

```bash
git clone https://github.com/mj6002/Threat_Situation_Detection.git
cd Threat_Situation_Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -r requirements.txt
pytest -q
ruff check .
streamlit run app.py
```

- Open `http://localhost:8501` in your browser (use `--server.port 8502` if `8501` is busy).
- Optional ML dependencies for Role A tracking/violence work live in [`requirements-ml.txt`](requirements-ml.txt).
- Full dataset fetching, evaluation, and CLI commands are documented in [docs/RUNNING.md](docs/RUNNING.md) and [app/README.md](app/README.md).

---

## 📂 Project Structure

```text
Threat_Situation_Detection/
├── app.py                              # Sentinel Vision Streamlit entrypoint (7 pages)
├── configs/default.yaml                # Sampling, fusion, alert, crowd & risk-pattern config
├── requirements.txt                    # Core runtime deps (OpenCV, Streamlit, Plotly, sklearn)
├── requirements-dev.txt                # Test & tooling deps (pytest, ruff, gdown)
├── requirements-ml.txt                 # Heavy ML deps for upcoming tracking/violence work
├── ui/
│   ├── theme.py                        # Dark enterprise CSS tokens & styling
│   ├── components.py                   # KPI cards, Lucide SVG icons, badges & empty states
│   ├── sidebar.py                      # Branded navigation rail & live pipeline readiness
│   └── pages/                          # overview, live_monitoring, detection_modules,
│                                       # alert_centre, analytics, how_it_works, about
├── services/
│   ├── video_service.py                # OpenCV metadata, upload storage & frame overlays
│   ├── pipeline_service.py             # Real ThreatPipeline integration & stub checks
│   └── alert_service.py                # SQLite WAL alert persistence, evidence & run logs
├── app/
│   ├── alert_store.py                  # Shared SQLiteAlertStore & CSVAlertStore backends
│   ├── runner.py                       # Dynamic detector discovery (no edits to pipeline.py)
│   └── dashboard.py                    # Legacy Streamlit console entrypoint
├── src/threat_detection/
│   ├── types.py                        # Shared Segment & DetectorOutput contract
│   ├── pipeline.py                     # ThreatPipeline wiring
│   ├── io/video.py                     # Frame sampling & segmentation
│   ├── fusion/threat_score.py          # Confidence-gated max / weighted_mean fusion
│   ├── alerts/temporal.py              # PersistenceAlerter (streak + cooldown)
│   ├── detection/, tracking/, features/# Person detection, tracking, pose (Role A stubs)
│   ├── detectors/                      # crowd.py, crowd_eval_utils.py, harassment.py, violence.py
│   └── evaluation/metrics.py           # False alarms per hour metric
├── scripts/                            # CLI tools: check_all.py, run_demo_video.py, eval_crowd*.py,
│                                       # fetch_drive_data.py, run_risk_on_tracks.py, scrub_video.py
├── tests/                              # 71 automated pytest unit & UI integration tests
├── data/                               # Local videos (gitignored), manifests & label templates
└── docs/                               # Architecture, datasets, running guide & eval reports
```

---

## 📊 Project Evaluation

Only computed results stored in [docs/results/crowd_eval.md](docs/results/crowd_eval.md) and [docs/results/risk_pattern_eval.md](docs/results/risk_pattern_eval.md) are reported below.

### Crowd Detector — UMN 3-Scene Leave-One-Scene-Out (466 sliding-window segments, 11 clips)

| Model | Abnormal Precision | Abnormal Recall | Abnormal F1 | False Alarms / Hr | Mean Seg Latency | Inference Time (ms) |
|---|---:|---:|---:|---:|---|---:|
| `CrowdDetector` (`provisional`, `th=0.5`) | `0.000` | `0.000` | `0.000` | `0.00` | `miss` (`11/11`) | `193.59` mean (`207.04` p95) |
| `CrowdDetector` (`grid_tuned`, `th=0.4`) | `0.476` | `0.178` | `0.242` | `26.37` | `1.70 s` (`8` misses) | — |
| `CrowdDetector` (`lr_calibrated`, v2) | `0.142` | `0.383` | `0.109` | `2226.71` | `1.30 s` | — |
| `Speed-only baseline` | `0.222` | `0.780` | `0.333` | `3210.24` | `0.35 s` (`0` misses) | — |

- **Key finding:** Grid-tuned `CrowdDetector` cuts normal-scene false alarms by **~122x** vs. raw optical-flow speed thresholding (`26.37` vs `3210.24` FA/hr), though sparse 0.5 s sampling reduces Farneback panic displacement (`mean panic_ratio = 0.464`), leaving cross-scene recall low. `configs/default.yaml` keeps provisional defaults until fusion tuning; full ablation & limitations live in [docs/results/crowd_eval.md](docs/results/crowd_eval.md).

### Risk-Pattern & Violence Evaluation Status

- **Risk-pattern (`harassment_risk`):** Evaluated on 7 deterministic synthetic track scenarios ([docs/results/risk_pattern_eval.md](docs/results/risk_pattern_eval.md)) — passing (`0.000`) and group-walking guard (`0.000`) remain low while rapid approach (`0.863`), surrounding (`0.950`), and retreat-and-follow (`0.900`) trigger reliably. Real-video benchmark awaits Role A's tracking output and consented staged clips.
- **Violence detector (`violence`):** Evaluation in progress (Role A module stub awaiting training + non-violent baseline videos).

---

## 🔮 Future Enhancements

- **[Completed]** End-to-end dark Streamlit review console, SQLite WAL alert store, H.264 annotated demo export, and UMN LOSO evaluation pipeline.
- **[Planned]** **Real-time camera integration** — Multi-source RTSP/webcam streaming once live detection latency is profiled.
- **[Planned]** **Improved detection accuracy** — Complete Role A's `ViolenceDetector` training with balanced violent and normal footage.
- **[Planned]** **Better crowd movement analysis** — Short-window dense sub-frame bursts inside 0.5 s hops to prevent Farneback displacement loss.
- **[Planned]** **Enhanced visual evidence** — Automated Role A person bounding-box, ByteTrack ID, and pose skeleton overlays (`services/video_service.py` hooks already prepared).
- **[Planned]** **Advanced alert management & model optimisation** — Multi-detector fusion tuning across combined UMN, UCF-Crime, normal, and consented staged clips (`Phase 6`).

---

## ⚠️ Important Disclaimer

- This system is an **AI-assisted alerting tool** designed strictly to assist human reviewers.
- It performs **no facial recognition** and **no personal identity recognition**.
- **Harassment-risk indicators do not confirm harassment** has occurred; they only highlight geometric motion patterns for inspection.
- Every generated alert **requires human verification** within its broader situational context.
- Sentinel Vision **makes no automatic enforcement decisions**.

---

## 👨‍💻 Team & Academic Information

- **Project Title:** Computer Vision Based Detection of Threat Situations for Public and Women's Safety
- **Project Type:** Final-Year Minor Project
- **Institution:** MBM University, Jodhpur
- **Team Members:**
  - **Manan Jain** *(Role A)* — Person detection, tracking, pose/motion features, violence detector, evaluation harness
  - **Team Member** *(Role B)* — Crowd/stampede detector, risk-pattern interaction rules, SQLite alert store, Sentinel Vision dashboard, fusion tuning support

| Module | Owner | Status |
|---|---|---|
| Fusion, temporal alerts, pipeline wiring | Shared | Baseline done & tested |
| Frame sampling (`io/video.py`) | A | Done |
| Person detection, tracking, pose | A | Planned / In Development |
| Violence detector | A | Planned / In Development |
| Crowd / stampede detector | B | Implemented & evaluated (UMN) |
| Risk-pattern module (`harassment.py`) | B | Rule engine implemented (synthetic tested) |
| Sentinel Vision dashboard + SQLite store | B | Implemented & tested (`71` tests passing) |

Developer workflow, branch ownership, and GitHub setup: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/TASKS.md](docs/TASKS.md) · [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md)

---

## ⭐ Acknowledgements

Built with open-source computer vision, analytics, and interface tools including **OpenCV**, **Streamlit**, **Plotly**, **scikit-learn**, **NumPy**, **Pandas**, **PyYAML**, **Matplotlib**, **FFmpeg (`imageio-ffmpeg`)**, **pytest**, and **Ruff**, alongside public academic video safety resources from **UMN Unusual Crowd Activity** and **UCF-Crime** benchmarks.
