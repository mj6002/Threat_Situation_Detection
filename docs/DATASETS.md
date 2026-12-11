# Datasets

Nothing is committed. Download locally under `data/raw/` and record the actual path or shared-drive location below.

| Threat class | Candidate datasets | Notes |
|---|---|---|
| Violence / abuse | RWF-2000, UCF-Crime (relevant classes), Hockey Fight | Public benchmarks with labels |
| Crowd / stampede | ShanghaiTech, UCF-QNRF, Violent Flows | Density and crowd-motion data |
| Harassment-risk | Our own consented staged clips | No public dataset labels harassment |

## Crowd datasets

| Dataset | Notes | Source URL | Host status | Licence / terms | Download size | Date downloaded | Local path | Split used |
|---|---|---|---|---|---|---|---|---|
| UMN | Unusual crowd activity (11 staged clips across 3 scenes; people suddenly start running) | TODO | TODO | TODO | TODO | TODO | `data/raw/umn/` | TODO |
| Violent Flows | Crowd violence clips (low resolution) | TODO | TODO | TODO | TODO | TODO | `data/raw/violent_flows/` | TODO |

### UMN panic onset annotations (`data/labels/umn_events.csv`)

Panic onsets were proposed automatically (person-level evidence, not optical flow) and verified manually per clip using before/at/after thumbnails (`outputs/onset_check/`).

| clip | onset (s) |
|---|---:|
| `umn_s1_q01.avi` | `16.3` |
| `umn_s1_q02.avi` | `22.9` |
| `umn_s2_q03.avi` | `10.4` |
| `umn_s2_q04.avi` | `19.0` |
| `umn_s2_q05.avi` | `16.7` |
| `umn_s2_q06.avi` | `15.5` |
| `umn_s2_q07.avi` | `25.5` |
| `umn_s2_q08.avi` | `15.3` |
| `umn_s3_q09.avi` | `18.5` |
| `umn_s3_q10.avi` | `19.6` |
| `umn_s3_q11.avi` | `24.9` |

## UCF-Crime (Team Drive)

- **Source**: Team Google Drive copy of the official UCF-Crime release (`https://drive.google.com/drive/folders/1bwrKtO3TBWKU49LyjUrPwhiylzleN9e5`), fetched into `data/raw/ucf_crime/<Class>/` via `scripts/fetch_drive_data.py` and indexed in [data/manifests/ucf_crime_manifest.csv](file:///d:/pwskills/project/CV-minor-project/data/manifests/ucf_crime_manifest.csv).
- **Licence / terms**: `TODO: I will fill in the exact terms`
- **Temporal annotations**: Official temporal annotations exist **only for the TEST videos** in the UCF-Crime release; training videos carry video-level labels only. Clip event intervals for local samples should be recorded manually in `data/labels/ucf_events.csv` (see [data/labels/ucf_events.template.csv](file:///d:/pwskills/project/CV-minor-project/data/labels/ucf_events.template.csv) and `scripts/scrub_video.py --manifest`).
- **Scope**:
  - `Fighting`, `Assault`, and `Abuse` = **violence positives**
  - `RoadAccidents` = **out of scope** for violence detection; used only as an out-of-domain / negative-check benchmark for the crowd and risk-pattern detectors

## Normal footage: MISSING

The team Drive folder currently contains anomaly classes only and has **no Normal (non-violent) videos**, which are required to measure false alarms per hour (`FA/hr`) cleanly and to train/calibrate the violence detector. Pick one of the following sources and place clips under `data/raw/normal/`:

1. **UCF-Crime `Normal_Videos`** from the official release (e.g., ask teammate Manan to upload 10–20 normal clips to the shared Drive).
2. **RLVS (Real Life Violence Situations)** `NonViolence` clips (downloaded manually by the user after accepting Kaggle terms).
3. **Our own permitted recordings** of ordinary scenes (corridor / campus walking), filmed only with explicit participant consent.

## Licence checklist (do this before using each dataset)

- [ ] Access conditions and licence read; academic use allowed
- [ ] Download size fits our disk / Colab limits
- [ ] Train / validation / test split decided and written down
- [ ] Scene-aware split, so clips from the same scene never appear in both train and test

## Staged clips

Only people who gave consent, recorded for this project. Never upload or share these publicly, and never commit them.

## Local locations

- (fill in)
