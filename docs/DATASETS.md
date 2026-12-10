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

## Licence checklist (do this before using each dataset)

- [ ] Access conditions and licence read; academic use allowed
- [ ] Download size fits our disk / Colab limits
- [ ] Train / validation / test split decided and written down
- [ ] Scene-aware split, so clips from the same scene never appear in both train and test

## Staged clips

Only people who gave consent, recorded for this project. Never upload or share these publicly, and never commit them.

## Local locations

- (fill in)
