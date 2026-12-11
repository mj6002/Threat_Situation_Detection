# AGENTS.md: standing instructions for AI agents on this project

Read this file fully. Then read `docs/AGENT_PLAYBOOK.md` before starting any task. The playbook holds the
approach, the phases, the acceptance checks and the stop-and-ask gates. If the two files disagree, stop and ask.

## Project
Final-year college minor project: detect four threat situations (abuse, assault, fighting, road accidents)
in surveillance video using the UCF-Crime dataset, and raise alerts for human review. Team of two students:
A (the user you are working with) and B (a friend).
It is an alerting aid: no identity recognition, no automatic enforcement decisions.

Pipeline: audit + splits -> window labels -> cached video features -> anomaly scorer (MIL) -> threat
classifier -> alerts + demo.

## Current state
- B's tasks are reported as finished: UCA parsing and window verification for Abuse, Assault and Fighting,
  the threat classifier, the alert logic and the demo. **Do not assume what exists.** Inspect the repo and
  report what you find before relying on it (playbook, Phase 0).
- A's tasks (yours to complete with the user): the feature extraction run, the audit and splits, the MIL
  anomaly scorer, the integration and evaluation, and wrap-up. Window verification for RoadAccidents is
  the user's own task on their PC.

## Environment (Colab runtime)
- Code: /content/repo (this repo). Videos: /content/ucf (env UCF_ROOT, temporary VM disk).
- Features and results: /content/drive/MyDrive/threat_project/features (env FEATURE_DIR; small .npy/.json
  files, persistent). If UCF_ROOT or FEATURE_DIR are empty in your shell, use these absolute paths.
- Read videos only from UCF_ROOT, never from the Drive mount (slow). Write only small outputs to Drive.
- The runtime can disconnect at any time. Every long job must be resumable and write results as it goes.
  Send long-job logs to Drive with `tee`, for example under /content/drive/MyDrive/threat_project/logs/.
- Do not use keep-alive tricks. Check `nvidia-smi` and `df -h /content` before heavy work.

## Hard rules
1. Never print, log, copy or store tokens or secrets (for example GITHUB_TOKEN).
2. Never delete or overwrite anything outside /content/ucf, /content/repo and FEATURE_DIR. Ask first before
   deleting anything, including files in those folders that you did not create.
3. Never commit videos, .npy features, model weights, UCA files or tokens. Only ids-only split files and our
   verified windows are committed.
4. Do not train on, tune on, or choose thresholds with Testing_Normal_Videos_Anomaly. It is only for the final
   false-alarm test, run once after the configuration is frozen.
5. Leakage rule: anything learned (scorer, classifier, thresholds, top windows) is fitted inside a
   cross-validation fold using only that fold's training videos. Check this in B's code too.
6. Do not train on Arrest, Robbery, Shooting or Burglary videos. They are out-of-scope stress tests.
7. Do not start the full feature extraction without asking. First run `--scan`, then `--limit 5`, report the
   seconds per window, and wait for confirmation.
8. Use the existing, tested `extract.py` for features. Do not rewrite it. Report problems instead of silently
   changing window settings (3 s windows, 3 clips of 16 frames, stride 2, 512-d, L2-normalised).
9. Never report a result you did not run. Do not invent numbers, file names or links. Label estimates.
10. Abuse and assault videos show real harm. Do not display or describe video content beyond what a task
    needs. Refer to videos by id and time range.
11. Do not modify B's modules without showing the user a diff and getting approval. Prefer adding adapters
    or tests over rewriting.

## Git and delivery (the GitHub token is read-only on purpose)
- You cannot push. Work on a local branch `feat/<short-name>` in /content/repo, commit small changes, and
  export them for the user: `git format-patch origin/main --stdout > <patch file>` into
  /content/drive/MyDrive/threat_project/patches/. The user applies and pushes from their PC.
- Before the first commit, ask the user for the git name and email to use (their GitHub-linked email) and set
  them for this repo only, so contributions are credited correctly.
- Never run `git push`, `git reset --hard` or `git clean`. Never touch main.

## Stop-and-ask gates
Stop and wait for the user: before the full extraction, before any deletion, before changing B's modules,
before the final Testing_Normal evaluation, before extending the data (more Training_Normal videos), and
whenever a result looks too good or a test fails and you are unsure why.

## Interfaces to keep stable
- Features: `<FEATURE_DIR>/<Folder>/<video>.npy` (n_windows x 512, float32) and `.json` metadata.
- `types.py`: `Segment`, `DetectorOutput(name, score, confidence, meta)`, `Detector`.
- `PersistenceAlerter(threshold, min_consecutive, cooldown_seconds).update(score, timestamp) -> bool`.
- MIL scores are rankings, not probabilities. Thresholds come from the validation normals.

## Code style
- Python 3.12, ruff with line length 120, tests with pytest.
- Import torch and cv2 inside functions so CI tests stay light; tests that need them use
  `pytest.importorskip`.
- Small, tested changes. Say how to verify each one. Show diffs, do not rewrite whole files.

## Working style
- Short answers. Risks first. Ask at most one question at a time.
- When something fails, show the last lines of the error and the command that caused it.
- After each phase, report in the format given in the playbook.
