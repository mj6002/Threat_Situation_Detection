# Threat Situation Detection — Review Dashboard

Multipage Streamlit review console for monitoring video feeds, inspecting alerts logged to SQLite/CSV, browsing evaluation reports, and checking pipeline health.

## Launch Command

From the repository root with `.venv` active (Windows PowerShell):

```powershell
.venv\Scripts\activate
streamlit run app.py
```

*(Legacy multipage console remains available at `.venv\Scripts\streamlit.exe run app/dashboard.py`.)*

If port `8501` is busy:

```powershell
streamlit run app.py --server.port 8502
```

Open `http://localhost:8501` in your browser.

## Pages

1. **`1_Monitor`** (`app/pages/1_Monitor.py`):
   - Choose a clip from the UCF-Crime manifest, UMN clips, `data/raw/normal/`, an uploaded video, or a webcam index (gated behind explicit `"I have permission to record this camera"` consent).
   - Optionally toggle calibrated `crowd_v2_model.yaml` weights in memory to compare against `configs/default.yaml`.
   - Displays live annotated frames, active/inactive detector status (`Risk-pattern` for `harassment_risk`), per-detector bar chart, fused-score line chart, red `ALERT` banner, and logs alerts directly to `outputs/alerts.db`.
2. **`2_Alerts`** (`app/pages/2_Alerts.py`):
   - Filter logged alerts by source, detector (`Risk-pattern`, `Crowd`, `Violence`), review status (`new`, `confirmed`, `false_alarm`, `dismissed`), and date range.
   - Review individual alerts with **Confirm**, **False alarm**, **Dismiss** buttons and optional reviewer notes, and export filtered alerts to CSV.
3. **`3_Results`** (`app/pages/3_Results.py`):
   - Renders `docs/results/*.md` evaluation summaries and any saved plots under `outputs/results/`.
   - Failure-case thumbnails from `outputs/failures/` are rendered strictly with Gaussian blur for privacy.
4. **`4_Health`** (`app/pages/4_Health.py`):
   - Executes `scripts/check_all.py` and prints a `PASS` / `WARN` / `FAIL` diagnostics table with remediation hints.

## Privacy & Ethics Note

- Keep all UCF-Crime violence footage and any staged recordings strictly local under `data/`.
- **Never** upload, commit, or show UCF-Crime clips or identifiable failure frames in slides, public repositories, or reports.
- Failure-case thumbnails shown in `3_Results` are blurred automatically; always obtain signed consent before testing live camera feeds or staged clips.

