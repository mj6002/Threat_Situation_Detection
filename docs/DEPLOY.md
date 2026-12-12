# Hosting Live on Hugging Face Spaces (Free 16 GB RAM)

Hugging Face Spaces' free CPU tier provides **16 GB RAM** (needed for PyTorch + `r3d_18` + OpenCV; 1 GB hosts like Streamlit Community Cloud will OOM on `r3d_18`).

## 1. Upload `ucf_bundle.pt` to Google Drive (keep weights off GitHub)
1. Unzip `threat_outputs.zip` downloaded from Kaggle and upload `models/ucf_bundle.pt` to your Google Drive.
2. Share `ucf_bundle.pt` as **Anyone with the link (Viewer)** and copy its Drive file ID (from `https://drive.google.com/file/d/<FILE_ID>/view`).

## 2. Create the Hugging Face Space
1. Go to `https://huggingface.co/new-space`.
2. Choose **Space SDK: Docker** → **Blank** (hardware: **CPU basic · 16 GB**, free).
3. Push this repo (or connect `mj6002/Threat_Situation_Detection` via GitHub Actions / git remote):
   ```powershell
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<SPACE_NAME>
   git push hf main
   ```
   *(If deploying directly from `feat/ucf-mil-pipeline` before merging to `main`, run `git push hf feat/ucf-mil-pipeline:main`.)*
4. In your Space's **Settings → Variables and secrets**, add a **Variable** (or Secret):
   - Name: `UCF_BUNDLE_GDRIVE_ID`
   - Value: `<FILE_ID>` (or use `UCF_BUNDLE_URL` for any direct HTTPS download link)
5. Wait for the Docker build (~3–5 min). Your live Sentinel Vision URL (`https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<SPACE_NAME>`) will launch with `Violence / Abuse` (`ucf_bundle.pt`), `Crowd / Stampede`, `Alert Centre`, and `Analytics` active.

## Privacy Reminder
Never upload or commit raw UCF-Crime clips or identifiable staged footage to the Space. Test the live app with user-uploaded non-sensitive test clips or consented demo footage only.
