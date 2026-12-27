# Deployment Guide — Streamlit Community Cloud + Neon PostgreSQL

> **Status note:** This guide provides the exact verified manual deployment steps. Do not claim deployment is complete until you deploy to Streamlit Community Cloud and test the live public URL.

## 1. Create a Neon PostgreSQL Database
1. Sign up / log in at [https://neon.tech](https://neon.tech).
2. Create a new project (e.g., `flytbase-sentinel`) and database `neondb`.
3. Copy the PostgreSQL connection string (`postgresql://USER:PASSWORD@HOST/neondb?sslmode=require`).
4. Do **not** commit this string to GitHub.

## 2. Push Repository to GitHub
1. Initialize a Git repo inside `flytbase-sentinel/`:
   ```bash
   git init
   git add .
   git commit -m "Initial FlytBase Sentinel release"
   ```
2. Verify `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, `*.db`, `*.pt`, and `uploads/`.
3. Push to a public or private GitHub repository.

## 3. Connect GitHub to Streamlit Community Cloud
1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → select your repository, branch (`main`), and main file path `app.py`.
3. Open **Advanced settings** and verify Python version `3.11` (matches `.python-version`).

## 4. Configure Streamlit Secrets
In the app's **Settings → Secrets** panel (TOML format), add:

```toml
DATABASE_PROVIDER = "neon"
DATABASE_URL = "postgresql://USER:PASSWORD@ep-your-project.region.aws.neon.tech/neondb?sslmode=require"

# Optional external AI keys (NOT required to run)
# GEMINI_API_KEY = "your-key"
# OPENAI_API_KEY = "your-key"
# ANTHROPIC_API_KEY = "your-key"

# Optional persistent media storage
# SUPABASE_URL = "https://your-project.supabase.co"
# SUPABASE_KEY = "your-service-or-anon-key"
# SUPABASE_BUCKET = "sentinel-media"
```

## 5. Deploy & Verify Public Access
1. Click **Deploy**.
2. Wait for dependencies to install and automatic migration `001_initial` to create tables in Neon.
3. Open **Settings → Run Database Health Check** to confirm `Neon PostgreSQL (SSL pooled)` status.
4. Click **Seed All 12 Scenarios** (or run `SCN04` / `SCN06` in **Live Monitoring**), refresh the browser tab, and confirm historical events and alerts persist from Neon.
5. Test an incognito window to verify public access works with zero user-supplied API keys.

## Troubleshooting
- **Neon cold start timeout**: The app retries operational errors automatically with exponential backoff (3 attempts). If the very first request hits a sleeping compute node, refresh once or re-run the health check.
- **YOLO11n download slow/blocked on free CPU tier**: Mode A (Synthetic Simulation), LangGraph, Event Manager, Rule Engine, Alerts, Assistant, and Experiments remain 100% functional.
- **Ephemeral media previews**: Streamlit Community Cloud wipes local `/tmp` on app restart/sleep. Metadata, detections, events, and alerts stay permanently in Neon PostgreSQL; configure Supabase Storage if persistent frame images are required.
- **Resource limits**: Free tier shares ~1 vCPU / ~1 GB RAM, so large MP4 uploads should use `sample_fps=0.5–1.0` and `max_frames<=30`.
