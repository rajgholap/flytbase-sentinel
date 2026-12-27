# FlytBase Sentinel — Agentic Drone Security Analyst

A functional, single-process **Agentic Drone Security Monitoring Platform** built with **Streamlit**, **LangGraph**, **OpenCV**, **YOLO11n + ByteTrack**, **SQLAlchemy** (**Neon PostgreSQL** / **SQLite** fallback), and **Plotly**.

Works **100% offline with zero mandatory API keys**. External multimodal AI providers (Google Gemini, OpenAI, Anthropic Claude) are strictly optional enhancements behind a pluggable provider abstraction.

---

## Key Capabilities

- **Dual Operating Modes**
  - **Mode A — Synthetic Simulation:** 12 deterministic scenarios (134 frames) across 6 geofenced property zones (`Main Gate`, `Parking Area`, `Garage`, `Warehouse`, `Restricted Zone`, `Residential Building`), including invalid telemetry, missing frames, occlusion/reappearance, loitering, repeated vehicle entry, after-hours intrusion, and simulated smoke/fire emergency.
  - **Mode B — Real Uploaded Media:** Supports `JPG`, `JPEG`, `PNG`, and `MP4` with streaming OpenCV frame extraction, timestamp preservation, lazy-loaded **YOLO11n (CPU)** detection, and **ByteTrack** session tracking. Never fabricates detections if model weights are unavailable.
- **13-Node Stateful LangGraph Workflow:** Typed `SentinelState` graph with conditional routing for invalid telemetry, missing frames, optional external AI sampling, and session summary generation.
- **Deterministic Security Rule Engine (`config/security_rules.yaml`):** LLMs **never** decide emergency alerts or severity. Python rules enforce thresholds, cooldowns, deduplication, and supporting evidence frames.
- **Dual Persistence + Separated Media Storage:** Neon PostgreSQL primary (SSL pooled, scale-to-zero retries) with automatic local SQLite fallback and forward-only migrations. Temporary local preview storage by default with optional Supabase Storage adapter.
- **Grounded AI Assistant & Experiments:** Natural-language queries strictly grounded in database rows, plus automated Experiments 1–3 against synthetic ground truth.
- **Zero-Key Optional AI Providers:** Built-in Python (default), Google Gemini (`google-genai`), OpenAI (`openai`), and Anthropic (`anthropic`) with session-only API key entry (never persisted to DB or logs) and explicit connection testing.

---

## Quick Start (Local)

```bash
cd flytbase-sentinel
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt
python -m simulation.dataset_generator
python -m pytest -v
streamlit run app.py
```

Open `http://localhost:8501`. No `.env` or API key is required. Click **Seed All 12 Scenarios (134 frames)** in the sidebar or start any scenario in **Live Monitoring**.

---

## Project Structure

```text
flytbase-sentinel/
├── app.py                     # Streamlit entry point & navigation
├── requirements.txt
├── .streamlit/config.toml     # Dark operations console theme
├── config/                    # Pydantic settings & YAML security rules
├── agents/                    # LangGraph 13-node stateful workflow
├── providers/                 # Built-in, Gemini, OpenAI, Anthropic adapters
├── vision/                    # OpenCV streaming processor, YOLO11n, ByteTrack tracker
├── simulation/                # 12 scenarios, 134 frames, telemetry validator, HUD renderer
├── events/                    # Event lifecycle manager, rule engine, alert manager
├── database/                  # SQLAlchemy models, migrations, Neon/SQLite repo
├── storage/                   # LocalTempStorage & optional SupabaseStorageAdapter
├── assistant/                 # Grounded DB query engine & session summarizer
├── evaluation/                # Experiments 1–3 benchmark suite
├── dashboard/                 # 9 dark-theme Streamlit modules
├── tests/                     # 33 Pytest unit & integration tests
└── docs/                      # Architecture, schema, experiments, deploy guide, demo script
```

---

## Verified Benchmark & Test Highlights

- **Automated Tests:** `39 passed` (`python -m pytest -v`, no API keys required).
- **Experiment 1 (Contextual Tracking vs. Frame-by-Frame):** **−79.5%** events (127 → 26) and **−68.4%** alerts (19 → 6) while enabling loitering & repeated-entry detection.
- **Experiment 2 (Consolidation):** 121 raw detections consolidated into 26 lifecycle events (**78.5%** reduction).
- **Experiment 3 (Loitering Threshold):** At `30s`, synthetic ground-truth precision = `1.000`, recall = `1.000`, false alert rate = `0.000` *(synthetic benchmark only — not real-world CV accuracy)*.

---

## Deployment (Streamlit Community Cloud + Neon PostgreSQL)

Full step-by-step setup and troubleshooting instructions are in [docs/deployment_guide.md](docs/deployment_guide.md).

> **Deployment status:** Ready for manual Streamlit Community Cloud + Neon PostgreSQL deployment. Do not commit `.streamlit/secrets.toml`, `.env`, `*.db`, or `*.pt` files.

## Documentation Suite
- [Technical Architecture](docs/architecture.md)
- [Feature Specification](docs/feature_spec.md)
- [Database Schema](docs/database_schema.md)
- [Model Selection Justification](docs/model_justification.md)
- [Experiments Report](docs/experiments.md)
- [Testing Report](docs/testing_report.md)
- [Deployment Guide](docs/deployment_guide.md)
- [Limitations & Roadmap](docs/limitations_roadmap.md)
- [5–8 Min Demo Walkthrough Script](docs/demo_script.md)
