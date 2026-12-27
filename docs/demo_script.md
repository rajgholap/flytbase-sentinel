# FlytBase Sentinel — 5-to-8 Minute Demo Walkthrough Script (80% Demo / 20% Process)

> Record this screen-sharing walkthrough in **your own voice**. Per the FlytBase assignment brief:
> **~80% Demo** (processing, context, alerts, recommendations, summaries, scale) + **~20% Process** (first prompt, how you broke down the problem, IDE/terminal, AI tools & corrections).
> Target runtime: **~6.5 – 7.0 minutes**.

---

## PART A — DEMO (~80% | 0:00 – 5:30)

### 0:00 – 0:45 | Problem & Architecture Value
- **Screen:** `Overview` tab (seeded: 134 frames, 121 detections, 26 events, 6 active alerts, 2 critical).
- **Talk track:**
  - Introduce **FlytBase Sentinel**, an Agentic Drone Security Analyst watching a fixed property from a docked drone.
  - Explain why frame-by-frame detectors fail (alert spam + zero temporal memory) and how stateful LangGraph orchestration solves it with zero mandatory paid APIs and deterministic security rules.

### 0:45 – 2:15 | Live Monitoring (Mode A + Mode B)
- **Screen:** `Live Monitoring` → select `SCN04 — Person Loitering Near Main Gate` → click **▶ Start**.
- **Talk track:**
  - Highlight the explicit `SYNTHETIC SIMULATION` HUD badge (never disguising simulation as real video).
  - Show sequential processing: live telemetry validation, detections, active event duration crossing 30s, firing **one** `HIGH | LOITERING` alert with an **actionable operator recommendation**.
  - Briefly toggle to **Mode B: Actual Uploaded Media** to show real `JPG`/`JPEG`/`PNG`/`MP4` streaming OpenCV + YOLO11n (CPU) + ByteTrack support and graceful fallback (zero fake detections).

### 2:15 – 3:45 | Logs, Alerts, Recommendations & Indexed Frame Search
- **Screen:** `Event Timeline` → scroll to **Formatted Activity Log** → `Security Alerts` (click **Acknowledge** on one alert) → `Frame Explorer` (filter `truck` or `Restricted Zone`).
- **Talk track:**
  - Show concise Activity Log entries (`PER-INTR-01 spotted at Restricted Zone, 23:15:10`), evidence frame links, and actionable recommendations on every alert.
  - Confirm **Acknowledge** persists immediately in SQLite/Neon PostgreSQL.

### 3:45 – 4:45 | One-Sentence Summary & Follow-Up Questions
- **Screen:** `Session Summary` → `AI Assistant`.
- **Talk track:**
  - Show the crisp **One-Sentence Summary** (brownie point!) plus JSON/Markdown export.
  - Click `"What objects were in the video?"`, `"Did anyone enter the restricted zone?"`, and `"Show critical alerts."` — expand the raw retrieved DB evidence JSON to prove zero hallucination.

### 4:45 – 5:30 | Experiments, Scalability & Optional AI Providers
- **Screen:** `Experiments` → briefly `Settings`.
- **Talk track:**
  - Show synthetic benchmark results (Exps 1–3): **−79.5% events**, **−68.4% alerts**, `78.5%` detection-to-event consolidation, and loitering threshold precision/recall trade-off. Note honestly that synthetic metrics ≠ real-world CV accuracy.
  - Mention how this scales from 1 drone to 100–1,000 docked drones (edge YOLO filtering → Kafka/Redis stream → stateless LangGraph workers → time-partitioned Postgres/Timescale + object storage TTL → VLM only on escalated events).
  - Show `Settings` (Built-in default, optional Gemini/OpenAI/Anthropic with Test Connection and session-only keys).

---

## PART B — YOUR ENGINEERING PROCESS (~20% | 5:30 – 6:50)

- **Screen:** Show your initial architecture spec/prompt, IDE folder tree (`agents/`, `events/`, `vision/`, `database/`), terminal running `python -m pytest -v` (**39/39 passed**), and the PDF report architecture diagram.
- **Talk track:**
  - Walk through how you structured the problem into 12 phases **before** generating code: approved architecture doc → synthetic ground-truth first → database & migrations → vision → deterministic rule engine → LangGraph → optional providers → dashboard → QA.
  - Share **specific real bugs you caught and corrected**:
    1. `SCN01` normal gate-exit falsely flagged as repeated vehicle entry → fixed `EntityTracker` to ignore `direction="exit"`.
    2. `SCN07` bystander triggered duplicate `EMERGENCY` alert → scoped emergency rule strictly to `hazard` event.
    3. `st.secrets` threw 24 `"No secrets found"` red banners when no `secrets.toml` existed → guarded file lookup.
    4. Cross-session `frame_id` primary-key collision caused empty completion summaries → namespaced `frame_id` by `session_id`.
    5. Live Streamlit Cloud `ImportError: libGL.so.1` from OpenCV/Ultralytics → added `packages.txt` (`libgl1`, `libglib2.0-0`).
    6. Slow Neon PostgreSQL seeding (483 separate commits / ~4 min @ ~500 ms RTT) stopped after `SCN01` → added `_ScenarioStagingRepo` + atomic `bulk_save_session_bundle()` (12 commits / ~7 s DB time, idempotent).
  - Mention honestly which tools were new to you and what you learned while building and validating them (e.g., LangGraph conditional routing, ByteTrack, Neon scale-to-zero pooling).
  - Close with next steps (live RTSP/MAVLink, fine-tuned smoke/fire detector, `pgvector` hybrid memory).
