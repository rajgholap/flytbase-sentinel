# FlytBase Sentinel — Technical Architecture

## Overview
FlytBase Sentinel is a modular, single-process **Agentic Drone Security Analyst** designed for free-tier cloud deployment (Streamlit Community Cloud + Neon PostgreSQL) with full zero-key offline capability.

## System Diagram

```mermaid
flowchart TD
    SIM["Mode A: Synthetic Dataset (12 Scenarios, 134 Frames)"] --> LG
    MED["Mode B: Uploaded Media (JPG / JPEG / PNG / MP4)"] --> LG
    LG["LangGraph Stateful Agent (13 Nodes)"] --> CV["Vision Pipeline (OpenCV + YOLO11n + ByteTrack)"]
    LG --> EVT["Event Manager (Lifecycle & Consolidation)"]
    LG --> RULE["Deterministic YAML Rule Engine"]
    LG --> ALT["Alert Manager (Cooldowns & Dedup)"]
    LG -. "Bypassed in Built-in Mode" .-> EXT["Optional AI: Gemini | OpenAI | Anthropic"]
    LG --> DB["SQLAlchemy Repository (Neon PostgreSQL / SQLite)"]
    CV --> ST["Media Storage (Temp Local / Optional Supabase)"]
    DB --> UI["Streamlit Dark-Theme Ops Console (9 Modules)"]
```

## LangGraph 13-Node Workflow (`agents/graph.py`)
1. `ingest_input` — normalizes frame metadata and telemetry packet.
2. `validate_telemetry` — geofence, WGS84, altitude, and battery checks; routes invalid telemetry straight to warning persistence.
3. `extract_frames` — skips missing frames with warnings; saves preview JPEG to temp/Supabase storage adapter.
4. `detect_objects` — attaches real YOLO/ByteTrack detections (Mode B) or synthetic observations (Mode A) plus built-in description.
5. `optional_visual_understanding` — **conditionally bypassed** unless external AI is enabled, verified, within call limit, and on a sampled frame interval.
6. `correlate_telemetry` — binds resolved property zone and provenance provider metadata.
7. `update_entity_tracking` — updates cross-frame `EntityTracker` with occlusion gap tolerance and zone entry counts.
8. `detect_events` — consolidates observations into `DETECTED -> TRACKING -> CONFIRMED -> RESOLVED` lifecycle events.
9. `evaluate_security_rules` — runs deterministic YAML rules (`LOITERING`, `AFTER_HOURS_INTRUSION`, `REPEATED_VEHICLE_ENTRY`, `RESTRICTED_ZONE_ACCESS`, `EMERGENCY`, `NORMAL_MOVEMENT`).
10. `generate_alerts` — deduplicates and enforces cooldowns before emitting evidence-backed alerts.
11. `persist_observations` — writes frames, detections, events, and alerts via SQLAlchemy.
12. `update_context` — keeps bounded rolling context window.
13. `generate_session_summary` — conditionally executes on session completion.

## Security Boundary
External LLMs **never** decide alert severity, trigger emergencies, or override deterministic thresholds. They are strictly scoped to visual descriptions, event explanations, session summaries, and grounded NL phrasing of database query outputs.

## Scalability Design (1 Drone → 100–1,000 Docked Drones)
| Layer | Prototype (Single Drone) | Scaled Fleet Architecture |
|---|---|---|
| **Ingestion** | Streamlit sequential loop / local upload | Stateless RTSP/WebRTC + MAVLink gateway writing frames/telemetry to Kafka / Redis Streams partitioned by `drone_id` |
| **Inference** | Local CPU YOLO11n (lazy-loaded) | Edge detection on dock/drone NPU or autoscaled GPU worker pool; send only **triggered/sampled keyframes** to optional cloud VLMs |
| **Stateful Tracking** | In-process `SentinelState` per session | Distributed worker per `drone_id` backed by Redis state + LangGraph checkpointer (PostgreSQL) |
| **Rule & Alert Engine** | Deterministic Python + YAML rules | Horizontally scalable event consumer with PostgreSQL advisory locks / dedup keys + async PagerDuty/Slack/SMS dispatch |
| **Storage & Indexing** | Neon PostgreSQL + SQLite fallback + local temp | Time-partitioned PostgreSQL / TimescaleDB + `pgvector` for semantic frame search + S3/Supabase Storage with lifecycle TTL policies |
| **Cost Control** | Default zero-key built-in reasoning; VLM call cap | Cascaded gating: motion/frame-diff → cheap YOLO11n → deterministic rules → optional VLM only on escalated high-severity events |

### Illustrative Fleet Cost Math (100 Docked Drones, 24/7 @ 1 fps)
- **Naive cloud-VLM per frame:** `100 drones × 86,400 s/day = 8,640,000 VLM calls/day` (prohibitive cost & latency).
- **Cascaded edge-first gating (~0.1% escalated):** Edge YOLO11n + deterministic rules handle 100% of routine tracking locally; optional VLM is invoked only on confirmed high/critical events → **`~8,640 calls/day` (~99.9% call reduction)**.
- **Zero-key built-in mode:** `0` external API calls/day at sub-millisecond deterministic evaluation latency.


