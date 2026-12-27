# Testing Report — FlytBase Sentinel

Executed on **Python 3.10.6** with **pytest 9.1.1** (Windows). Zero external API credentials required; external providers and missing `ultralytics` package are mocked.

- **Command:** `python -m pytest -v`
- **Result:** **`39 passed`** (0 failed, 0 skipped, 0 errors)

## Test Suites Executed

| Test File | Tests | Scope Verified |
|---|---:|---|
| `tests/test_simulation.py` | 5 | ≥100 frames (134 generated), 12 scenarios, deterministic IDs, invalid telemetry (`SCN10`), missing frames (`SCN11`), aerial JPEG HUD renderer, **playable WebM/GIF/MP4 video builder** |
| `tests/test_database.py` | 3 | SQLite forward-only migrations & idempotency, CRUD & indexed frame search, alert ack, Neon PostgreSQL SSL URL normalization, local temp storage roundtrip |
| `tests/test_vision.py` | 5 | Upload validation (extension & size), OpenCV image decode & bbox overlay, MP4 streaming extraction with preserved timestamps, missing video handling, graceful `ultralytics` failure (zero fake detections) |
| `tests/test_tracking.py` | 2 | Occlusion gap tolerance keeps single visit, repeated vehicle entry increments visit count |
| `tests/test_events.py` | 10 | Loitering (`>30s`), after-hours intrusion (`CRITICAL`), daytime restricted zone (`HIGH`), emergency (`CRITICAL`), normal pedestrian (0 alerts), repeated vehicle entry (`MEDIUM`), normal vehicle entry+exit regression (0 alerts), emergency with bystander regression (1 hazard alert), **explicit midnight (`00:00`) alert + recommendation**, **explicit truck logged at Garage** |
| `tests/test_alerts.py` | 1 | Supporting frame evidence, event+rule deduplication, cooldown enforcement & post-cooldown re-arm |
| `tests/test_providers.py` | 5 | Built-in zero-key default, missing key checks (Gemini/OpenAI/Anthropic), mocked Gemini invalid key & timeout classification, mocked OpenAI connection switch, session call-limit enforcement |
| `tests/test_graph.py` | 2 | Full 13-node LangGraph execution on `SCN04` (external AI bypassed in built-in mode) + mocked external AI invocation on sampled frame |
| `tests/test_assistant.py` | 6 | Empty DB zero-fabrication grounding, seeded NL queries (incl. `"What objects were in the video?"`, tracking IDs, greetings, open alerts, stats), one-sentence summary helper, ReportLab session PDF incident report generation, Experiments 1–3, **smart 2-tier DB vs. Web Search routing** (mocked DDG + toggle-off fallback) |
