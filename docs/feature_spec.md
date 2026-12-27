# Feature Specification — FlytBase Sentinel

| Module | Capabilities | Zero-Key Support |
|---|---|---|
| **Mode A: Synthetic Simulation** | 12 deterministic scenarios (134 frames), 6 property zones, stylized tactical HUD renders, ground-truth events, invalid telemetry & missing-frame cases | Yes |
| **Mode B: Real Uploaded Media** | JPG, JPEG, PNG, MP4 upload validation, streaming OpenCV frame extraction, timestamp preservation, lazy YOLO11n CPU inference, ByteTrack tracking | Yes (graceful fallback if `ultralytics` weights unavailable) |
| **Overview Dashboard** | KPIs (frames, detections, events, active/critical alerts), event trend, severity donut, zone & object charts | Yes |
| **Live Monitoring** | Start, Pause, Resume, Reset, scenario selector, speed control, sequential frame-by-frame LangGraph execution | Yes |
| **Event Timeline** | Plotly Gantt timeline, filterable table, expandable evidence frame IDs | Yes |
| **Security Alerts** | Severity badges, deterministic rule reason, supporting frames, confidence/uncertainty, persisted Acknowledge action | Yes |
| **Frame Explorer** | Indexed DB search by timestamp, object type, location, tracking ID, session, input source | Yes |
| **AI Assistant** | Natural-language queries strictly grounded in database records with expandable raw evidence | Yes |
| **Session Summary** | Grounded narrative + key metrics + Markdown & JSON downloads | Yes |
| **Experiments** | Automated Exps 1–3 on synthetic ground truth with Plotly visualizations | Yes |
| **Settings** | Optional AI Provider selection (Built-in, Gemini, OpenAI, Anthropic), Test Connection, session-only keys, rule threshold slider, DB health check | Yes |
