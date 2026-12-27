# Limitations & Future Roadmap

## Current Prototype Limitations
1. **Free-tier compute & ephemeral media**: Streamlit Community Cloud uses shared CPU/RAM; local temporary preview JPEGs do not persist across container restarts unless Supabase Storage is configured.
2. **YOLO11n scope**: Pretrained COCO weights detect `person`, `car`, `truck`, `bus`, `motorcycle`, and `bicycle`. They do not perform facial recognition, license plate OCR, vehicle make/model identification, or real fire/smoke detection.
3. **Synthetic benchmarks vs. real-world accuracy**: Experiments 1–3 measure deterministic agent/tracking/rule behavior against synthetic ground truth (12 scenarios, 134 frames) and must not be interpreted as real-world field detection accuracy.
4. **Session-scoped tracking**: ByteTrack tracks objects across consecutive frames within a single video upload; it does not re-identify the same person or vehicle across separate videos or camera angles.
5. **Simulated emergencies**: Smoke/fire alerts in Scenario 7 rely on explicit simulation flags rather than a trained hazard classifier.
6. **External AI optionality**: Multi-provider LLM comparison (Experiment 4) was skipped in this offline build because no live external API credentials were supplied.

## Future Roadmap
- **Dedicated hazard/fire model**: Fine-tuned lightweight smoke/fire/PPE detector alongside YOLO11n.
- **RTSP / MAVLink live telemetry ingestion**: Connect real drone video streams (WebRTC/RTSP) and MAVSDK telemetry.
- **Polygon geofencing & dynamic flight paths**: Interactive map editor with arbitrary Shapely polygons instead of rectangular bounds.
- **Persistent vector + relational hybrid memory**: Semantic search across event logs via `pgvector` inside Neon PostgreSQL.
- **Role-based authentication & incident dispatch**: Operator SSO, webhook notifications (Slack/PagerDuty/Email), and audit trails.
- **Cross-camera appearance Re-ID**: Optional lightweight OSNet embeddings for multi-drone handoff when GPU resources are available.
