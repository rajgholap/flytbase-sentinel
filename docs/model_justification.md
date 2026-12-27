# Model Selection Justification

## Computer Vision: Ultralytics YOLO11n (CPU)
- **Why YOLO11n?** Compact nano architecture suitable for free-tier CPU deployments (Streamlit Community Cloud) with strong latency-to-accuracy balance on standard COCO classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).
- **Lazy Loading & Failure Safety**: Loaded once on demand and cached via `@st.cache_resource`. Missing packages or blocked model weight downloads degrade gracefully with an explicit warning rather than breaking Mode A or fabricating predictions.
- **Explicit Scope Limits**: YOLO11n COCO does not perform reliable face/person identity recognition, vehicle make/model classification, or fire/smoke classification out of the box (smoke/fire emergencies in Mode A are explicitly flagged as simulated).

## Cross-Frame Tracking: ByteTrack
- **Why ByteTrack?** Lightweight, fast association algorithm integrated directly with Ultralytics (`tracker="bytetrack.yaml"`), requiring zero extra neural network weights for appearance Re-ID.
- **Gap Handling**: Paired with a stateful Python `EntityTracker` (`max_gap_seconds=12s`) so short occlusions keep the same active event while extended departures enable repeated-entry detection.
- **Known Limitation**: ByteTrack IDs are session-scoped within one continuous video and do not guarantee cross-video re-identification.

## Agent Orchestration: LangGraph
- Provides explicit typed state (`SentinelState`), deterministic conditional routing (skipping invalid telemetry, missing frames, and external AI calls when built-in mode is active), and clean single-agent modularity without unnecessary multi-agent overhead.

## Optional External Multimodal AI Providers
- **Built-in Python (Default)**: Zero cost, zero latency, zero API key, 100% deterministic.
- **Google Gemini (`google-genai`)**, **OpenAI (`openai`)**, **Anthropic (`anthropic`)**: Interchangeable adapters behind `BaseAIProvider`, strictly guarded by frame sampling, max image dimension (`768px`), max frames/request (`4`), timeouts (`15s`), retry caps, and per-session call limits (`20`).
