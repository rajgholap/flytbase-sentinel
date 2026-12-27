# Database Schema & Persistence Design

## Dual-Database Architecture
- **Primary hosted database**: Neon PostgreSQL (`DATABASE_PROVIDER=neon`, `DATABASE_URL=...`) with SSL (`sslmode=require`), connection pooling (`pool_size=3`, `max_overflow=5`, `pool_pre_ping=True`, `pool_recycle=300`), and exponential backoff retry for Neon scale-to-zero cold starts.
- **Local fallback**: SQLite (`data/sentinel.db`) configured with `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL`.
- **Migrations**: Forward-only versioned migrations (`database/migrations/v001_initial.py`) tracked in `schema_migrations`. Never drops or recreates existing tables.

## Relational Tables

| Table | Key Columns | Indexes |
|---|---|---|
| `sessions` | `session_id` (PK), `session_name`, `input_mode`, `started_at`, `completed_at`, `processing_status`, `summary`, `metadata_json` | `input_mode`, `started_at` |
| `frames` | `frame_id` (PK), `session_id` (FK), `timestamp`, `location`, `latitude`, `longitude`, `altitude`, `description`, `image_path`, `input_source`, `description_provider` | `session_id`, `timestamp`, `location` |
| `detections` | `detection_id` (PK), `frame_id` (FK), `object_type`, `tracking_id`, `confidence`, `bounding_box` (JSON), `attributes` (JSON) | `frame_id`, `object_type`, `tracking_id` |
| `events` | `event_id` (PK), `session_id` (FK), `event_type`, `tracking_id`, `first_seen`, `last_seen`, `duration`, `location`, `description`, `severity`, `evidence_frame_ids` (JSON), `status` | `session_id`, `event_type`, `tracking_id`, `location`, `first_seen` |
| `alerts` | `alert_id` (PK), `event_id` (FK), `severity`, `rule_name`, `alert_message`, `timestamp`, `location`, `tracking_id`, `supporting_frame_ids` (JSON), `confidence`, `status`, `acknowledged_at` | `event_id`, `severity`, `timestamp`, `status` |
| `schema_migrations` | `version` (PK), `description`, `applied_at` | PK |

## Media Storage Separation
Image binaries are **never** stored in PostgreSQL. By default, temporary preview frames are stored via `LocalTempStorage`. Setting `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_BUCKET` enables `SupabaseStorageAdapter` and stores `supabase://<bucket>/<path>` references in `frames.image_path`.
