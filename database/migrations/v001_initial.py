from __future__ import annotations

from sqlalchemy.engine import Engine

from database.models import Base

VERSION = "001_initial"
DESCRIPTION = "Create sessions, frames, detections, events, alerts tables and indexes."


def upgrade(engine: Engine) -> None:
    """Create missing tables and indexes idempotently without dropping existing data."""
    Base.metadata.create_all(bind=engine, checkfirst=True)
