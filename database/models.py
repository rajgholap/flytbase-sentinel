from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class SchemaMigrationModel(Base):
    __tablename__ = "schema_migrations"

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    applied_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )


class SessionModel(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_name: Mapped[str] = mapped_column(String(255), nullable=False)
    input_mode: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False, index=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="READY"
    )
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    frames: Mapped[list["FrameModel"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    events: Mapped[list["EventModel"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class FrameModel(Base):
    __tablename__ = "frames"

    frame_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    location: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    altitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    input_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="synthetic"
    )
    description_provider: Mapped[str | None] = mapped_column(
        String(64), nullable=True, default="builtin"
    )

    session: Mapped[SessionModel] = relationship(back_populates="frames")
    detections: Mapped[list["DetectionModel"]] = relationship(
        back_populates="frame", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_frames_session_id", "session_id"),
        Index("ix_frames_timestamp", "timestamp"),
        Index("ix_frames_location", "location"),
    )


class DetectionModel(Base):
    __tablename__ = "detections"

    detection_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    frame_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("frames.frame_id", ondelete="CASCADE"), nullable=False
    )
    object_type: Mapped[str] = mapped_column(String(64), nullable=False)
    tracking_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    bounding_box: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    attributes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    frame: Mapped[FrameModel] = relationship(back_populates="detections")

    __table_args__ = (
        Index("ix_detections_frame_id", "frame_id"),
        Index("ix_detections_object_type", "object_type"),
        Index("ix_detections_tracking_id", "tracking_id"),
    )


class EventModel(Base):
    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    tracking_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    last_seen: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    location: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="NONE")
    evidence_frame_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="DETECTED")

    session: Mapped[SessionModel] = relationship(back_populates="events")
    alerts: Mapped[list["AlertModel"]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_events_session_id", "session_id"),
        Index("ix_events_event_type", "event_type"),
        Index("ix_events_tracking_id", "tracking_id"),
        Index("ix_events_location", "location"),
        Index("ix_events_first_seen", "first_seen"),
    )


class AlertModel(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("events.event_id", ondelete="CASCADE"), nullable=False
    )
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    rule_name: Mapped[str] = mapped_column(String(64), nullable=False)
    alert_message: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    location: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tracking_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    supporting_frame_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="OPEN")
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    event: Mapped[EventModel] = relationship(back_populates="alerts")

    __table_args__ = (
        Index("ix_alerts_event_id", "event_id"),
        Index("ix_alerts_severity", "severity"),
        Index("ix_alerts_timestamp", "timestamp"),
        Index("ix_alerts_status", "status"),
    )
