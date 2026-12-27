from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import desc, func, select

from database.base import DatabaseManager
from database.models import (
    AlertModel,
    DetectionModel,
    EventModel,
    FrameModel,
    SessionModel,
)


class SentinelRepository:
    """Data access layer isolating all SQL queries behind clean Python methods."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # --- Sessions ---
    def upsert_session(
        self,
        session_id: str,
        session_name: str,
        input_mode: str,
        processing_status: str = "RUNNING",
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        summary: Optional[str] = None,
        metadata_json: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        with self.db.session_scope() as s:
            obj = s.get(SessionModel, session_id)
            if obj is None:
                obj = SessionModel(
                    session_id=session_id,
                    session_name=session_name,
                    input_mode=input_mode,
                    started_at=started_at or datetime.utcnow(),
                    completed_at=completed_at,
                    processing_status=processing_status,
                    summary=summary,
                    metadata_json=metadata_json or {},
                )
                s.add(obj)
            else:
                obj.session_name = session_name
                obj.processing_status = processing_status
                if completed_at is not None:
                    obj.completed_at = completed_at
                if summary is not None:
                    obj.summary = summary
                if metadata_json is not None:
                    obj.metadata_json = metadata_json
            s.flush()
            return self._session_to_dict(obj)

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session_scope() as s:
            stmt = select(SessionModel).order_by(desc(SessionModel.started_at)).limit(limit)
            return [self._session_to_dict(r) for r in s.scalars(stmt).all()]

    def delete_session(self, session_id: str) -> bool:
        with self.db.session_scope() as s:
            obj = s.get(SessionModel, session_id)
            if obj is None:
                return False
            s.delete(obj)
            return True

    def clear_all_data(self) -> int:
        with self.db.session_scope() as s:
            sessions = s.scalars(select(SessionModel)).all()
            count = len(sessions)
            for obj in sessions:
                s.delete(obj)
            return count

    def get_frame_image_paths(self, frame_ids: list[str]) -> dict[str, str]:
        if not frame_ids:
            return {}
        with self.db.session_scope() as s:
            rows = s.execute(
                select(FrameModel.frame_id, FrameModel.image_path).where(
                    FrameModel.frame_id.in_(frame_ids)
                )
            ).all()
            return {fid: path for fid, path in rows if path}

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self.db.session_scope() as s:
            obj = s.get(SessionModel, session_id)
            return self._session_to_dict(obj) if obj else None

    # --- Frames & Detections ---
    def save_frame(self, frame: dict[str, Any]) -> None:
        with self.db.session_scope() as s:
            existing = s.get(FrameModel, frame["frame_id"])
            if existing is None:
                existing = FrameModel(
                    frame_id=frame["frame_id"],
                    session_id=frame["session_id"],
                    timestamp=frame["timestamp"],
                    location=frame.get("location"),
                    latitude=frame.get("latitude"),
                    longitude=frame.get("longitude"),
                    altitude=frame.get("altitude"),
                    description=frame.get("description"),
                    image_path=frame.get("image_path"),
                    input_source=frame.get("input_source", "synthetic"),
                    description_provider=frame.get("description_provider", "builtin"),
                )
                s.add(existing)
            else:
                existing.description = frame.get("description", existing.description)
                existing.image_path = frame.get("image_path", existing.image_path)
                existing.description_provider = frame.get(
                    "description_provider", existing.description_provider
                )

    def save_detections(self, detections: list[dict[str, Any]]) -> None:
        if not detections:
            return
        det_ids = [d["detection_id"] for d in detections]
        with self.db.session_scope() as s:
            existing = {
                row[0]
                for row in s.execute(
                    select(DetectionModel.detection_id).where(
                        DetectionModel.detection_id.in_(det_ids)
                    )
                ).all()
            }
            new_rows = [
                DetectionModel(
                    detection_id=det["detection_id"],
                    frame_id=det["frame_id"],
                    object_type=det["object_type"],
                    tracking_id=det.get("tracking_id"),
                    confidence=float(det.get("confidence", 0.0)),
                    bounding_box=list(det["bounding_box"])
                    if det.get("bounding_box") is not None
                    else None,
                    attributes=det.get("attributes") or {},
                )
                for det in detections
                if det["detection_id"] not in existing
            ]
            if new_rows:
                s.add_all(new_rows)

    def bulk_save_session_bundle(
        self,
        session_data: dict[str, Any],
        frames: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
    ) -> None:
        """Persist an entire session (frames, detections, events, alerts) in ONE atomic transaction.

        Reduces remote Neon PostgreSQL roundtrips from ~40-50 commits/scenario down to 1 commit/scenario.
        """

        def _commit_bundle() -> None:
            with self.db.session_scope() as s:
                sid = session_data["session_id"]
                sess = s.get(SessionModel, sid)
                if sess is None:
                    sess = SessionModel(
                        session_id=sid,
                        session_name=session_data["session_name"],
                        input_mode=session_data["input_mode"],
                        started_at=session_data.get("started_at") or datetime.utcnow(),
                        completed_at=session_data.get("completed_at"),
                        processing_status=session_data.get("processing_status", "COMPLETED"),
                        summary=session_data.get("summary"),
                        metadata_json=session_data.get("metadata_json") or {},
                    )
                    s.add(sess)
                    s.flush()
                else:
                    sess.session_name = session_data["session_name"]
                    sess.processing_status = session_data.get("processing_status", sess.processing_status)
                    if session_data.get("completed_at") is not None:
                        sess.completed_at = session_data["completed_at"]
                    if session_data.get("summary") is not None:
                        sess.summary = session_data["summary"]
                    if session_data.get("metadata_json") is not None:
                        sess.metadata_json = session_data["metadata_json"]

                # Frames
                if frames:
                    f_ids = [f["frame_id"] for f in frames]
                    existing_frames = {
                        obj.frame_id: obj
                        for obj in s.scalars(
                            select(FrameModel).where(FrameModel.frame_id.in_(f_ids))
                        ).all()
                    }
                    new_frames = []
                    for f in frames:
                        obj = existing_frames.get(f["frame_id"])
                        if obj is None:
                            new_frames.append(
                                FrameModel(
                                    frame_id=f["frame_id"],
                                    session_id=f["session_id"],
                                    timestamp=f["timestamp"],
                                    location=f.get("location"),
                                    latitude=f.get("latitude"),
                                    longitude=f.get("longitude"),
                                    altitude=f.get("altitude"),
                                    description=f.get("description"),
                                    image_path=f.get("image_path"),
                                    input_source=f.get("input_source", "synthetic"),
                                    description_provider=f.get("description_provider", "builtin"),
                                )
                            )
                        else:
                            obj.description = f.get("description", obj.description)
                            obj.image_path = f.get("image_path", obj.image_path)
                            obj.description_provider = f.get(
                                "description_provider", obj.description_provider
                            )
                    if new_frames:
                        s.add_all(new_frames)
                        s.flush()

                # Detections
                if detections:
                    d_ids = [d["detection_id"] for d in detections]
                    existing_dets = {
                        row[0]
                        for row in s.execute(
                            select(DetectionModel.detection_id).where(
                                DetectionModel.detection_id.in_(d_ids)
                            )
                        ).all()
                    }
                    new_dets = [
                        DetectionModel(
                            detection_id=d["detection_id"],
                            frame_id=d["frame_id"],
                            object_type=d["object_type"],
                            tracking_id=d.get("tracking_id"),
                            confidence=float(d.get("confidence", 0.0)),
                            bounding_box=list(d["bounding_box"])
                            if d.get("bounding_box") is not None
                            else None,
                            attributes=d.get("attributes") or {},
                        )
                        for d in detections
                        if d["detection_id"] not in existing_dets
                    ]
                    if new_dets:
                        s.add_all(new_dets)

                # Events
                if events:
                    e_ids = [e["event_id"] for e in events]
                    existing_events = {
                        obj.event_id: obj
                        for obj in s.scalars(
                            select(EventModel).where(EventModel.event_id.in_(e_ids))
                        ).all()
                    }
                    new_events = []
                    for e in events:
                        obj = existing_events.get(e["event_id"])
                        if obj is None:
                            new_events.append(
                                EventModel(
                                    event_id=e["event_id"],
                                    session_id=e["session_id"],
                                    event_type=e["event_type"],
                                    tracking_id=e.get("tracking_id"),
                                    first_seen=e["first_seen"],
                                    last_seen=e["last_seen"],
                                    duration=float(e.get("duration", 0.0)),
                                    location=e.get("location"),
                                    description=e.get("description"),
                                    severity=e.get("severity", "NONE"),
                                    evidence_frame_ids=list(e.get("evidence_frame_ids") or []),
                                    status=e.get("status", "DETECTED"),
                                )
                            )
                        else:
                            obj.event_type = e.get("event_type", obj.event_type)
                            obj.last_seen = e.get("last_seen", obj.last_seen)
                            obj.duration = float(e.get("duration", obj.duration))
                            obj.location = e.get("location", obj.location)
                            obj.description = e.get("description", obj.description)
                            obj.severity = e.get("severity", obj.severity)
                            obj.evidence_frame_ids = list(e.get("evidence_frame_ids") or [])
                            obj.status = e.get("status", obj.status)
                    if new_events:
                        s.add_all(new_events)
                        s.flush()

                # Alerts
                if alerts:
                    a_ids = [a["alert_id"] for a in alerts]
                    existing_alerts = {
                        row[0]
                        for row in s.execute(
                            select(AlertModel.alert_id).where(AlertModel.alert_id.in_(a_ids))
                        ).all()
                    }
                    new_alerts = [
                        AlertModel(
                            alert_id=a["alert_id"],
                            event_id=a["event_id"],
                            severity=a["severity"],
                            rule_name=a["rule_name"],
                            alert_message=a["alert_message"],
                            timestamp=a["timestamp"],
                            location=a.get("location"),
                            tracking_id=a.get("tracking_id"),
                            supporting_frame_ids=list(a.get("supporting_frame_ids") or []),
                            confidence=a.get("confidence"),
                            status=a.get("status", "OPEN"),
                            acknowledged_at=a.get("acknowledged_at"),
                        )
                        for a in alerts
                        if a["alert_id"] not in existing_alerts
                    ]
                    if new_alerts:
                        s.add_all(new_alerts)

        self.db._execute_with_retry(_commit_bundle)

    # --- Events ---
    def upsert_event(self, evt: dict[str, Any]) -> None:
        with self.db.session_scope() as s:
            obj = s.get(EventModel, evt["event_id"])
            if obj is None:
                obj = EventModel(
                    event_id=evt["event_id"],
                    session_id=evt["session_id"],
                    event_type=evt["event_type"],
                    tracking_id=evt.get("tracking_id"),
                    first_seen=evt["first_seen"],
                    last_seen=evt["last_seen"],
                    duration=float(evt.get("duration", 0.0)),
                    location=evt.get("location"),
                    description=evt.get("description"),
                    severity=evt.get("severity", "NONE"),
                    evidence_frame_ids=list(evt.get("evidence_frame_ids") or []),
                    status=evt.get("status", "DETECTED"),
                )
                s.add(obj)
            else:
                obj.event_type = evt.get("event_type", obj.event_type)
                obj.last_seen = evt.get("last_seen", obj.last_seen)
                obj.duration = float(evt.get("duration", obj.duration))
                obj.location = evt.get("location", obj.location)
                obj.description = evt.get("description", obj.description)
                obj.severity = evt.get("severity", obj.severity)
                obj.evidence_frame_ids = list(evt.get("evidence_frame_ids") or [])
                obj.status = evt.get("status", obj.status)

    # --- Alerts ---
    def save_alert(self, alert: dict[str, Any]) -> bool:
        with self.db.session_scope() as s:
            if s.get(AlertModel, alert["alert_id"]) is not None:
                return False
            s.add(
                AlertModel(
                    alert_id=alert["alert_id"],
                    event_id=alert["event_id"],
                    severity=alert["severity"],
                    rule_name=alert["rule_name"],
                    alert_message=alert["alert_message"],
                    timestamp=alert["timestamp"],
                    location=alert.get("location"),
                    tracking_id=alert.get("tracking_id"),
                    supporting_frame_ids=list(alert.get("supporting_frame_ids") or []),
                    confidence=alert.get("confidence"),
                    status=alert.get("status", "OPEN"),
                    acknowledged_at=alert.get("acknowledged_at"),
                )
            )
            return True

    def acknowledge_alert(self, alert_id: str) -> bool:
        with self.db.session_scope() as s:
            obj = s.get(AlertModel, alert_id)
            if obj is None:
                return False
            obj.status = "ACKNOWLEDGED"
            obj.acknowledged_at = datetime.utcnow()
            return True

    # --- Indexed Queries ---
    def search_frames(
        self,
        session_id: Optional[str] = None,
        location: Optional[str] = None,
        object_type: Optional[str] = None,
        tracking_id: Optional[str] = None,
        input_source: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        with self.db.session_scope() as s:
            stmt = select(FrameModel)
            if session_id:
                stmt = stmt.where(FrameModel.session_id == session_id)
            if location:
                stmt = stmt.where(FrameModel.location == location)
            if input_source:
                stmt = stmt.where(FrameModel.input_source == input_source)
            if start_time:
                stmt = stmt.where(FrameModel.timestamp >= start_time)
            if end_time:
                stmt = stmt.where(FrameModel.timestamp <= end_time)
            if object_type or tracking_id:
                stmt = stmt.join(DetectionModel, DetectionModel.frame_id == FrameModel.frame_id)
                if object_type:
                    stmt = stmt.where(DetectionModel.object_type == object_type)
                if tracking_id:
                    stmt = stmt.where(DetectionModel.tracking_id == tracking_id)
                stmt = stmt.distinct()
            stmt = stmt.order_by(desc(FrameModel.timestamp)).limit(limit)
            frames = s.scalars(stmt).all()
            results = []
            for f in frames:
                dets = [
                    {
                        "detection_id": d.detection_id,
                        "object_type": d.object_type,
                        "tracking_id": d.tracking_id,
                        "confidence": d.confidence,
                        "bounding_box": d.bounding_box,
                        "attributes": d.attributes or {},
                    }
                    for d in f.detections
                ]
                results.append(
                    {
                        "frame_id": f.frame_id,
                        "session_id": f.session_id,
                        "timestamp": f.timestamp,
                        "location": f.location,
                        "latitude": f.latitude,
                        "longitude": f.longitude,
                        "altitude": f.altitude,
                        "description": f.description,
                        "image_path": f.image_path,
                        "input_source": f.input_source,
                        "description_provider": f.description_provider,
                        "detections": dets,
                    }
                )
            return results

    def list_events(
        self,
        session_id: Optional[str] = None,
        event_type: Optional[str] = None,
        location: Optional[str] = None,
        severity: Optional[str] = None,
        tracking_id: Optional[str] = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        with self.db.session_scope() as s:
            stmt = select(EventModel)
            if session_id:
                stmt = stmt.where(EventModel.session_id == session_id)
            if event_type:
                stmt = stmt.where(EventModel.event_type == event_type)
            if location:
                stmt = stmt.where(EventModel.location == location)
            if severity:
                stmt = stmt.where(EventModel.severity == severity)
            if tracking_id:
                stmt = stmt.where(EventModel.tracking_id == tracking_id)
            stmt = stmt.order_by(desc(EventModel.first_seen)).limit(limit)
            return [
                {
                    "event_id": e.event_id,
                    "session_id": e.session_id,
                    "event_type": e.event_type,
                    "tracking_id": e.tracking_id,
                    "first_seen": e.first_seen,
                    "last_seen": e.last_seen,
                    "duration": e.duration,
                    "location": e.location,
                    "description": e.description,
                    "severity": e.severity,
                    "evidence_frame_ids": e.evidence_frame_ids or [],
                    "status": e.status,
                }
                for e in s.scalars(stmt).all()
            ]

    def list_alerts(
        self,
        session_id: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        rule_name: Optional[str] = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        with self.db.session_scope() as s:
            stmt = select(AlertModel)
            if session_id:
                stmt = stmt.join(EventModel, EventModel.event_id == AlertModel.event_id).where(
                    EventModel.session_id == session_id
                )
            if severity:
                stmt = stmt.where(AlertModel.severity == severity)
            if status:
                stmt = stmt.where(AlertModel.status == status)
            if rule_name:
                stmt = stmt.where(AlertModel.rule_name == rule_name)
            stmt = stmt.order_by(desc(AlertModel.timestamp)).limit(limit)
            return [
                {
                    "alert_id": a.alert_id,
                    "event_id": a.event_id,
                    "severity": a.severity,
                    "rule_name": a.rule_name,
                    "alert_message": a.alert_message,
                    "timestamp": a.timestamp,
                    "location": a.location,
                    "tracking_id": a.tracking_id,
                    "supporting_frame_ids": a.supporting_frame_ids or [],
                    "confidence": a.confidence,
                    "status": a.status,
                    "acknowledged_at": a.acknowledged_at,
                }
                for a in s.scalars(stmt).all()
            ]

    def get_detections(self, session_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self.db.session_scope() as s:
            stmt = select(
                DetectionModel.detection_id,
                DetectionModel.frame_id,
                DetectionModel.object_type,
                DetectionModel.tracking_id,
                DetectionModel.confidence,
                FrameModel.timestamp,
                FrameModel.location,
                FrameModel.session_id,
                FrameModel.input_source,
            ).join(FrameModel, FrameModel.frame_id == DetectionModel.frame_id)
            if session_id:
                stmt = stmt.where(FrameModel.session_id == session_id)
            rows = s.execute(stmt).all()
            return [
                {
                    "detection_id": r.detection_id,
                    "frame_id": r.frame_id,
                    "object_type": r.object_type,
                    "tracking_id": r.tracking_id,
                    "confidence": r.confidence,
                    "timestamp": r.timestamp,
                    "location": r.location,
                    "session_id": r.session_id,
                    "input_source": r.input_source,
                }
                for r in rows
            ]

    def get_overview_metrics(self, session_id: Optional[str] = None) -> dict[str, int]:
        with self.db.session_scope() as s:
            f_q = select(func.count(FrameModel.frame_id))
            d_q = select(func.count(DetectionModel.detection_id)).join(
                FrameModel, FrameModel.frame_id == DetectionModel.frame_id
            )
            e_q = select(func.count(EventModel.event_id))
            a_open_q = select(func.count(AlertModel.alert_id)).join(
                EventModel, EventModel.event_id == AlertModel.event_id
            ).where(AlertModel.status == "OPEN")
            a_crit_q = select(func.count(AlertModel.alert_id)).join(
                EventModel, EventModel.event_id == AlertModel.event_id
            ).where(AlertModel.severity == "CRITICAL")

            if session_id:
                f_q = f_q.where(FrameModel.session_id == session_id)
                d_q = d_q.where(FrameModel.session_id == session_id)
                e_q = e_q.where(EventModel.session_id == session_id)
                a_open_q = a_open_q.where(EventModel.session_id == session_id)
                a_crit_q = a_crit_q.where(EventModel.session_id == session_id)

            return {
                "total_frames": int(s.scalar(f_q) or 0),
                "total_detections": int(s.scalar(d_q) or 0),
                "total_events": int(s.scalar(e_q) or 0),
                "active_alerts": int(s.scalar(a_open_q) or 0),
                "critical_alerts": int(s.scalar(a_crit_q) or 0),
            }

    @staticmethod
    def _session_to_dict(obj: SessionModel) -> dict[str, Any]:
        return {
            "session_id": obj.session_id,
            "session_name": obj.session_name,
            "input_mode": obj.input_mode,
            "started_at": obj.started_at,
            "completed_at": obj.completed_at,
            "processing_status": obj.processing_status,
            "summary": obj.summary,
            "metadata_json": obj.metadata_json or {},
        }
