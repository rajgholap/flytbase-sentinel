from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

TARGET_CLASSES: set[str] = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
}


class DetectionOutput(BaseModel):
    detection_id: str
    frame_id: str
    timestamp: datetime
    object_type: str
    tracking_id: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: tuple[float, float, float, float]
    attributes: dict[str, Any] = Field(default_factory=dict)
    source: str = "yolo11n"


class DetectorStatus(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    available: bool
    model_name: str
    device: str = "cpu"
    message: str


class YOLO11Detector:
    """Lazy-loaded Ultralytics YOLO11n CPU detector with ByteTrack support.

    Handles missing packages or model weight download failures gracefully
    without breaking Mode A (synthetic monitoring) or fabricating detections.
    """

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        confidence_threshold: float = 0.35,
        target_classes: set[str] | None = None,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.target_classes = target_classes or TARGET_CLASSES
        self.device = device
        self._model: Any = None
        self._load_error: Optional[str] = None

    def load(self) -> DetectorStatus:
        if self._model is not None:
            return DetectorStatus(
                available=True,
                model_name=self.model_name,
                device=self.device,
                message="YOLO11n model loaded and ready.",
            )
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
            self._load_error = None
            return DetectorStatus(
                available=True,
                model_name=self.model_name,
                device=self.device,
                message="YOLO11n model loaded on CPU.",
            )
        except ImportError:
            self._load_error = (
                "Package 'ultralytics' is not installed in this environment. "
                "Install requirements.txt for real image/video detection; synthetic mode remains operational."
            )
        except Exception as exc:
            self._load_error = (
                f"Failed to load/download '{self.model_name}': {type(exc).__name__}: {exc}. "
                "No fake detections will be generated."
            )
        logger.warning(self._load_error)
        return DetectorStatus(
            available=False,
            model_name=self.model_name,
            device=self.device,
            message=self._load_error,
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._load_error

    def reset_tracker(self) -> None:
        """Clear persisted ByteTrack predictor state before processing a new video."""
        predictor = getattr(self._model, "predictor", None) if self._model is not None else None
        if predictor is not None and hasattr(predictor, "trackers"):
            for trk in getattr(predictor, "trackers", []) or []:
                if hasattr(trk, "reset"):
                    trk.reset()

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        timestamp: datetime,
        use_tracking: bool = False,
        tracker_config: str = "bytetrack.yaml",
    ) -> tuple[list[DetectionOutput], Optional[str]]:
        """Run object detection (or ByteTrack tracking for video). Returns (detections, error)."""
        status = self.load()
        if not status.available:
            return [], status.message

        try:
            if use_tracking:
                results = self._model.track(
                    source=image_bgr,
                    conf=self.confidence_threshold,
                    device=self.device,
                    tracker=tracker_config,
                    persist=True,
                    verbose=False,
                )
            else:
                results = self._model.predict(
                    source=image_bgr,
                    conf=self.confidence_threshold,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            msg = f"YOLO inference error: {type(exc).__name__}: {exc}"
            logger.error(msg)
            return [], msg

        detections: list[DetectionOutput] = []
        if not results:
            return detections, None

        res = results[0]
        names: dict[int, str] = getattr(res, "names", {}) or {}
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return detections, None

        xyxy_list = boxes.xyxy.cpu().numpy().tolist() if hasattr(boxes.xyxy, "cpu") else []
        conf_list = boxes.conf.cpu().numpy().tolist() if hasattr(boxes.conf, "cpu") else []
        cls_list = boxes.cls.cpu().numpy().tolist() if hasattr(boxes.cls, "cpu") else []
        id_list: list[Any] = []
        if getattr(boxes, "id", None) is not None and hasattr(boxes.id, "cpu"):
            id_list = boxes.id.cpu().numpy().tolist()

        for idx, (xyxy, conf, cls_id) in enumerate(zip(xyxy_list, conf_list, cls_list)):
            label = str(names.get(int(cls_id), str(int(cls_id)))).lower()
            if label not in self.target_classes:
                continue
            track_id: Optional[str] = None
            if idx < len(id_list) and id_list[idx] is not None:
                track_id = f"BT-{int(id_list[idx])}"
            elif not use_tracking:
                track_id = f"IMG-{idx + 1}"

            x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy]
            detections.append(
                DetectionOutput(
                    detection_id=f"{frame_id}-D{idx + 1:02d}",
                    frame_id=frame_id,
                    timestamp=timestamp,
                    object_type=label,
                    tracking_id=track_id,
                    confidence=round(float(conf), 3),
                    bounding_box=(x1, y1, x2, y2),
                    attributes={"tracker": "bytetrack" if use_tracking else "single_image"},
                    source="yolo11n",
                )
            )

        return detections, None
