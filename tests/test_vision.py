from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from vision.detector import YOLO11Detector
from vision.video_processor import (
    MediaValidationError,
    draw_detections_overlay,
    encode_frame_jpeg,
    iter_video_frames,
    load_image_from_bytes,
    validate_upload_metadata,
)


def _make_sample_mp4(path, frames: int = 30, fps: int = 10) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(frames):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(img, (20 + i * 8, 120), 18, (0, 212, 255), -1)
        writer.write(img)
    writer.release()


def test_upload_validation():
    assert validate_upload_metadata("drone.MP4", 1024) == ".mp4"
    assert validate_upload_metadata("still.jpeg", 2048) == ".jpeg"
    with pytest.raises(MediaValidationError):
        validate_upload_metadata("malware.exe", 512)
    with pytest.raises(MediaValidationError):
        validate_upload_metadata("huge.mp4", 60 * 1024 * 1024, max_upload_mb=50)


def test_image_loading_and_overlay():
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", raw)
    assert ok
    ef = load_image_from_bytes(buf.tobytes(), "F001")
    assert ef.width == 320 and ef.height == 240
    annotated = draw_detections_overlay(
        ef.image_bgr,
        [{"bounding_box": [10, 10, 80, 90], "object_type": "person", "tracking_id": "BT-1", "confidence": 0.91}],
    )
    jpg = encode_frame_jpeg(annotated)
    assert jpg[:2] == b"\xff\xd8"


def test_video_frame_extraction_preserves_timestamps(tmp_path):
    vid = tmp_path / "sample.mp4"
    _make_sample_mp4(vid, frames=30, fps=10)
    frames = list(iter_video_frames(vid, "VID1", sample_fps=1.0, start_time=datetime(2026, 12, 26, 12, 0, 0)))
    assert len(frames) == 3
    assert frames[0].offset_seconds == 0.0
    assert frames[1].offset_seconds == 1.0
    assert frames[2].offset_seconds == 2.0


def test_missing_video_raises():
    with pytest.raises(FileNotFoundError):
        list(iter_video_frames(MagicMock(exists=lambda: False), "VIDX"))


def test_detector_handles_missing_ultralytics_gracefully():
    det = YOLO11Detector()
    with patch.dict("sys.modules", {"ultralytics": None}):
        preds, err = det.detect_frame(
            np.zeros((100, 100, 3), dtype=np.uint8), "F1", datetime.utcnow()
        )
    assert preds == []
    assert err is not None
    assert "No fake" in err or "not installed" in err
