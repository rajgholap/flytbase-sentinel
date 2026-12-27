from __future__ import annotations

import io
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np
from pydantic import BaseModel

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4"}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS


class ExtractedFrame(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    frame_id: str
    frame_index: int
    timestamp: datetime
    offset_seconds: float
    image_bgr: np.ndarray
    width: int
    height: int
    input_source: str = "media"


class MediaValidationError(ValueError):
    pass


def validate_upload_metadata(
    filename: str, size_bytes: int, max_upload_mb: int = 50
) -> str:
    """Validate file extension and size; return normalized lowercase extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise MediaValidationError(
            f"Unsupported file format '{suffix}'. Allowed: JPG, JPEG, PNG, MP4."
        )
    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes <= 0:
        raise MediaValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise MediaValidationError(
            f"File size ({size_bytes / (1024*1024):.1f} MB) exceeds limit ({max_upload_mb} MB)."
        )
    return suffix


def load_image_from_bytes(data: bytes, frame_id: str, start_time: Optional[datetime] = None) -> ExtractedFrame:
    if not data:
        raise MediaValidationError("Image data is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise MediaValidationError("Unable to decode image bytes with OpenCV.")
    h, w = img.shape[:2]
    return ExtractedFrame(
        frame_id=frame_id,
        frame_index=0,
        timestamp=start_time or datetime.utcnow(),
        offset_seconds=0.0,
        image_bgr=img,
        width=w,
        height=h,
        input_source="media",
    )


def iter_video_frames(
    video_path: Path,
    session_id: str,
    sample_fps: float = 1.0,
    max_duration_seconds: int = 120,
    max_frames: int = 120,
    start_time: Optional[datetime] = None,
) -> Generator[ExtractedFrame, None, None]:
    """Stream video frames via OpenCV without loading entire video into RAM."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaValidationError(f"Failed to open video file: {video_path.name}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if native_fps <= 0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / native_fps if total_frames > 0 else 0.0
        if duration > max_duration_seconds * 1.5 and total_frames > 0:
            # Cap extraction cleanly at max_duration_seconds rather than discarding upload
            pass

        sample_fps = max(0.1, min(sample_fps, native_fps))
        stride = max(1, int(round(native_fps / sample_fps)))
        base_ts = start_time or datetime.utcnow()

        frame_idx = 0
        yielded = 0
        while yielded < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            offset_sec = frame_idx / native_fps
            if offset_sec > max_duration_seconds:
                break
            if frame_idx % stride == 0:
                yielded += 1
                h, w = frame.shape[:2]
                yield ExtractedFrame(
                    frame_id=f"{session_id}-F{yielded:03d}",
                    frame_index=frame_idx,
                    timestamp=base_ts + timedelta(seconds=offset_sec),
                    offset_seconds=round(offset_sec, 2),
                    image_bgr=frame,
                    width=w,
                    height=h,
                    input_source="media",
                )
            frame_idx += 1
    finally:
        cap.release()


def save_temp_video(data: bytes, suffix: str = ".mp4") -> Path:
    fd = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="sentinel_")
    with fd:
        fd.write(data)
    return Path(fd.name)


def encode_frame_jpeg(
    image_bgr: np.ndarray, max_dim: int = 800, quality: int = 85
) -> bytes:
    """Resize preserving aspect ratio and encode BGR numpy array to JPEG bytes."""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        image_bgr = cv2.resize(
            image_bgr, (max(1, int(w * scale)), max(1, int(h * scale)))
        )
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG.")
    return buf.tobytes()


def draw_detections_overlay(
    image_bgr: np.ndarray,
    detections: list[dict],
    badge_text: str = "REAL MODEL INFERENCE",
    badge_color: tuple[int, int, int] = (255, 212, 0),
) -> np.ndarray:
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    for det in detections:
        bbox = det.get("bounding_box")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        obj_type = det.get("object_type", "object")
        tid = det.get("tracking_id") or "?"
        conf = float(det.get("confidence", 0.0))
        color = (68, 68, 239) if obj_type == "person" else (255, 212, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{tid} | {obj_type} {conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, 0), (w, 32), (10, 15, 29), -1)
    cv2.putText(
        canvas,
        badge_text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        badge_color,
        1,
        cv2.LINE_AA,
    )
    return canvas


def jpeg_bytes_to_pil_bytes(raw_bytes: bytes, max_dim: int = 768) -> bytes:
    """Ensure image bytes sent to external AI providers obey max dimension limits."""
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=82)
        return out.getvalue()
