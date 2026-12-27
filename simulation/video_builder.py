from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from simulation.frame_renderer import render_synthetic_frame
from simulation.scenarios import SyntheticFrame


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render_frames_to_gif_bytes(
    pil_frames: list[Image.Image],
    fps: float = 1.5,
    max_width: int = 720,
) -> bytes:
    """Compile PIL frames into a smooth, universally playable looping animated GIF."""
    if not pil_frames:
        return b""
    resized: list[Image.Image] = []
    for im in pil_frames:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            rgb = rgb.resize((max_width, max(1, int(rgb.height * ratio))), Image.LANCZOS)
        resized.append(rgb.convert("P", palette=Image.ADAPTIVE, colors=128))
    duration_ms = max(120, int(round(1000.0 / max(0.2, fps))))
    buf = io.BytesIO()
    resized[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=resized[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return buf.getvalue()


def render_frames_to_video_bytes(
    pil_frames: list[Image.Image],
    fps: float = 1.5,
    codec: str = "VP80",
    suffix: str = ".webm",
) -> Optional[bytes]:
    """Encode PIL frames into a WebM (browser-playable) or MP4 (Mode B upload test) clip."""
    if not pil_frames:
        return None
    first = _pil_to_bgr(pil_frames[0])
    h, w = first.shape[:2]

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="sentinel_clip_")
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        writer = cv2.VideoWriter(
            str(tmp_path), cv2.VideoWriter_fourcc(*codec), max(0.5, fps), (w, h)
        )
        if not writer.isOpened():
            return None
        try:
            for im in pil_frames:
                bgr = _pil_to_bgr(im)
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    bgr = cv2.resize(bgr, (w, h))
                writer.write(bgr)
        finally:
            writer.release()

        data = tmp_path.read_bytes()
        return data if len(data) > 256 else None
    finally:
        tmp_path.unlink(missing_ok=True)


def build_scenario_preview_media(
    frames: list[SyntheticFrame],
    fps: float = 1.5,
) -> dict[str, Optional[bytes]]:
    """Build both browser-playable preview (WebM + GIF fallback) and downloadable MP4."""
    pil_frames = [
        render_synthetic_frame(f, width=640, height=360)
        for f in frames
    ]
    webm_bytes = render_frames_to_video_bytes(pil_frames, fps=fps, codec="VP80", suffix=".webm")
    gif_bytes = render_frames_to_gif_bytes(pil_frames, fps=fps, max_width=640)
    mp4_bytes = render_frames_to_video_bytes(pil_frames, fps=fps, codec="mp4v", suffix=".mp4")
    return {
        "webm": webm_bytes,
        "gif": gif_bytes,
        "mp4": mp4_bytes,
    }


def build_saved_frames_preview_media(
    image_bytes_list: list[bytes],
    fps: float = 1.5,
) -> dict[str, Optional[bytes]]:
    """Compile saved JPEG preview frames from DB/storage into playable WebM + GIF + MP4."""
    pil_frames: list[Image.Image] = []
    for raw in image_bytes_list:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                pil_frames.append(im.convert("RGB").resize((640, 360)))
        except Exception:
            continue
    if not pil_frames:
        return {"webm": None, "gif": None, "mp4": None}
    return {
        "webm": render_frames_to_video_bytes(pil_frames, fps=fps, codec="VP80", suffix=".webm"),
        "gif": render_frames_to_gif_bytes(pil_frames, fps=fps, max_width=640),
        "mp4": render_frames_to_video_bytes(pil_frames, fps=fps, codec="mp4v", suffix=".mp4"),
    }
