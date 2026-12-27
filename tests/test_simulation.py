from __future__ import annotations

from simulation.dataset_generator import generate_full_dataset
from simulation.frame_renderer import render_synthetic_frame_bytes
from simulation.scenarios import get_scenario_by_id
from simulation.telemetry import TelemetryPacket, validate_telemetry


def test_dataset_has_at_least_100_frames_and_12_scenarios(tmp_path):
    export_file = tmp_path / "synthetic_dataset.json"
    scenarios, frames = generate_full_dataset(export_file)

    assert len(scenarios) == 12
    assert len(frames) >= 100
    assert export_file.exists()

    # Deterministic unique frame IDs
    frame_ids = [f.frame_id for f in frames]
    assert len(frame_ids) == len(set(frame_ids))

    # All frames explicitly tagged synthetic
    assert all(f.input_source == "synthetic" for f in frames)


def test_invalid_telemetry_detected_in_scenario_10():
    scn = get_scenario_by_id("SCN10")
    assert scn is not None
    invalid_count = 0
    for frame in scn.frames:
        pkt = TelemetryPacket(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            latitude=frame.latitude,
            longitude=frame.longitude,
            altitude=frame.altitude,
            location=frame.location,
        )
        res = validate_telemetry(pkt)
        if not res.is_valid:
            invalid_count += 1
    assert invalid_count == 3


def test_missing_frame_scenario_has_missing_flags():
    scn = get_scenario_by_id("SCN11")
    assert scn is not None
    missing = [f for f in scn.frames if f.is_missing]
    assert len(missing) == 2


def test_synthetic_frame_renderer_produces_jpeg():
    scn = get_scenario_by_id("SCN07")
    assert scn is not None
    img_bytes = render_synthetic_frame_bytes(scn.frames[4], alert_label="CRITICAL EMERGENCY")
    assert len(img_bytes) > 5000
    assert img_bytes[:2] == b"\xff\xd8"


def test_synthetic_video_builder_produces_playable_media():
    from simulation.video_builder import build_scenario_preview_media

    scn = get_scenario_by_id("SCN04")
    assert scn is not None
    media = build_scenario_preview_media(scn.frames[:4], fps=1.5)
    assert media["gif"] is not None and media["gif"][:3] == b"GIF"
    assert media["mp4"] is not None and len(media["mp4"]) > 1000
    # WebM is preferred for HTML5 <video> when VP80 codec is available
    if media["webm"] is not None:
        assert len(media["webm"]) > 500
