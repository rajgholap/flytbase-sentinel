from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from config.settings import load_security_rules


class SyntheticObject(BaseModel):
    tracking_id: str
    object_type: str
    confidence: float = 0.94
    bounding_box: tuple[int, int, int, int] = (200, 180, 290, 310)
    attributes: dict[str, Any] = Field(default_factory=dict)


class SyntheticFrame(BaseModel):
    frame_id: str
    scenario_id: str
    scenario_name: str
    timestamp: datetime
    latitude: Optional[float]
    longitude: Optional[float]
    altitude: Optional[float]
    location: Optional[str]
    description: str
    expected_objects: list[SyntheticObject] = Field(default_factory=list)
    synthetic_entity_ids: list[str] = Field(default_factory=list)
    is_missing: bool = False
    emergency_flag: bool = False
    input_source: Literal["synthetic"] = "synthetic"
    battery_pct: float = 91.0
    heading_deg: float = 0.0
    speed_mps: float = 2.0


class GroundTruthEvent(BaseModel):
    event_type: str
    tracking_id: str
    location: str
    expected_alert_rule: Optional[str] = None
    expected_severity: str = "NONE"


class ScenarioSpec(BaseModel):
    scenario_id: str
    name: str
    summary: str
    frame_count: int
    start_time: datetime
    step_seconds: int = 5
    ground_truth_events: list[GroundTruthEvent] = Field(default_factory=list)
    frames: list[SyntheticFrame] = Field(default_factory=list)


def _zone_center(zone_name: str) -> tuple[float, float]:
    cfg = load_security_rules()
    zone = cfg.get_zone(zone_name)
    if not zone:
        return cfg.property.center_lat, cfg.property.center_lon
    lat = round((zone.lat_range[0] + zone.lat_range[1]) / 2.0, 6)
    lon = round((zone.lon_range[0] + zone.lon_range[1]) / 2.0, 6)
    return lat, lon


def _make_obj(
    tid: str,
    obj_type: str,
    idx: int,
    slot: int = 0,
    conf: float = 0.94,
    attrs: dict[str, Any] | None = None,
) -> SyntheticObject:
    base_x = 160 + (slot * 140) + (idx % 4) * 18
    base_y = 175 + (slot % 2) * 35 + (idx % 3) * 8
    w = 96 if obj_type in {"car", "truck", "bus"} else 48
    h = 58 if obj_type in {"car", "truck", "bus"} else 92
    return SyntheticObject(
        tracking_id=tid,
        object_type=obj_type,
        confidence=round(min(0.99, max(0.65, conf - (idx % 3) * 0.01)), 2),
        bounding_box=(base_x, base_y, base_x + w, base_y + h),
        attributes=attrs or {},
    )


def _build_frame(
    scenario_id: str,
    scenario_name: str,
    idx: int,
    ts: datetime,
    zone: Optional[str],
    desc: str,
    objs: list[SyntheticObject],
    alt: Optional[float] = 28.0,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    is_missing: bool = False,
    emergency_flag: bool = False,
    battery: float = 92.0,
) -> SyntheticFrame:
    if lat is None or lon is None:
        if zone:
            c_lat, c_lon = _zone_center(zone)
            lat = round(c_lat + (idx % 3 - 1) * 0.00004, 6) if lat is None else lat
            lon = round(c_lon + (idx % 3 - 1) * 0.00004, 6) if lon is None else lon
    return SyntheticFrame(
        frame_id=f"{scenario_id}-F{idx:03d}",
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        timestamp=ts,
        latitude=lat,
        longitude=lon,
        altitude=alt,
        location=zone,
        description=desc,
        expected_objects=objs,
        synthetic_entity_ids=[o.tracking_id for o in objs],
        is_missing=is_missing,
        emergency_flag=emergency_flag,
        battery_pct=round(max(12.0, battery - idx * 0.4), 1),
        heading_deg=float((idx * 15) % 360),
        speed_mps=round(1.8 + (idx % 4) * 0.5, 1),
    )


def build_all_scenarios() -> list[ScenarioSpec]:
    scenarios: list[ScenarioSpec] = []
    base_day = datetime(2026, 12, 26, 10, 0, 0)

    # 1. Normal vehicle entry and exit (12 frames)
    s1_id, s1_name = "SCN01", "Normal Vehicle Entry and Exit"
    s1_start = base_day
    s1_frames = []
    for i in range(1, 13):
        ts = s1_start + timedelta(seconds=(i - 1) * 5)
        if i in (1, 2):
            zone, desc, objs = "Main Gate", "Clear perimeter view at Main Gate.", []
        elif i in (3, 4, 5):
            zone, desc = "Main Gate", "Sedan VEH-001 entering through Main Gate."
            objs = [_make_obj("VEH-001", "car", i, attrs={"direction": "entry"})]
        elif i in (6, 7, 8):
            zone, desc = "Parking Area", "Sedan VEH-001 moving across Parking Area."
            objs = [_make_obj("VEH-001", "car", i, attrs={"direction": "transit"})]
        elif i in (9, 10):
            zone, desc = "Main Gate", "Sedan VEH-001 departing through Main Gate."
            objs = [_make_obj("VEH-001", "car", i, attrs={"direction": "exit"})]
        else:
            zone, desc, objs = "Main Gate", "Main Gate clear after vehicle exit.", []
        s1_frames.append(_build_frame(s1_id, s1_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s1_id,
            name=s1_name,
            summary="Standard authorized vehicle enters Main Gate, visits Parking Area, and exits without triggering alerts.",
            frame_count=len(s1_frames),
            start_time=s1_start,
            frames=s1_frames,
            ground_truth_events=[
                GroundTruthEvent(event_type="VEHICLE_ENTRY", tracking_id="VEH-001", location="Main Gate"),
            ],
        )
    )

    # 2. Repeated entry of the same vehicle (14 frames)
    s2_id, s2_name = "SCN02", "Repeated Vehicle Entry"
    s2_start = base_day + timedelta(minutes=15)
    s2_frames = []
    for i in range(1, 15):
        ts = s2_start + timedelta(seconds=(i - 1) * 8)
        if i in (1, 2, 3):
            zone, desc = "Main Gate", "Delivery truck VEH-RPT-01 entering Main Gate (visit 1)."
            objs = [_make_obj("VEH-RPT-01", "truck", i, attrs={"visit": 1, "direction": "entry"})]
        elif i in (4, 5, 6, 7):
            zone, desc, objs = "Warehouse", "Main Gate vacant; VEH-RPT-01 away from gate.", []
        elif i in (8, 9, 10, 11):
            zone, desc = "Main Gate", "Delivery truck VEH-RPT-01 returning through Main Gate (visit 2)."
            objs = [_make_obj("VEH-RPT-01", "truck", i, attrs={"visit": 2, "direction": "entry"})]
        else:
            zone, desc, objs = "Parking Area", "VEH-RPT-01 parked in Parking Area.", [
                _make_obj("VEH-RPT-01", "truck", i, attrs={"direction": "parked"})
            ]
        s2_frames.append(_build_frame(s2_id, s2_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s2_id,
            name=s2_name,
            summary="Same truck (VEH-RPT-01) enters Main Gate twice across the session, triggering repeated entry alert.",
            frame_count=len(s2_frames),
            start_time=s2_start,
            step_seconds=8,
            frames=s2_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="REPEATED_VEHICLE_ENTRY",
                    tracking_id="VEH-RPT-01",
                    location="Main Gate",
                    expected_alert_rule="REPEATED_VEHICLE_ENTRY",
                    expected_severity="MEDIUM",
                )
            ],
        )
    )

    # 3. Person entering property (10 frames)
    s3_id, s3_name = "SCN03", "Person Entering Property"
    s3_start = base_day + timedelta(minutes=30)
    s3_frames = []
    for i in range(1, 11):
        ts = s3_start + timedelta(seconds=(i - 1) * 5)
        if i <= 3:
            zone, desc = "Main Gate", "Person PER-003 walking through Main Gate."
            objs = [_make_obj("PER-003", "person", i)]
        elif i <= 7:
            zone, desc = "Residential Building", "Person PER-003 walking toward Residential Building."
            objs = [_make_obj("PER-003", "person", i)]
        else:
            zone, desc, objs = "Residential Building", "Walkway clear outside Residential Building.", []
        s3_frames.append(_build_frame(s3_id, s3_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s3_id,
            name=s3_name,
            summary="Routine pedestrian entry progressing from Main Gate to Residential Building without loitering.",
            frame_count=len(s3_frames),
            start_time=s3_start,
            frames=s3_frames,
            ground_truth_events=[
                GroundTruthEvent(event_type="PERSON_ENTRY", tracking_id="PER-003", location="Main Gate")
            ],
        )
    )

    # 4. Person loitering near Main Gate (12 frames, 5s apart = 55s > 30s)
    s4_id, s4_name = "SCN04", "Person Loitering Near Main Gate"
    s4_start = base_day + timedelta(hours=1)
    s4_frames = []
    for i in range(1, 13):
        ts = s4_start + timedelta(seconds=(i - 1) * 5)
        if i <= 11:
            zone = "Main Gate"
            desc = f"Person PER-LOIT-01 standing near Main Gate (elapsed {(i-1)*5}s)."
            objs = [_make_obj("PER-LOIT-01", "person", i, attrs={"posture": "stationary"})]
        else:
            zone, desc, objs = "Main Gate", "Person PER-LOIT-01 moved away from Main Gate.", []
        s4_frames.append(_build_frame(s4_id, s4_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s4_id,
            name=s4_name,
            summary="Person remains near Main Gate for 50 seconds, exceeding the 30-second loitering threshold.",
            frame_count=len(s4_frames),
            start_time=s4_start,
            frames=s4_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="LOITERING",
                    tracking_id="PER-LOIT-01",
                    location="Main Gate",
                    expected_alert_rule="LOITERING",
                    expected_severity="HIGH",
                )
            ],
        )
    )

    # 5. Person entering Restricted Zone (daytime, 10 frames)
    s5_id, s5_name = "SCN05", "Person Entering Restricted Zone"
    s5_start = base_day + timedelta(hours=2)
    s5_frames = []
    for i in range(1, 11):
        ts = s5_start + timedelta(seconds=(i - 1) * 5)
        if i <= 2:
            zone, desc = "Garage", "Person PER-RZ-01 walking adjacent to Restricted Zone perimeter."
            objs = [_make_obj("PER-RZ-01", "person", i)]
        elif i <= 8:
            zone, desc = "Restricted Zone", "Person PER-RZ-01 detected inside Restricted Zone (daytime)."
            objs = [_make_obj("PER-RZ-01", "person", i, attrs={"zone_violation": True})]
        else:
            zone, desc, objs = "Restricted Zone", "Restricted Zone empty after patrol pass.", []
        s5_frames.append(_build_frame(s5_id, s5_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s5_id,
            name=s5_name,
            summary="Unauthorized daytime entry into the Restricted Zone triggering HIGH severity alert.",
            frame_count=len(s5_frames),
            start_time=s5_start,
            frames=s5_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="RESTRICTED_ZONE_ACCESS",
                    tracking_id="PER-RZ-01",
                    location="Restricted Zone",
                    expected_alert_rule="RESTRICTED_ZONE_ACCESS",
                    expected_severity="HIGH",
                )
            ],
        )
    )

    # 6. After-hours intrusion (23:15, 12 frames)
    s6_id, s6_name = "SCN06", "After-Hours Intrusion"
    s6_start = datetime(2026, 12, 26, 23, 15, 0)
    s6_frames = []
    for i in range(1, 13):
        ts = s6_start + timedelta(seconds=(i - 1) * 5)
        if i <= 2:
            zone, desc, objs = "Restricted Zone", "Night patrol over empty Restricted Zone.", []
        elif i <= 9:
            zone, desc = "Restricted Zone", "Person PER-INTR-01 trespassing in Restricted Zone after hours (23:15)."
            objs = [_make_obj("PER-INTR-01", "person", i, attrs={"after_hours": True})]
        else:
            zone, desc, objs = "Restricted Zone", "Intruder cleared from Restricted Zone frame.", []
        s6_frames.append(_build_frame(s6_id, s6_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s6_id,
            name=s6_name,
            summary="Person detected inside Restricted Zone at 23:15 (within 22:00-06:00 window), triggering CRITICAL alert.",
            frame_count=len(s6_frames),
            start_time=s6_start,
            frames=s6_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="AFTER_HOURS_INTRUSION",
                    tracking_id="PER-INTR-01",
                    location="Restricted Zone",
                    expected_alert_rule="AFTER_HOURS_INTRUSION",
                    expected_severity="CRITICAL",
                )
            ],
        )
    )

    # 7. Simulated smoke/fire emergency (10 frames)
    s7_id, s7_name = "SCN07", "Simulated Smoke and Fire Emergency"
    s7_start = base_day + timedelta(hours=3)
    s7_frames = []
    for i in range(1, 11):
        ts = s7_start + timedelta(seconds=(i - 1) * 5)
        if i <= 2:
            zone, desc, objs, eflag = "Warehouse", "Routine aerial inspection of Warehouse roof.", [], False
        elif i <= 8:
            zone = "Warehouse"
            desc = "Simulated dense smoke plume and fire hazard indicator near Warehouse loading bay."
            objs = [_make_obj("PER-EMG-01", "person", i)] if i >= 5 else []
            eflag = True
        else:
            zone, desc, objs, eflag = "Warehouse", "Emergency responders monitoring Warehouse perimeter.", [
                _make_obj("VEH-EMG-01", "truck", i, attrs={"role": "response"})
            ], False
        s7_frames.append(
            _build_frame(s7_id, s7_name, i, ts, zone, desc, objs, emergency_flag=eflag)
        )
    scenarios.append(
        ScenarioSpec(
            scenario_id=s7_id,
            name=s7_name,
            summary="Explicitly simulated smoke/fire hazard near Warehouse triggering CRITICAL emergency alert.",
            frame_count=len(s7_frames),
            start_time=s7_start,
            frames=s7_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="EMERGENCY",
                    tracking_id="HAZ-SMK-01",
                    location="Warehouse",
                    expected_alert_rule="EMERGENCY",
                    expected_severity="CRITICAL",
                )
            ],
        )
    )

    # 8. Normal pedestrian movement (10 frames)
    s8_id, s8_name = "SCN08", "Normal Pedestrian Movement"
    s8_start = base_day + timedelta(hours=4)
    s8_frames = []
    for i in range(1, 11):
        ts = s8_start + timedelta(seconds=(i - 1) * 5)
        zone = "Parking Area" if i <= 5 else "Garage"
        desc = f"Pedestrian PER-PED-08 walking steadily through {zone}."
        objs = [_make_obj("PER-PED-08", "person", i)]
        s8_frames.append(_build_frame(s8_id, s8_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s8_id,
            name=s8_name,
            summary="Routine pedestrian movement across Parking Area and Garage; zero alerts expected.",
            frame_count=len(s8_frames),
            start_time=s8_start,
            frames=s8_frames,
            ground_truth_events=[],
        )
    )

    # 9. Multiple vehicle entry (12 frames)
    s9_id, s9_name = "SCN09", "Multiple Vehicle Entry"
    s9_start = base_day + timedelta(hours=5)
    s9_frames = []
    for i in range(1, 13):
        ts = s9_start + timedelta(seconds=(i - 1) * 5)
        if i <= 3:
            zone, desc = "Main Gate", "Two vehicles entering Main Gate together."
            objs = [
                _make_obj("VEH-M01", "car", i, slot=0),
                _make_obj("VEH-M02", "truck", i, slot=1),
            ]
        elif i <= 8:
            zone, desc = "Parking Area", "Three vehicles maneuvering in Parking Area."
            objs = [
                _make_obj("VEH-M01", "car", i, slot=0),
                _make_obj("VEH-M02", "truck", i, slot=1),
                _make_obj("VEH-M03", "motorcycle", i, slot=2),
            ]
        else:
            zone, desc = "Garage", "Vehicles arriving at Garage bay."
            objs = [
                _make_obj("VEH-M01", "car", i, slot=0),
                _make_obj("VEH-M03", "motorcycle", i, slot=1),
            ]
        s9_frames.append(_build_frame(s9_id, s9_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s9_id,
            name=s9_name,
            summary="Concurrent convoy of car, truck, and motorcycle entering compound; verifies multi-entity tracking.",
            frame_count=len(s9_frames),
            start_time=s9_start,
            frames=s9_frames,
            ground_truth_events=[
                GroundTruthEvent(event_type="VEHICLE_ENTRY", tracking_id="VEH-M01", location="Main Gate"),
                GroundTruthEvent(event_type="VEHICLE_ENTRY", tracking_id="VEH-M02", location="Main Gate"),
            ],
        )
    )

    # 10. Invalid telemetry (10 frames)
    s10_id, s10_name = "SCN10", "Invalid Telemetry Handling"
    s10_start = base_day + timedelta(hours=6)
    s10_frames = []
    for i in range(1, 11):
        ts = s10_start + timedelta(seconds=(i - 1) * 5)
        if i == 3:
            frame = _build_frame(
                s10_id, s10_name, i, ts, "Main Gate",
                "Corrupted telemetry: negative drone altitude.", [], alt=-15.0,
            )
        elif i == 5:
            frame = _build_frame(
                s10_id, s10_name, i, ts, "Parking Area",
                "Corrupted telemetry: latitude out of WGS84 bounds.", [], lat=192.4, lon=73.8565,
            )
        elif i == 7:
            frame = _build_frame(
                s10_id, s10_name, i, ts, None,
                "Corrupted telemetry: missing zone label and GPS coordinates.", [], lat=None, lon=None, alt=25.0,
            )
        else:
            frame = _build_frame(
                s10_id, s10_name, i, ts, "Parking Area",
                "Valid telemetry patrol over Parking Area.",
                [_make_obj("VEH-T10", "car", i)],
            )
        s10_frames.append(frame)
    scenarios.append(
        ScenarioSpec(
            scenario_id=s10_id,
            name=s10_name,
            summary="Injects negative altitude, out-of-range latitude, and missing zone packets to test validation resilience.",
            frame_count=len(s10_frames),
            start_time=s10_start,
            frames=s10_frames,
            ground_truth_events=[],
        )
    )

    # 11. Missing frame (10 frames, with explicit dropped frames)
    s11_id, s11_name = "SCN11", "Missing Frame Sequence"
    s11_start = base_day + timedelta(hours=7)
    s11_frames = []
    for i in range(1, 11):
        ts = s11_start + timedelta(seconds=(i - 1) * 5)
        if i in (4, 5):
            frame = _build_frame(
                s11_id, s11_name, i, ts, "Warehouse",
                "Frame dropped due to simulated telemetry link interruption.",
                [], is_missing=True,
            )
        else:
            frame = _build_frame(
                s11_id, s11_name, i, ts, "Warehouse",
                "Warehouse monitoring frame with truck VEH-MF-11.",
                [_make_obj("VEH-MF-11", "truck", i)],
            )
        s11_frames.append(frame)
    scenarios.append(
        ScenarioSpec(
            scenario_id=s11_id,
            name=s11_name,
            summary="Simulates dropped video frames mid-sequence; verifies gap tolerance and warning logging.",
            frame_count=len(s11_frames),
            start_time=s11_start,
            frames=s11_frames,
            ground_truth_events=[
                GroundTruthEvent(event_type="VEHICLE_ACTIVITY", tracking_id="VEH-MF-11", location="Warehouse"),
            ],
        )
    )

    # 12. Object temporarily disappearing and reappearing (12 frames)
    s12_id, s12_name = "SCN12", "Temporary Occlusion and Reappearance"
    s12_start = base_day + timedelta(hours=8)
    s12_frames = []
    for i in range(1, 13):
        ts = s12_start + timedelta(seconds=(i - 1) * 4)
        if i in (5, 6):
            zone = "Main Gate"
            desc = "Person PER-OCC-12 temporarily occluded behind gate pillar."
            objs = []
        else:
            zone = "Main Gate"
            desc = "Person PER-OCC-12 visible near Main Gate."
            objs = [_make_obj("PER-OCC-12", "person", i)]
        s12_frames.append(_build_frame(s12_id, s12_name, i, ts, zone, desc, objs))
    scenarios.append(
        ScenarioSpec(
            scenario_id=s12_id,
            name=s12_name,
            summary="Person disappears behind pillar for 8 seconds (<= max_gap_seconds) and reappears; consolidated into one event.",
            frame_count=len(s12_frames),
            start_time=s12_start,
            step_seconds=4,
            frames=s12_frames,
            ground_truth_events=[
                GroundTruthEvent(
                    event_type="LOITERING",
                    tracking_id="PER-OCC-12",
                    location="Main Gate",
                    expected_alert_rule="LOITERING",
                    expected_severity="HIGH",
                )
            ],
        )
    )

    return scenarios


def get_scenario_by_id(scenario_id: str) -> ScenarioSpec | None:
    for scenario in build_all_scenarios():
        if scenario.scenario_id == scenario_id:
            return scenario
    return None
