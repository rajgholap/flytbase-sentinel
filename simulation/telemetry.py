from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from config.settings import SecurityRulesConfig, load_security_rules


class TelemetryPacket(BaseModel):
    frame_id: str
    timestamp: datetime
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude: Optional[float] = None
    location: Optional[str] = None
    battery_pct: Optional[float] = 92.0
    speed_mps: Optional[float] = 2.5
    heading_deg: Optional[float] = 0.0
    source: str = "synthetic"


class TelemetryValidationResult(BaseModel):
    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    resolved_zone: Optional[str] = None


def resolve_zone_from_coords(
    latitude: float,
    longitude: float,
    rules_cfg: SecurityRulesConfig | None = None,
) -> Optional[str]:
    cfg = rules_cfg or load_security_rules()
    for zone in cfg.zones:
        lat_min, lat_max = zone.lat_range
        lon_min, lon_max = zone.lon_range
        if lat_min <= latitude <= lat_max and lon_min <= longitude <= lon_max:
            return zone.name
    return None


def validate_telemetry(
    packet: TelemetryPacket,
    rules_cfg: SecurityRulesConfig | None = None,
) -> TelemetryValidationResult:
    cfg = rules_cfg or load_security_rules()
    prop = cfg.property
    errors: list[str] = []
    warnings: list[str] = []

    if packet.latitude is None or packet.longitude is None:
        errors.append("Missing GPS coordinates (latitude/longitude).")
    else:
        if not (-90.0 <= packet.latitude <= 90.0):
            errors.append(f"Latitude out of valid WGS84 range: {packet.latitude}.")
        elif abs(packet.latitude - prop.center_lat) > prop.max_lat_delta:
            errors.append(
                f"Latitude {packet.latitude} outside property geofence bounds."
            )

        if not (-180.0 <= packet.longitude <= 180.0):
            errors.append(f"Longitude out of valid WGS84 range: {packet.longitude}.")
        elif abs(packet.longitude - prop.center_lon) > prop.max_lon_delta:
            errors.append(
                f"Longitude {packet.longitude} outside property geofence bounds."
            )

    if packet.altitude is None:
        errors.append("Missing drone altitude.")
    elif packet.altitude < 0:
        errors.append(f"Invalid negative altitude: {packet.altitude} m.")
    elif packet.altitude > prop.altitude_max_m:
        warnings.append(
            f"Altitude {packet.altitude} m exceeds nominal ceiling ({prop.altitude_max_m} m)."
        )
    elif packet.altitude < prop.altitude_min_m:
        warnings.append(
            f"Altitude {packet.altitude} m below nominal floor ({prop.altitude_min_m} m)."
        )

    if not packet.location or not packet.location.strip():
        errors.append("Missing drone zone/location label.")

    resolved_zone: Optional[str] = None
    if packet.latitude is not None and packet.longitude is not None and not errors:
        resolved_zone = resolve_zone_from_coords(packet.latitude, packet.longitude, cfg)
        if resolved_zone and packet.location and resolved_zone != packet.location:
            warnings.append(
                f"Reported location '{packet.location}' differs from GPS zone '{resolved_zone}'."
            )
    if not resolved_zone and packet.location and cfg.get_zone(packet.location):
        resolved_zone = cfg.get_zone(packet.location).name  # type: ignore[union-attr]

    if packet.battery_pct is not None and packet.battery_pct < 20.0:
        warnings.append(f"Low drone battery: {packet.battery_pct:.1f}%.")

    return TelemetryValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        resolved_zone=resolved_zone or packet.location,
    )
