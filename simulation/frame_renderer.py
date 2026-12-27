from __future__ import annotations

import io
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from config.settings import load_security_rules
from simulation.scenarios import SyntheticFrame

AERIAL_MAP_PATH = Path(__file__).resolve().parent.parent / "assets" / "compound_aerial.png"


def _get_font(size: int = 13) -> ImageFont.ImageFont:
    for candidate in ("DejaVuSansMono.ttf", "consola.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


@lru_cache(maxsize=4)
def _load_aerial_base(width: int, height: int) -> Optional[Image.Image]:
    if not AERIAL_MAP_PATH.exists():
        return None
    try:
        with Image.open(AERIAL_MAP_PATH) as src:
            img = src.convert("RGB").resize((width, height), Image.LANCZOS)
            # Subtle cool-slate contrast polish so glowing HUD lines pop cleanly
            img = ImageEnhance.Brightness(img).enhance(0.84)
            img = ImageEnhance.Contrast(img).enhance(1.06)
            return img
    except Exception:
        return None


def _frame_seq_num(frame_id: str) -> int:
    m = re.search(r"F(\d+)", frame_id or "")
    return int(m.group(1)) if m else 1


def _draw_topdown_vehicle(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    obj_type: str,
    tid: str,
    vertical: bool = False,
) -> tuple[int, int, int, int]:
    """Draw a crisp stylized top-down vehicle with shadow, chassis, windshield & roof."""
    is_truck = obj_type in ("truck", "bus")
    w = 24 if vertical else (54 if is_truck else 38)
    h = (54 if is_truck else 38) if vertical else 22

    # Body color deterministic from tracking ID
    palette = [
        (59, 130, 246),
        (226, 232, 240),
        (245, 158, 11),
        (16, 185, 129),
        (239, 68, 68),
    ]
    body_rgb = palette[sum(ord(c) for c in tid) % len(palette)]
    if obj_type == "motorcycle":
        w, h = (10, 22) if vertical else (22, 10)

    x1, y1, x2, y2 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    # Soft drop shadow
    draw.rounded_rectangle([x1 + 3, y1 + 4, x2 + 3, y2 + 4], radius=4, fill=(0, 0, 0, 125))
    # Main chassis
    draw.rounded_rectangle([x1, y1, x2, y2], radius=4, fill=(*body_rgb, 248), outline=(15, 23, 42, 220), width=1)
    if obj_type == "motorcycle":
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(15, 23, 42, 255))
    elif is_truck:
        if vertical:
            draw.rounded_rectangle([x1 + 3, y1 + 3, x2 - 3, y1 + 14], radius=2, fill=(30, 41, 59, 235))
            draw.rectangle([x1 + 2, y1 + 17, x2 - 2, y2 - 3], fill=(241, 245, 249, 240), outline=(100, 116, 139, 200))
        else:
            draw.rounded_rectangle([x2 - 14, y1 + 3, x2 - 3, y2 - 3], radius=2, fill=(30, 41, 59, 235))
            draw.rectangle([x1 + 3, y1 + 2, x2 - 17, y2 - 2], fill=(241, 245, 249, 240), outline=(100, 116, 139, 200))
    else:
        # Car windshield + rear glass + roof highlight
        if vertical:
            draw.rounded_rectangle([x1 + 3, y1 + 8, x2 - 3, y2 - 8], radius=3, fill=(30, 41, 59, 215))
            draw.rounded_rectangle([x1 + 5, y1 + 13, x2 - 5, y2 - 13], radius=2, fill=(*body_rgb, 250))
        else:
            draw.rounded_rectangle([x1 + 8, y1 + 3, x2 - 8, y2 - 3], radius=3, fill=(30, 41, 59, 215))
            draw.rounded_rectangle([x1 + 13, y1 + 5, x2 - 13, y2 - 5], radius=2, fill=(*body_rgb, 250))
    # Subtle headlights
    if vertical:
        draw.rectangle([x1 + 3, y1, x1 + 7, y1 + 2], fill=(254, 249, 195, 240))
        draw.rectangle([x2 - 7, y1, x2 - 3, y1 + 2], fill=(254, 249, 195, 240))
    else:
        draw.rectangle([x2 - 2, y1 + 3, x2, y1 + 7], fill=(254, 249, 195, 240))
        draw.rectangle([x2 - 2, y2 - 7, x2, y2 - 3], fill=(254, 249, 195, 240))
    return (x1 - 5, y1 - 5, x2 + 5, y2 + 5)


def _draw_topdown_person(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    phase: float = 0.0,
) -> tuple[int, int, int, int]:
    """Draw a crisp top-down pedestrian silhouette (shadow, shoulders, head)."""
    sway = int(round(math.sin(phase) * 2))
    # Ground shadow
    draw.ellipse([cx - 8 + 3, cy - 8 + 4, cx + 8 + 3, cy + 8 + 4], fill=(0, 0, 0, 125))
    # Shoulders
    draw.ellipse([cx - 10, cy - 6 + sway, cx + 10, cy + 6 + sway], fill=(56, 189, 248, 245), outline=(15, 23, 42, 230), width=1)
    # Head
    draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(241, 245, 249, 255), outline=(30, 41, 59, 230), width=1)
    return (cx - 14, cy - 14, cx + 14, cy + 14)


def _draw_smoke_fire_plume(base_img: Image.Image, cx: int, cy: int, seq: int) -> None:
    """Composite a soft glowing fire + billowing smoke plume over the Warehouse loading bay."""
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    drift = (seq % 5) * 6
    # Dark billowing smoke puffs drifting slightly northeast
    for i, (dx, dy, r, alpha) in enumerate(
        [
            (18 + drift, -28, 38, 130),
            (40 + drift, -48, 46, 105),
            (-8 + drift // 2, -16, 28, 135),
            (62 + drift, -62, 34, 80),
        ]
    ):
        od.ellipse([cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r], fill=(51, 65, 85, alpha))
    # Fire glow core
    for r, col in [
        (46, (239, 68, 68, 95)),
        (28, (249, 115, 22, 165)),
        (14, (254, 240, 138, 220)),
    ]:
        od.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=4))
    base_img.alpha_composite(overlay)


def render_synthetic_frame(
    frame: SyntheticFrame,
    width: int = 800,
    height: int = 450,
    alert_label: Optional[str] = None,
) -> Image.Image:
    """Render a photorealistic aerial compound backdrop with tactical drone HUD overlays."""
    cfg = load_security_rules()
    seq = _frame_seq_num(frame.frame_id)

    aerial = _load_aerial_base(width, height)
    if aerial is not None:
        img = aerial.convert("RGBA")
        # Subtle night/after-hours darkening tint between 22:00 and 06:00
        if frame.timestamp.hour >= 22 or frame.timestamp.hour < 6:
            night_wash = Image.new("RGBA", (width, height), (5, 12, 32, 118))
            img.alpha_composite(night_wash)
    else:
        img = Image.new("RGBA", (width, height), (10, 15, 29, 255))

    # Emergency fire/smoke plume underneath HUD vector lines
    if frame.emergency_flag:
        _draw_smoke_fire_plume(img, int(0.26 * width), int(0.35 * height), seq)

    hud_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud_layer)
    font_sm = _get_font(11)
    font_md = _get_font(13)
    font_lg = _get_font(18)

    # Subtle geofenced zone overlays (full glow on active zone, thin crisp dashed look on others)
    for zone in cfg.zones:
        x1 = int(zone.rect[0] * width)
        y1 = int(zone.rect[1] * height)
        x2 = int(zone.rect[2] * width)
        y2 = int(zone.rect[3] * height)
        rgb = _hex_to_rgb(zone.color)
        is_active = bool(frame.location and frame.location.lower() == zone.name.lower())
        fill_alpha = 46 if is_active else 8
        outline_alpha = 235 if is_active else 95
        draw.rectangle(
            [x1, y1, x2, y2],
            fill=(*rgb, fill_alpha),
            outline=(*rgb, outline_alpha),
            width=3 if is_active else 1,
        )
        # Compact pill label sized accurately to text width
        label = zone.name.upper() + (" [RESTRICTED]" if zone.restricted else "")
        tw = int(draw.textlength(label, font=font_sm)) + 12
        ly = max(46, y1 + 3)
        draw.rectangle([x1 + 3, ly, x1 + 3 + tw, ly + 17], fill=(10, 15, 29, 210 if is_active else 165))
        draw.text((x1 + 9, ly + 3), label, fill=(*rgb, 255 if is_active else 220), font=font_sm)

    # Missing frame overlay
    if frame.is_missing:
        draw.rectangle([0, 0, width, height], fill=(110, 15, 15, 130))
        draw.text(
            (width // 2 - 145, height // 2 - 14),
            "NO SIGNAL — MISSING FRAME",
            fill=(255, 120, 120, 255),
            font=font_lg,
        )

    # Draw animated synthetic entities + tracking bounding boxes inside active zone
    active_zone = cfg.get_zone(frame.location) if frame.location else None
    if active_zone and not frame.is_missing:
        zx1 = int(active_zone.rect[0] * width)
        zy1 = int(active_zone.rect[1] * height)
        zx2 = int(active_zone.rect[2] * width)
        zy2 = int(active_zone.rect[3] * height)
        zw, zh = max(40, zx2 - zx1), max(40, zy2 - zy1)

        # Subtle drone lock crosshair
        dcx = (zx1 + zx2) // 2 + int(math.sin(seq * 0.7) * 6)
        dcy = (zy1 + zy2) // 2 + int(math.cos(seq * 0.7) * 4)
        draw.ellipse([dcx - 16, dcy - 16, dcx + 16, dcy + 16], outline=(0, 212, 255, 135), width=1)
        draw.line([(dcx - 24, dcy), (dcx + 24, dcy)], fill=(0, 212, 255, 135), width=1)
        draw.line([(dcx, dcy - 24), (dcx, dcy + 24)], fill=(0, 212, 255, 135), width=1)

        is_gate = active_zone.name.lower() == "main gate"
        for idx, obj in enumerate(frame.expected_objects):
            is_vehicle = obj.object_type in {"car", "truck", "bus", "motorcycle"}
            if is_gate and is_vehicle:
                # Drive smoothly up/down the asphalt gate road!
                progress = ((seq - 1) % 6) / 5.0
                direction = str((obj.attributes or {}).get("direction", "entry"))
                if direction == "exit":
                    progress = 1.0 - progress
                ex = zx1 + int(zw * 0.36) + (idx * 18)
                ey = zy2 - 14 - int((zh - 28) * progress)
                bx1, by1, bx2, by2 = _draw_topdown_vehicle(draw, ex, ey, obj.object_type, obj.tracking_id, vertical=True)
            elif is_vehicle:
                progress = ((seq + idx * 2) % 8) / 7.0
                ex = zx1 + 28 + int(max(12, zw - 56) * progress)
                ey = zy1 + int(zh * (0.42 + (idx % 2) * 0.25))
                bx1, by1, bx2, by2 = _draw_topdown_vehicle(draw, ex, ey, obj.object_type, obj.tracking_id, vertical=False)
            else:
                # Loitering/walking smooth figure-8 / drift inside zone
                phase = seq * 0.8 + idx * 1.4
                ex = zx1 + zw // 2 + int(math.sin(phase) * min(28, zw * 0.24))
                ey = zy1 + zh // 2 + int(math.cos(phase * 0.6) * min(18, zh * 0.2))
                bx1, by1, bx2, by2 = _draw_topdown_person(draw, ex, ey, phase=phase)

            box_color = (239, 68, 68, 255) if active_zone.restricted else (0, 212, 255, 255)
            # Crisp tracking corner box
            draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=2)
            lbl = f"{obj.tracking_id} {obj.object_type} {obj.confidence:.2f}"
            ltw = int(draw.textlength(lbl, font=font_sm)) + 10
            ly = max(46, by1 - 17)
            draw.rectangle([bx1, ly, bx1 + ltw, ly + 15], fill=(10, 15, 29, 225))
            draw.text((bx1 + 5, ly + 2), lbl, fill=(248, 250, 252, 255), font=font_sm)

    # Hazard label when emergency active
    if frame.emergency_flag:
        hx, hy = int(0.14 * width), int(0.39 * height)
        h_lbl = "SIMULATED SMOKE / FIRE HAZARD"
        htw = int(draw.textlength(h_lbl, font=font_sm)) + 14
        draw.rectangle([hx, hy, hx + htw, hy + 19], fill=(185, 28, 28, 235))
        draw.text((hx + 7, hy + 3), h_lbl, fill=(255, 255, 255, 255), font=font_sm)

    # Top HUD bar
    draw.rectangle([0, 0, width, 40], fill=(7, 11, 22, 232))
    draw.text(
        (14, 11),
        f"FLYTBASE SENTINEL  |  {frame.scenario_id}  |  {frame.frame_id}",
        fill=(0, 212, 255, 255),
        font=font_md,
    )
    badge_txt = "SYNTHETIC SIMULATION"
    btw = int(draw.textlength(badge_txt, font=font_sm)) + 20
    draw.rectangle(
        [width - 12 - btw, 7, width - 12, 33],
        fill=(245, 158, 11, 55),
        outline=(245, 158, 11, 240),
        width=1,
    )
    draw.text((width - 12 - btw + 10, 14), badge_txt, fill=(253, 224, 71, 255), font=font_sm)

    # Position alert ribbon cleanly ABOVE bottom telemetry bar so top zones & objects stay unobstructed
    if alert_label:
        draw.rectangle([0, height - 64, width, height - 38], fill=(185, 28, 28, 230))
        draw.text((14, height - 58), f"ALERT: {alert_label}", fill=(255, 255, 255, 255), font=font_md)

    # Bottom telemetry HUD bar
    draw.rectangle([0, height - 38, width, height], fill=(7, 11, 22, 236))
    lat_s = f"{frame.latitude:.4f}" if frame.latitude is not None else "NULL"
    lon_s = f"{frame.longitude:.4f}" if frame.longitude is not None else "NULL"
    alt_s = f"{frame.altitude:.0f}m" if frame.altitude is not None else "NULL"
    zone_s = frame.location or "UNKNOWN"
    hud = (
        f"TS: {frame.timestamp.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"ZONE: {zone_s} | GPS: {lat_s}, {lon_s} | ALT: {alt_s} | "
        f"BAT: {frame.battery_pct:.0f}% | OBJS: {len(frame.expected_objects)}"
    )
    draw.text((14, height - 25), hud, fill=(226, 232, 240, 255), font=font_sm)

    img.alpha_composite(hud_layer)
    return img.convert("RGB")


def render_synthetic_frame_bytes(
    frame: SyntheticFrame,
    alert_label: Optional[str] = None,
    fmt: str = "JPEG",
) -> bytes:
    img = render_synthetic_frame(frame, alert_label=alert_label)
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return buf.getvalue()
