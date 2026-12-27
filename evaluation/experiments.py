from __future__ import annotations

import time
from typing import Any

from config.settings import load_security_rules
from events.alert_manager import AlertManager
from events.event_manager import EventManager
from events.rule_engine import SecurityRuleEngine
from simulation.scenarios import ScenarioSpec, build_all_scenarios
from vision.tracker import EntityTracker


def _run_scenario_contextual(
    scenario: ScenarioSpec, loitering_threshold: float = 30.0
) -> dict[str, Any]:
    rules_cfg = load_security_rules()
    tracker = EntityTracker(max_gap_seconds=rules_cfg.tracking.max_gap_seconds)
    ev_mgr = EventManager(exit_timeout_seconds=rules_cfg.tracking.exit_timeout_seconds)
    rule_eng = SecurityRuleEngine(rules_cfg, loitering_threshold_override=loitering_threshold)
    alt_mgr = AlertManager()

    raw_detection_count = 0
    alerts_emitted: list[dict[str, Any]] = []
    start = time.perf_counter()

    for frame in scenario.frames:
        if frame.is_missing or frame.altitude is None or frame.altitude < 0 or frame.latitude is None:
            continue
        dets = [o.model_dump() for o in frame.expected_objects]
        raw_detection_count += len(dets)
        ents = tracker.update(dets, frame.frame_id, frame.timestamp, frame.location or "Unknown")
        active, _ = ev_mgr.update_from_entities(
            session_id=scenario.scenario_id,
            entities=ents,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            location=frame.location or "Unknown",
            emergency_flag=frame.emergency_flag,
            frame_description=frame.description,
        )
        for evt in active:
            decs = rule_eng.evaluate(
                evt, frame.timestamp, emergency_flag=frame.emergency_flag, frame_description=frame.description
            )
            created = alt_mgr.process_decisions(scenario.scenario_id, evt, decs, frame.timestamp)
            alerts_emitted.extend(a.model_dump() for a in created)

    ev_mgr.resolve_all()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    all_events = ev_mgr.completed_events
    return {
        "raw_detections": raw_detection_count,
        "consolidated_events": len(all_events),
        "alerts": alerts_emitted,
        "elapsed_ms": elapsed_ms,
        "frame_count": len(scenario.frames),
    }


def _run_scenario_independent_frame(scenario: ScenarioSpec) -> dict[str, Any]:
    """Naive frame-by-frame baseline without cross-frame tracking or deduplication."""
    raw_detection_count = 0
    naive_events = 0
    naive_alerts = 0
    start = time.perf_counter()

    for frame in scenario.frames:
        if frame.is_missing:
            continue
        dets = frame.expected_objects
        raw_detection_count += len(dets)
        naive_events += len(dets) + (1 if frame.emergency_flag else 0)
        for obj in dets:
            if obj.object_type == "person" and frame.location == "Restricted Zone":
                naive_alerts += 1
        if frame.emergency_flag:
            naive_alerts += 1

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "raw_detections": raw_detection_count,
        "events": naive_events,
        "alerts": naive_alerts,
        "elapsed_ms": elapsed_ms,
    }


def _compute_alert_metrics(
    scenarios: list[ScenarioSpec], loitering_threshold: float
) -> dict[str, Any]:
    tp = fp = fn = duplicate_alerts = total_alerts = 0
    total_ms = 0.0
    total_frames = 0

    for scn in scenarios:
        gt_rules = [
            e.expected_alert_rule for e in scn.ground_truth_events if e.expected_alert_rule
        ]
        res = _run_scenario_contextual(scn, loitering_threshold=loitering_threshold)
        total_ms += res["elapsed_ms"]
        total_frames += res["frame_count"]
        pred_rules = [a["rule_name"] for a in res["alerts"]]
        total_alerts += len(pred_rules)

        gt_set = set(gt_rules)
        seen_pred: set[str] = set()
        for r in pred_rules:
            if r in seen_pred:
                duplicate_alerts += 1
            seen_pred.add(r)
            if r in gt_set:
                tp += 1
            else:
                fp += 1
        for g in gt_set:
            if g not in seen_pred:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    false_alert_rate = fp / total_alerts if total_alerts else 0.0
    dup_rate = duplicate_alerts / total_alerts if total_alerts else 0.0

    return {
        "loitering_threshold_s": loitering_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "total_alerts": total_alerts,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "false_alert_rate": round(false_alert_rate, 3),
        "duplicate_alert_rate": round(dup_rate, 3),
        "avg_ms_per_frame": round(total_ms / max(1, total_frames), 3),
    }


def run_all_experiments() -> dict[str, Any]:
    """Run Experiments 1-3 on synthetic ground truth with explicit benchmark disclaimer."""
    scenarios = build_all_scenarios()

    # Experiment 1: Independent frame analysis vs contextual cross-frame tracking
    naive_events = naive_alerts = ctx_events = ctx_alerts = 0
    naive_ms = ctx_ms = 0.0
    for scn in scenarios:
        n = _run_scenario_independent_frame(scn)
        c = _run_scenario_contextual(scn, loitering_threshold=30.0)
        naive_events += n["events"]
        naive_alerts += n["alerts"]
        naive_ms += n["elapsed_ms"]
        ctx_events += c["consolidated_events"]
        ctx_alerts += len(c["alerts"])
        ctx_ms += c["elapsed_ms"]

    exp1 = {
        "name": "Experiment 1: Independent Frame Analysis vs Cross-Frame Contextual Tracking",
        "independent_frame": {
            "events_emitted": naive_events,
            "alerts_emitted": naive_alerts,
            "processing_ms": round(naive_ms, 2),
            "detects_loitering": False,
            "detects_repeated_entry": False,
        },
        "contextual_tracking": {
            "events_emitted": ctx_events,
            "alerts_emitted": ctx_alerts,
            "processing_ms": round(ctx_ms, 2),
            "detects_loitering": True,
            "detects_repeated_entry": True,
        },
        "event_reduction_pct": round((1.0 - ctx_events / max(1, naive_events)) * 100.0, 1),
        "alert_reduction_pct": round((1.0 - ctx_alerts / max(1, naive_alerts)) * 100.0, 1),
    }

    # Experiment 2: Raw detection count vs consolidated event count per scenario
    exp2_rows = []
    total_raw = total_cons = 0
    for scn in scenarios:
        c = _run_scenario_contextual(scn, loitering_threshold=30.0)
        total_raw += c["raw_detections"]
        total_cons += c["consolidated_events"]
        exp2_rows.append(
            {
                "scenario_id": scn.scenario_id,
                "scenario_name": scn.name,
                "frames": scn.frame_count,
                "raw_detections": c["raw_detections"],
                "consolidated_events": c["consolidated_events"],
                "alerts": len(c["alerts"]),
                "compression_ratio": round(
                    c["raw_detections"] / max(1, c["consolidated_events"]), 2
                ),
            }
        )
    exp2 = {
        "name": "Experiment 2: Raw Detection Count vs Consolidated Event Count",
        "total_raw_detections": total_raw,
        "total_consolidated_events": total_cons,
        "consolidation_reduction_pct": round((1.0 - total_cons / max(1, total_raw)) * 100.0, 1),
        "by_scenario": exp2_rows,
    }

    # Experiment 3: Loitering threshold sweep
    thresholds = [10.0, 20.0, 30.0, 45.0, 60.0]
    exp3_rows = [_compute_alert_metrics(scenarios, t) for t in thresholds]
    exp3 = {
        "name": "Experiment 3: Loitering Threshold Sweep",
        "results": exp3_rows,
    }

    return {
        "disclaimer": (
            "Synthetic benchmark metrics computed against deterministic ground-truth scenarios "
            "(12 scenarios, 134 frames). These do NOT represent real-world production CV accuracy."
        ),
        "experiment_1": exp1,
        "experiment_2": exp2,
        "experiment_3": exp3,
        "experiment_4_providers": {
            "status": "SKIPPED (no live external API credentials configured)",
            "note": "Configure Gemini, OpenAI, or Anthropic API keys to execute live provider latency/quality comparisons.",
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_all_experiments(), indent=2))
