from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from simulation.scenarios import ScenarioSpec, SyntheticFrame, build_all_scenarios

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_dataset.json"
)


def generate_full_dataset(
    export_path: Path | None = None,
) -> tuple[list[ScenarioSpec], list[SyntheticFrame]]:
    """Build all 12 deterministic scenarios (134 total frames) and optionally export JSON."""
    scenarios = build_all_scenarios()
    all_frames: list[SyntheticFrame] = [
        frame for scenario in scenarios for frame in scenario.frames
    ]

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "dataset_name": "FlytBase Sentinel Synthetic Monitoring Dataset",
            "input_source": "synthetic",
            "disclaimer": (
                "All frames, telemetry, detections, and ground-truth events in this dataset "
                "are synthetically generated for deterministic testing and demonstration. "
                "They do not represent real-world video inference."
            ),
            "scenario_count": len(scenarios),
            "total_frames": len(all_frames),
            "scenarios": [s.model_dump(mode="json") for s in scenarios],
        }
        with export_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return scenarios, all_frames


if __name__ == "__main__":
    scenarios, frames = generate_full_dataset(DEFAULT_DATASET_PATH)
    print(f"Generated {len(scenarios)} scenarios and {len(frames)} frames -> {DEFAULT_DATASET_PATH}")
