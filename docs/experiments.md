# Experimentation & Evaluation Report

> **Important Disclaimer:** All metrics below are **synthetic benchmark metrics** computed deterministically against our 12 ground-truth scenarios (134 frames). They evaluate tracking continuity, event consolidation, rule correctness, and threshold sensitivity. They do **not** represent real-world field computer-vision accuracy.

---

## Experiment 1: Independent Frame Analysis vs. Cross-Frame Contextual Tracking

| Metric | Independent Frame Baseline | Stateful Contextual Tracking | Delta |
|---|---:|---:|---:|
| Events emitted | 127 | 26 | **−79.5%** |
| Alerts emitted | 19 | 6 | **−68.4%** |
| Processing time (134 frames) | 0.17 ms | 12.50 ms | +12.33 ms total (~0.09 ms/frame) |
| Detects loitering (`> 30s`) | No | **Yes** | Temporal capability added |
| Detects repeated vehicle entry | No | **Yes** | Cross-visit memory added |

**Takeaway:** Frame-by-frame analysis floods operators with redundant events and alerts while remaining blind to duration-based and revisit-based security threats. Stateful tracking cuts event volume by **79.5%** and alert volume by **68.4%** at sub-millisecond per-frame Python overhead.

---

## Experiment 2: Raw Detection Count vs. Consolidated Event Count

Across all 12 scenarios: **121 raw detections** consolidated into **26 lifecycle events** (**78.5% reduction**).

| Scenario | Name | Frames | Raw Detections | Consolidated Events | Alerts | Compression |
|---|---|---:|---:|---:|---:|---:|
| `SCN01` | Normal Vehicle Entry and Exit | 12 | 8 | 2 | 0 | 4.00× |
| `SCN02` | Repeated Vehicle Entry | 14 | 10 | 3 | 1 | 3.33× |
| `SCN03` | Person Entering Property | 10 | 7 | 2 | 0 | 3.50× |
| `SCN04` | Person Loitering Near Main Gate | 12 | 11 | 1 | 1 | 11.00× |
| `SCN05` | Person Entering Restricted Zone | 10 | 8 | 2 | 1 | 4.00× |
| `SCN06` | After-Hours Intrusion | 12 | 7 | 1 | 1 | 7.00× |
| `SCN07` | Simulated Smoke and Fire Emergency | 10 | 6 | 3 | 1 | 2.00× |
| `SCN08` | Normal Pedestrian Movement | 10 | 10 | 2 | 0 | 5.00× |
| `SCN09` | Multiple Vehicle Entry | 12 | 29 | 7 | 0 | 4.14× |
| `SCN10` | Invalid Telemetry Handling | 10 | 7 | 1 | 0 | 7.00× |
| `SCN11` | Missing Frame Sequence | 10 | 8 | 1 | 0 | 8.00× |
| `SCN12` | Temporary Occlusion and Reappearance | 12 | 10 | 1 | 1 | 10.00× |

**Bug fixes uncovered by running this experiment:**
1. **`SCN01` false positive fixed:** Returning to `Main Gate` with `direction="exit"` was initially counted as a second entry. `EntityTracker` was updated to ignore `direction == "exit"` when incrementing entry counts.
2. **`SCN07` duplicate emergency fixed:** Evaluating `EMERGENCY` across every entity in a smoke/fire frame initially generated 2 alerts (hazard + bystander). `SecurityRuleEngine` was updated to bind `EMERGENCY` strictly to `object_type == "hazard"`.

---

## Experiment 3: Loitering Threshold Sweep

| Threshold (s) | TP | FP | FN | Total Alerts | Precision | Recall | False Alert Rate | Duplicate Alert Rate | Avg ms/frame |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 6 | 0 | 0 | 6 | 1.000 | 1.000 | 0.000 | 0.000 | 0.060 |
| 20 | 6 | 0 | 0 | 6 | 1.000 | 1.000 | 0.000 | 0.000 | 0.060 |
| **30 (Default)** | **6** | **0** | **0** | **6** | **1.000** | **1.000** | **0.000** | **0.000** | **0.060** |
| 45 | 5 | 0 | 1 | 5 | 1.000 | 0.833 | 0.000 | 0.000 | 0.076 |
| 60 | 4 | 0 | 2 | 4 | 1.000 | 0.667 | 0.000 | 0.000 | 0.090 |

**Observation:** Raising the threshold to `45s` misses `SCN12` (44s occluded loiterer), and `60s` misses both `SCN12` (44s) and `SCN04` (50s). `30s` preserves `1.000` recall on synthetic scenarios while leaving ample headroom above normal pedestrian transits (`SCN03`, 10s at Main Gate). On noisier real-world footage, lower thresholds (`10s–20s`) increase false alarms from brief gate stops.

---

## Optional Experiment 4: External Provider Comparison
- **Status:** `SKIPPED (no live external API credentials configured)`
- Re-run when live `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` credentials are supplied.

---

## Real-Video Stress Test Findings (YOLO11n CPU + ByteTrack)

Tested across **3 real public sample videos** (Intel IoT DevKit, `1,620` native frames / `133.8s` total): `real_person_bicycle_car.mp4`, `real_car_detection.mp4`, and `real_people_detection.mp4`.

### 1. Sample-Rate Sweep (`conf=0.25`, `ms/frame` ≈ `124–171 ms` CPU)

| Video | `0.5 fps` (`predict`) | `1.0 fps` (`bytetrack`) | `2.0 fps` (`bytetrack`) | `4.0 fps` (`bytetrack`) |
|---|---:|---:|---:|---:|
| `real_person_bicycle_car.mp4` | 13 (`person:8, car:4, bicycle:1`) | **0** *(collapsed!)* | 20 (`person:10, car:10`, 4 IDs) | 33 (`person:21, car:9, bicycle:2, motorcycle:1`, 4 IDs) |
| `real_car_detection.mp4` | 1 (`car:1`) | **0** *(collapsed!)* | 1 (`car:1`, 1 ID) | 3 (`bus:1, car:2`, 2 IDs) |
| `real_people_detection.mp4` | 18 (`person:18`) | 9 (`person:9`, 4 IDs) | 54 (`person:54`, 7 IDs) | 68 (`person:68`, 6 IDs) |

**Real bug caught & fixed:** ByteTrack dropped to **0 detections at `1.0 fps`** on 2 of 3 real videos due to sparse box-overlap confirmation. Updated Mode B to use ByteTrack at **`>= 2.0 fps`** and automatically fall back to per-frame `predict()` below `2.0 fps`.

### 2. End-to-End LangGraph + Security Rules on Real Videos (`2.0 fps, conf=0.25`)

| Scenario | Video | Zone | Frames | Raw Dets | Events | Reduction | Alerts Triggered |
|---|---|---|---:|---:|---:|---:|---|
| `CAR_GATE` | `real_car_detection.mp4` | Main Gate (11:00) | 63 | 1 | 1 | 0.0% | 0 |
| `PPL_RZ_DAY` | `real_people_detection.mp4` | Restricted Zone (14:00) | 100 | 54 | 7 | **87.0%** | 7 × `HIGH RESTRICTED_ZONE_ACCESS` (1/entity) |
| `PBC_RZ_NIGHT` | `real_person_bicycle_car.mp4` | Restricted Zone (23:30) | 108 | 20 | 4 | **80.0%** | 1 × `CRITICAL AFTER_HOURS_INTRUSION` (`BT-1`, cars ignored) |
| `PPL_GATE_LOIT` | `real_people_detection.mp4` | Main Gate (15:00) | 100 | 54 | 7 | **87.0%** | 0 (no false loitering) |

**Additional real-world observations:**
- **Confidence sweep (`real_person_bicycle_car.mp4 @ 2.0 fps`):** `conf=0.15` (22 dets), `0.25` (20 dets), `0.35` (20 dets), `0.50` (19 dets). Sampling density mattered more than confidence threshold for catching the cyclist.
- **Misclassification / aerial domain gap:** Pretrained COCO `yolo11n.pt` briefly misclassified an overhead cyclist as `motorcycle` and a vehicle as `bus` at `4.0 fps`. Documented honestly as motivation for domain-specific fine-tuning in production.
- **Mode B usability fixes added:** Exposed **YOLO Confidence** slider (`0.15–0.75`, default `0.25`), **after-hours timestamp toggle (`23:30`)**, and `DatabaseManager.dispose()` for clean SQLite handle release on Windows.

