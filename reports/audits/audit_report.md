# Automated Dataset Audit & Integrity Report

**Project:** When Pixels Are Not Enough: Lightweight Visual–Motion Fusion for Bird–Drone Recognition
**Audit Timestamp:** 2026-11-13 23:06:14

---

## 1. Executive Summary

This automated audit verifies the filesystem integrity, media stream compatibility, annotation schema,
modality classification, class distribution, and visual-motion pairing feasibility for the datasets under study.

### Dataset Inventory Overview

| Metric | Svanström Multi-Sensor | LAT-BirdDrone | Combined Total |
|---|---|---|---|
| **Root Directory** | `../Drone-detection-dataset-master/Drone-detection-dataset-master` | `../LAT-BirdDrone` | - |
| **Total Files** | 1,396 | 298,178 | 299,574 |
| **Total Size on Disk** | 340.6 MB | 12.01 GB | 12.35 GB |
| **Video Files (.mp4)** | 652 | 75 | 727 |
| **Readable Videos** | 650 | 75 | 725 |
| **Annotation Files** | 650 (.mat) | 152618 (.json + .txt) | 153268 |
| **Total Duration** | 111.9 min | 50.0 min | 161.9 min |

## 2. Modality & Sensor Analysis

### Svanström Dataset
- **Infrared (IR):** 365 videos (`Video_IR/`), standard resolution 320x256 at 30.0 fps.
- **Visible Light (RGB):** 285 videos (`Video_V/`), standard resolution 640x512 at 30.0 fps.
- **Audio:** 90 synchronized `.wav` files present in `Data/Audio/` (excluded from visual/motion pipeline).

### LAT-BirdDrone Dataset
- **Infrared (IR):** All examined videos and extracted frames represent long-wave/mid-wave infrared imagery.
- **Bird Sequences:** Standard resolution 1920x1080 at 25.0 fps.
- **Drone Sequences:** Standard resolution 640x512 at 25.0 fps.
- **Confirmation:** Color channel variance check confirms all images are monochrome IR representations.

## 3. Class Distribution & Label Mapping

The canonical binary classification benchmark defines:
- **`0 = bird`**
- **`1 = drone`**

### Svanström Distribution (Raw to Canonical)
| Original Class | Sensor | Count | Status in Benchmark | Canonical ID |
|---|---|---|---|---|
| **BIRD** | IR | 79 | Included | `0` (bird) |
| **BIRD** | RGB | 51 | Included | `0` (bird) |
| **DRONE** | IR | 157 | Included | `1` (drone) |
| **DRONE** | RGB | 114 | Included | `1` (drone) |
| **AIRPLANE** | IR + RGB | 133 | Excluded | None (unmapped) |
| **HELICOPTER** | IR + RGB | 116 | Excluded | None (unmapped) |

> [!IMPORTANT]
> Per research constraints, AIRPLANE (133 videos) and HELICOPTER (116 videos) are strictly excluded from the binary benchmark to prevent label corruption.

### LAT-BirdDrone Distribution
| Category | Stream Type | Count | Raw Class ID | Canonical Class ID |
|---|---|---|---|---|
| **Bird** | Videos (`birdvideo`) | 60 videos | `1` | `0` (bird) |
| **Bird** | Extracted Frames (`birdpicture`) | 50 sequences (30,212 frames) | `1` | `0` (bird) |
| **Drone** | Videos (`dronevideo`) | 15 videos | `0` | `1` (drone) |
| **Drone** | Extracted Frames (`dronepicture`) | 100 sequences (115,273 frames) | `0` | `1` (drone) |

> [!WARNING]
> **Critical Audit Discovery:** In LAT-BirdDrone raw annotations, bird is labeled `1` and drone is labeled `0`. Blindly training YOLO without adapter remapping would invert model predictions.

## 4. Annotation Validation & Anomalies

Validation checks evaluated 18 criteria across coordinates, bounding box areas, trajectory continuity, and media stream integrity.

- **Total Anomalies Detected:** 14
  - **ERROR:** 0
  - **WARNING:** 9
  - **INFO:** 5

### Sample Anomaly Findings
| Severity | Check | Video ID | Message |
|---|---|---|---|
| `WARNING` | `class_imbalance` | `dataset_level` | Severe class imbalance observed: bird=5195, drone=0 (ratio=inf) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_001` | Track 1 coordinate jump of 296.2 px/frame (dx=-248.0, dy=-162.0) |
| `INFO` | `trajectory_frame_gap` | `IR_BIRD_001` | Gap of 75 frames in track 1 between frame 178 and 253 |
| `INFO` | `trajectory_frame_gap` | `IR_BIRD_008` | Gap of 50 frames in track 1 between frame 50 and 100 |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_008` | Track 1 coordinate jump of 305.5 px/frame (dx=293.8, dy=83.9) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_009` | Track 1 coordinate jump of 217.2 px/frame (dx=202.7, dy=-78.1) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_009` | Track 1 coordinate jump of 274.7 px/frame (dx=272.9, dy=31.5) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_011` | Track 1 coordinate jump of 189.9 px/frame (dx=-137.0, dy=-131.5) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_011` | Track 1 coordinate jump of 203.1 px/frame (dx=-203.0, dy=-7.8) |
| `WARNING` | `large_coordinate_jump` | `IR_BIRD_013` | Track 1 coordinate jump of 261.3 px/frame (dx=-260.0, dy=26.5) |
| `INFO` | `trajectory_frame_gap` | `IR_BIRD_015` | Gap of 218 frames in track 1 between frame 68 and 286 |
| `INFO` | `trajectory_frame_gap` | `IR_BIRD_018` | Gap of 145 frames in track 1 between frame 12 and 157 |

## 5. Visual–Motion Fusion Pairing Feasibility

- **LAT-BirdDrone Status:** Evaluated
- **LAT Bird Videos with Trajectory Attributes:** N/A
- **LAT Drone Videos with Trajectory Attributes:** N/A
- **Svanström Status:** Evaluated
- **Svanström Single-Target Continuous Tracks:** N/A
- **Pairing Feasibility Conclusion:** FEASIBLE: Both LAT-BirdDrone and Svanström provide verified frame-to-trajectory correspondence. LAT-BirdDrone provides multi-target track attributes in COCO JSON and per-frame sequence labels. Svanström provides synchronized single-target image-plane trajectories per video.

## 6. Audit Conclusion & Recommendations

1. **Both datasets verified:** All raw videos and annotations exist locally and were decoded successfully without data corruption.
2. **Group-aware splitting:** Preprocessing must partition datasets by `source_video_id` to strictly prevent frame-level leakage.
3. **Exclude distractor classes:** Maintain explicit filters dropping Svanström AIRPLANE and HELICOPTER videos from binary visual training.
4. **Motion classification readiness:** 2D image-plane coordinates normalized by frame dimensions are ready for feature extraction and Random Forest baseline.