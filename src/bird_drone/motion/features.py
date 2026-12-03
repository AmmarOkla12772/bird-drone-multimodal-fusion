"""Resolution-invariant kinematic feature extraction from contiguous 2D trajectories."""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import math
import numpy as np
import pandas as pd

from bird_drone.common.types import AnnotationRecord


FEATURE_NAMES = [
    "norm_mean_speed",
    "norm_std_speed",
    "norm_max_speed",
    "norm_min_speed",
    "norm_speed_cv",
    "norm_mean_accel",
    "norm_std_accel",
    "norm_max_accel",
    "norm_mean_jerk",
    "norm_std_jerk",
    "hover_fraction",
    "mean_turn_rate",
    "max_turn_rate",
    "std_turn_rate",
    "tortuosity_straightness",
    "vertical_to_horizontal_ratio",
    "flight_direction_consistency",
    "heading_entropy",
    "aspect_ratio_var_coef",
    "mean_area_change_rate",
    "std_area_change_rate",
]

# Speed thresholds in normalized FOV diagonals per second
_MIN_HEADING_SPEED_DIAG_S = 0.002   # Gated threshold to suppress stationary +-1px rounding jitter
_HOVER_SPEED_DIAG_S = 0.015         # Upper bound defining hovering / quasi-stationary flight


def _angle_diff(a1: float, a2: float) -> float:
    """Compute smallest unsigned angular difference between two angles in radians."""
    diff = (a1 - a2 + np.pi) % (2 * np.pi) - np.pi
    return float(abs(diff))


def _split_contiguous_segments(
    track_records: List[AnnotationRecord],
    max_frame_gap: int = 2,
    max_norm_jump: float = 0.35,
) -> List[List[AnnotationRecord]]:
    """
    Partition a sorted track into strictly contiguous unbroken sub-segments.
    Prevents finite differences across dropped frames or unlabelled ID switches.
    """
    valid = [r for r in track_records if r.annotation_status == "valid" and r.bbox is not None]
    if not valid:
        return []

    valid.sort(key=lambda r: r.frame_index)
    segments: List[List[AnnotationRecord]] = [[valid[0]]]

    for curr in valid[1:]:
        prev = segments[-1][-1]
        frame_gap = curr.frame_index - prev.frame_index

        # Drop duplicate same-frame records or split on temporal gaps
        if frame_gap == 0:
            continue
        if frame_gap > max_frame_gap:
            segments.append([curr])
            continue

        # Check for physically implausible teleport jump indicating an ID switch
        img_w = curr.image_width or prev.image_width or 640
        img_h = curr.image_height or prev.image_height or 480
        diag = max(1.0, math.hypot(img_w, img_h))
        dist = math.hypot(curr.bbox.center_x - prev.bbox.center_x, curr.bbox.center_y - prev.bbox.center_y)
        if (dist / diag) > max_norm_jump:
            segments.append([curr])
            continue

        segments[-1].append(curr)

    return segments


def _extract_segment_features(
    seg: List[AnnotationRecord],
    window_size: int = 10,
) -> List[Dict[str, Any]]:
    """Extract causal sliding-window kinematic features on a single unbroken segment."""
    if len(seg) <= window_size:
        return []

    # Fallback nominal FPS if timestamps absent
    raw_times = [r.timestamp_seconds for r in seg]
    if any(t is None for t in raw_times):
        fps = 25.0 if seg[0].dataset == "lat_birddrone" else 30.0
        times = np.array([r.frame_index / fps for r in seg], dtype=np.float64)
    else:
        times = np.array(raw_times, dtype=np.float64)

    dts = np.diff(times)
    if np.any(dts <= 0):
        # Reconstruct monotonically from frame_index
        fps = 25.0 if seg[0].dataset == "lat_birddrone" else 30.0
        times = np.array([r.frame_index / fps for r in seg], dtype=np.float64)
        dts = np.diff(times)
    dts[dts <= 0] = 1.0 / 30.0

    # Image diagonal normalization factor (isotropic, preserves aspect ratios & angles)
    img_w = seg[0].image_width or 640
    img_h = seg[0].image_height or 480
    img_diag = max(1.0, math.hypot(img_w, img_h))

    cx = np.array([r.bbox.center_x / img_diag for r in seg], dtype=np.float64)
    cy = np.array([r.bbox.center_y / img_diag for r in seg], dtype=np.float64)
    bw = np.array([r.bbox.w for r in seg], dtype=np.float64)
    bh = np.array([r.bbox.h for r in seg], dtype=np.float64)
    areas = bw * bh
    aspect_ratios = bw / np.maximum(bh, 1e-4)

    # First-order normalized velocity (FOV_diag / s)
    vx = np.diff(cx) / dts
    vy = np.diff(cy) / dts
    speeds = np.sqrt(vx**2 + vy**2)

    # Second-order normalized acceleration (FOV_diag / s^2)
    accel_dts = np.maximum(dts[1:], 1e-4)
    ax = np.diff(vx) / accel_dts
    ay = np.diff(vy) / accel_dts
    accels = np.sqrt(ax**2 + ay**2)

    # Third-order normalized jerk (FOV_diag / s^3)
    jerk_dts = np.maximum(accel_dts[1:], 1e-4)
    jx = np.diff(ax) / jerk_dts
    jy = np.diff(ay) / jerk_dts
    jerks = np.sqrt(jx**2 + jy**2)

    # Smoothed velocity (2-step moving average) for stable heading & turn-rate estimates
    if len(vx) >= 2:
        vx_s = 0.5 * (vx[:-1] + vx[1:])
        vy_s = 0.5 * (vy[:-1] + vy[1:])
        spd_s = np.sqrt(vx_s**2 + vy_s**2)
        headings = np.arctan2(vy_s, vx_s)
        head_dts = dts[1:]
    else:
        vx_s, vy_s, spd_s = vx, vy, speeds
        headings = np.arctan2(vy, vx)
        head_dts = dts

    # Speed-gated angular turn rate (rad/s)
    turn_rates = np.zeros(max(0, len(headings) - 1), dtype=np.float64)
    turn_valid_mask = np.zeros(max(0, len(headings) - 1), dtype=bool)
    for i in range(1, len(headings)):
        if spd_s[i] >= _MIN_HEADING_SPEED_DIAG_S and spd_s[i - 1] >= _MIN_HEADING_SPEED_DIAG_S:
            turn_rates[i - 1] = _angle_diff(headings[i], headings[i - 1]) / max(head_dts[i], 1e-4)
            turn_valid_mask[i - 1] = True

    # Relative area change rate (1/s) - scale invariant
    area_changes = np.abs(np.diff(areas)) / (np.maximum(areas[:-1], 1e-4) * dts)

    feature_rows: List[Dict[str, Any]] = []
    # Causal sliding window [end_idx - window_size, end_idx] -> predicts frame seg[end_idx]
    for end_idx in range(window_size, len(seg)):
        start_idx = end_idx - window_size
        ref_record = seg[end_idx]

        win_speeds = speeds[start_idx:end_idx]

        a_start = max(0, start_idx)
        a_end = min(len(accels), end_idx - 1)
        win_accels = accels[a_start:a_end] if a_end > a_start else np.array([0.0])

        j_start = max(0, start_idx)
        j_end = min(len(jerks), end_idx - 2)
        win_jerks = jerks[j_start:j_end] if j_end > j_start else np.array([0.0])

        t_start = max(0, start_idx)
        t_end = min(len(turn_rates), end_idx - 2)
        if t_end > t_start:
            win_t_mask = turn_valid_mask[t_start:t_end]
            win_turns = turn_rates[t_start:t_end][win_t_mask] if np.any(win_t_mask) else np.array([0.0])
        else:
            win_turns = np.array([0.0])

        win_ar = aspect_ratios[start_idx:end_idx + 1]
        win_dareas = area_changes[start_idx:end_idx]

        # Straightness / Tortuosity ratio (scale-invariant)
        net_disp = math.hypot(cx[end_idx] - cx[start_idx], cy[end_idx] - cy[start_idx])
        step_dists = np.sqrt(np.diff(cx[start_idx:end_idx + 1])**2 + np.diff(cy[start_idx:end_idx + 1])**2)
        cum_path = float(np.sum(step_dists))
        straightness = float(net_disp / cum_path) if cum_path > 1e-5 else 1.0

        # Vertical vs horizontal speed ratio
        win_vx = np.abs(vx[start_idx:end_idx])
        win_vy = np.abs(vy[start_idx:end_idx])
        vh_ratio = float(np.mean(win_vy) / (np.mean(win_vx) + 1e-6))

        # Heading consistency & entropy (over moving frames where heading is well-defined)
        h_start = max(0, start_idx)
        h_end = min(len(headings), end_idx - 1)
        if h_end > h_start:
            win_h = headings[h_start:h_end]
            win_spd_s = spd_s[h_start:h_end]
            active_mask = win_spd_s >= _MIN_HEADING_SPEED_DIAG_S
            active_h = win_h[active_mask] if np.any(active_mask) else win_h
        else:
            active_h = np.array([0.0])

        dir_consistency = float(math.hypot(np.mean(np.cos(active_h)), np.mean(np.sin(active_h))))
        hist, _ = np.histogram(active_h, bins=8, range=(-np.pi, np.pi))
        prob = hist / max(1, int(np.sum(hist)))
        prob = prob[prob > 0]
        heading_entropy = float(-np.sum(prob * np.log2(prob)))

        # Aspect ratio temporal oscillation (wingbeat cue)
        mean_ar = float(np.mean(win_ar))
        std_ar = float(np.std(win_ar))
        ar_var_coef = float(std_ar / (mean_ar + 1e-5))

        mean_spd = float(np.mean(win_speeds))
        std_spd = float(np.std(win_speeds))
        speed_cv = float(std_spd / (mean_spd + 1e-5))
        hover_fraction = float(np.mean(win_speeds < _HOVER_SPEED_DIAG_S))

        feature_rows.append({
            "source_video_id": ref_record.source_video_id,
            "frame_index": ref_record.frame_index,
            "timestamp_seconds": ref_record.timestamp_seconds,
            "track_id": ref_record.track_id if ref_record.track_id is not None else 0,
            "canonical_class": ref_record.canonical_class,
            "canonical_class_id": ref_record.canonical_class_id,
            "dataset": ref_record.dataset,
            "modality": ref_record.modality,
            "norm_mean_speed": mean_spd,
            "norm_std_speed": std_spd,
            "norm_max_speed": float(np.max(win_speeds)),
            "norm_min_speed": float(np.min(win_speeds)),
            "norm_speed_cv": speed_cv,
            "norm_mean_accel": float(np.mean(win_accels)),
            "norm_std_accel": float(np.std(win_accels)),
            "norm_max_accel": float(np.max(win_accels)),
            "norm_mean_jerk": float(np.mean(win_jerks)),
            "norm_std_jerk": float(np.std(win_jerks)),
            "hover_fraction": hover_fraction,
            "mean_turn_rate": float(np.mean(win_turns)),
            "max_turn_rate": float(np.max(win_turns)),
            "std_turn_rate": float(np.std(win_turns)),
            "tortuosity_straightness": straightness,
            "vertical_to_horizontal_ratio": vh_ratio,
            "flight_direction_consistency": dir_consistency,
            "heading_entropy": heading_entropy,
            "aspect_ratio_var_coef": ar_var_coef,
            "mean_area_change_rate": float(np.mean(win_dareas)),
            "std_area_change_rate": float(np.std(win_dareas)),
        })

    return feature_rows


def extract_trajectory_features(
    track_records: List[AnnotationRecord],
    window_size: int = 10,
    min_track_length: int = 5,
    max_frame_gap: int = 2,
) -> List[Dict[str, Any]]:
    """
    Extract resolution-invariant sliding-window kinematic features across contiguous segments.

    Args:
        track_records: List of AnnotationRecord for a single track.
        window_size: Causal sliding window length in frames.
        min_track_length: Minimum segment length required.
        max_frame_gap: Maximum allowed frame gap before splitting segment.

    Returns:
        List of feature dictionaries aligned causally to the window end frame.
    """
    segments = _split_contiguous_segments(track_records, max_frame_gap=max_frame_gap)
    all_rows: List[Dict[str, Any]] = []
    for seg in segments:
        if len(seg) >= max(window_size + 1, min_track_length):
            all_rows.extend(_extract_segment_features(seg, window_size=window_size))
    return all_rows


def extract_dataset_motion_features(
    records: List[AnnotationRecord],
    video_to_split: Dict[str, str],
    window_size: int = 10,
    stride: int = 2,
) -> pd.DataFrame:
    """
    Extract sliding window kinematic features across all videos in a partitioned dataset.
    """
    tracks: Dict[Tuple[str, int], List[AnnotationRecord]] = {}
    for r in records:
        if r.source_video_id not in video_to_split:
            continue
        if r.annotation_status != "valid" or r.bbox is None or r.canonical_class is None:
            continue
        tid = r.track_id if r.track_id is not None else 0
        key = (r.source_video_id, tid)
        if key not in tracks:
            tracks[key] = []
        tracks[key].append(r)

    all_rows = []
    for (vid, tid), track_recs in tracks.items():
        split = video_to_split[vid]
        feat_rows = extract_trajectory_features(track_recs, window_size=window_size)
        sampled_rows = feat_rows[::stride]
        for row in sampled_rows:
            row["split"] = split
            all_rows.append(row)

    if not all_rows:
        return pd.DataFrame()

    return pd.DataFrame(all_rows)
