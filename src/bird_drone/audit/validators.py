"""Comprehensive validation rules for datasets, annotations, and trajectories."""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from collections import defaultdict, Counter
import math

from bird_drone.common.types import AnnotationRecord, ValidationAnomaly, BoundingBox
from bird_drone.datasets.base import BaseDatasetAdapter


def run_validation_checks(
    records: List[AnnotationRecord],
    adapter: Optional[BaseDatasetAdapter] = None
) -> List[ValidationAnomaly]:
    """Execute all Stage 6 validation checks on annotation records."""
    anomalies: List[ValidationAnomaly] = []

    if not records:
        anomalies.append(ValidationAnomaly(
            severity="WARNING",
            check_id=1,
            check_name="empty_records",
            dataset=adapter.name if adapter else "unknown",
            source_video_id="",
            message="No annotation records provided for validation."
        ))
        return anomalies

    dataset_name = records[0].dataset if records else "unknown"

    # Group by video
    records_by_video: Dict[str, List[AnnotationRecord]] = defaultdict(list)
    class_counter = Counter()

    for r in records:
        records_by_video[r.source_video_id].append(r)
        if r.canonical_class:
            class_counter[r.canonical_class] += 1
        else:
            class_counter[f"unmapped_{r.original_class}"] += 1

    # Check 18: Class distribution / imbalance check
    total_valid = sum(1 for r in records if r.annotation_status == "valid")
    if total_valid > 0:
        bird_count = sum(1 for r in records if r.canonical_class == "bird" and r.annotation_status == "valid")
        drone_count = sum(1 for r in records if r.canonical_class == "drone" and r.annotation_status == "valid")
        ratio = (bird_count / max(1, drone_count)) if drone_count > 0 else float("inf")
        if ratio > 10.0 or ratio < 0.1:
            anomalies.append(ValidationAnomaly(
                severity="WARNING",
                check_id=18,
                check_name="class_imbalance",
                dataset=dataset_name,
                source_video_id="dataset_level",
                message=f"Severe class imbalance observed: bird={bird_count}, drone={drone_count} (ratio={ratio:.2f})"
            ))

    # Per-video and per-record checks
    for vid, vid_records in records_by_video.items():
        # Sort by frame index
        sorted_records = sorted(vid_records, key=lambda x: x.frame_index)

        # Track uniqueness check (Check 10: duplicate records)
        seen_keys = set()
        tracks: Dict[int, List[AnnotationRecord]] = defaultdict(list)

        for rec in sorted_records:
            # Check 4: Invalid / unmapped class identifiers
            if rec.annotation_status == "unmapped_class" or (rec.canonical_class is None and rec.annotation_status != "target_absent"):
                anomalies.append(ValidationAnomaly(
                    severity="INFO",
                    check_id=4,
                    check_name="unmapped_class_id",
                    dataset=rec.dataset,
                    source_video_id=rec.source_video_id,
                    frame_index=rec.frame_index,
                    message=f"Class '{rec.original_class}' is excluded or unmapped in binary benchmark."
                ))

            # If target is absent, skip box geometry checks
            if rec.annotation_status == "target_absent" or rec.bbox is None:
                continue

            box = rec.bbox

            # Check 7: NaN / Inf coordinates
            for val, name in [(box.x, 'x'), (box.y, 'y'), (box.w, 'w'), (box.h, 'h')]:
                if math.isnan(val) or math.isinf(val):
                    anomalies.append(ValidationAnomaly(
                        severity="ERROR",
                        check_id=7,
                        check_name="nan_or_inf_coordinate",
                        dataset=rec.dataset,
                        source_video_id=rec.source_video_id,
                        frame_index=rec.frame_index,
                        message=f"Coordinate {name} is NaN or Inf ({val})"
                    ))

            # Check 5: Non-positive dimensions
            if box.w <= 0 or box.h <= 0:
                anomalies.append(ValidationAnomaly(
                    severity="ERROR",
                    check_id=5,
                    check_name="non_positive_dimension",
                    dataset=rec.dataset,
                    source_video_id=rec.source_video_id,
                    frame_index=rec.frame_index,
                    message=f"Bounding box has non-positive dimensions: w={box.w}, h={box.h}"
                ))

            # Check 6: Out of bounds
            if rec.image_width and rec.image_height:
                if box.x_min < -1.0 or box.y_min < -1.0 or box.x_max > (rec.image_width + 1.0) or box.y_max > (rec.image_height + 1.0):
                    anomalies.append(ValidationAnomaly(
                        severity="WARNING",
                        check_id=6,
                        check_name="bbox_out_of_bounds",
                        dataset=rec.dataset,
                        source_video_id=rec.source_video_id,
                        frame_index=rec.frame_index,
                        message=f"Box [{box.x:.1f}, {box.y:.1f}, {box.w:.1f}, {box.h:.1f}] exceeds bounds ({rec.image_width}x{rec.image_height})"
                    ))

            # Check 8: Suspiciously tiny or huge box
            if box.area < 4.0:
                anomalies.append(ValidationAnomaly(
                    severity="WARNING",
                    check_id=8,
                    check_name="suspiciously_tiny_box",
                    dataset=rec.dataset,
                    source_video_id=rec.source_video_id,
                    frame_index=rec.frame_index,
                    message=f"Box area is extremely small: {box.area:.1f} px^2"
                ))
            elif rec.image_width and rec.image_height:
                img_area = rec.image_width * rec.image_height
                if box.area > (0.85 * img_area):
                    anomalies.append(ValidationAnomaly(
                        severity="WARNING",
                        check_id=8,
                        check_name="suspiciously_large_box",
                        dataset=rec.dataset,
                        source_video_id=rec.source_video_id,
                        frame_index=rec.frame_index,
                        message=f"Box occupies {box.area / img_area * 100:.1f}% of frame area"
                    ))

            # Check 10: Duplicate records
            dedup_key = (rec.frame_index, rec.track_id, round(box.x, 1), round(box.y, 1))
            if dedup_key in seen_keys:
                anomalies.append(ValidationAnomaly(
                    severity="WARNING",
                    check_id=10,
                    check_name="duplicate_annotation_record",
                    dataset=rec.dataset,
                    source_video_id=rec.source_video_id,
                    frame_index=rec.frame_index,
                    message=f"Duplicate annotation record found at frame {rec.frame_index}"
                ))
            seen_keys.add(dedup_key)

            # Collect for trajectory checks
            tid = rec.track_id if rec.track_id is not None else 0
            tracks[tid].append(rec)

        # Trajectory checks per track
        for tid, track_records in tracks.items():
            if len(track_records) < 2:
                continue

            for i in range(1, len(track_records)):
                prev = track_records[i - 1]
                curr = track_records[i]

                # Check 11: Inconsistent timestamps / non-monotonic frame indices
                if curr.frame_index < prev.frame_index:
                    anomalies.append(ValidationAnomaly(
                        severity="ERROR",
                        check_id=11,
                        check_name="non_monotonic_frames",
                        dataset=curr.dataset,
                        source_video_id=curr.source_video_id,
                        frame_index=curr.frame_index,
                        message=f"Frame indices not monotonic: {prev.frame_index} -> {curr.frame_index}"
                    ))

                if (prev.timestamp_seconds is not None and curr.timestamp_seconds is not None and
                        curr.timestamp_seconds < prev.timestamp_seconds):
                    anomalies.append(ValidationAnomaly(
                        severity="ERROR",
                        check_id=11,
                        check_name="non_monotonic_timestamps",
                        dataset=curr.dataset,
                        source_video_id=curr.source_video_id,
                        frame_index=curr.frame_index,
                        message=f"Timestamps not monotonic: {prev.timestamp_seconds:.3f}s -> {curr.timestamp_seconds:.3f}s"
                    ))

                # Check 12: Missing trajectory frames / large gap in single track
                frame_gap = curr.frame_index - prev.frame_index
                if frame_gap > 30:  # > 1 second at 30fps
                    anomalies.append(ValidationAnomaly(
                        severity="INFO",
                        check_id=12,
                        check_name="trajectory_frame_gap",
                        dataset=curr.dataset,
                        source_video_id=curr.source_video_id,
                        frame_index=curr.frame_index,
                        message=f"Gap of {frame_gap} frames in track {tid} between frame {prev.frame_index} and {curr.frame_index}"
                    ))

                # Check 15: Suspicious coordinate jump
                if prev.bbox and curr.bbox:
                    dx = curr.bbox.center_x - prev.bbox.center_x
                    dy = curr.bbox.center_y - prev.bbox.center_y
                    dist = math.hypot(dx, dy)
                    dt = max(1, frame_gap)
                    speed_px = dist / dt

                    # If centroid jumps > 150 px in a single frame
                    if speed_px > 150.0:
                        anomalies.append(ValidationAnomaly(
                            severity="WARNING",
                            check_id=15,
                            check_name="large_coordinate_jump",
                            dataset=curr.dataset,
                            source_video_id=curr.source_video_id,
                            frame_index=curr.frame_index,
                            message=f"Track {tid} coordinate jump of {speed_px:.1f} px/frame (dx={dx:.1f}, dy={dy:.1f})"
                        ))

    return anomalies

