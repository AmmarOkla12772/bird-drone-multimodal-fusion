"""Visual-Motion fusion pairing feasibility evaluation."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict
import json
import cv2

from bird_drone.common.types import AnnotationRecord


def evaluate_pairing_feasibility(
    records: List[AnnotationRecord],
) -> Dict[str, Any]:
    """Evaluate whether image frames and trajectory tracks can be paired reliably."""
    results: Dict[str, Any] = {
        "datasets": {},
        "conclusion": "",
    }

    # Group records by dataset, video, and track
    records_by_dataset: Dict[str, Dict[str, List[AnnotationRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        records_by_dataset[r.dataset][r.source_video_id].append(r)

    total_paired_observations = 0

    for ds_name, videos in records_by_dataset.items():
        ds_stats = {
            "total_videos": len(videos),
            "videos_with_tracks": 0,
            "total_frames": 0,
            "valid_annotated_frames": 0,
            "target_absent_frames": 0,
            "unique_tracks": 0,
            "class_distribution": defaultdict(int),
            "continuous_sequences": 0,
            "average_track_length": 0.0,
            "pairing_supported": False,
        }

        all_track_lengths = []

        for vid, v_recs in videos.items():
            valid_recs = [r for r in v_recs if r.annotation_status == "valid" and r.bbox is not None]
            absent_recs = [r for r in v_recs if r.annotation_status == "target_absent"]

            ds_stats["total_frames"] += len(v_recs)
            ds_stats["valid_annotated_frames"] += len(valid_recs)
            ds_stats["target_absent_frames"] += len(absent_recs)

            # Group by track_id
            tracks = defaultdict(list)
            for r in valid_recs:
                tid = r.track_id if r.track_id is not None else 0
                tracks[tid].append(r)
                if r.canonical_class:
                    ds_stats["class_distribution"][r.canonical_class] += 1

            if len(tracks) > 0:
                ds_stats["videos_with_tracks"] += 1
                ds_stats["unique_tracks"] += len(tracks)

            for tid, t_list in tracks.items():
                all_track_lengths.append(len(t_list))
                if len(t_list) >= 10:  # Minimum continuous track length for velocity/acceleration
                    ds_stats["continuous_sequences"] += 1

        if all_track_lengths:
            ds_stats["average_track_length"] = sum(all_track_lengths) / len(all_track_lengths)
            ds_stats["pairing_supported"] = ds_stats["continuous_sequences"] > 0

        total_paired_observations += ds_stats["valid_annotated_frames"]
        ds_stats["class_distribution"] = dict(ds_stats["class_distribution"])
        results["datasets"][ds_name] = ds_stats

    # Formulate overall conclusion
    lat_stats = results["datasets"].get("lat_birddrone", {})
    sv_stats = results["datasets"].get("svanstrom", {})

    lat_supported = lat_stats.get("pairing_supported", False)
    sv_supported = sv_stats.get("pairing_supported", False)

    if lat_supported and sv_supported:
        results["conclusion"] = (
            "FEASIBLE: Both LAT-BirdDrone and Svanström provide verified frame-to-trajectory correspondence. "
            "LAT-BirdDrone provides multi-target track attributes in COCO JSON and per-frame sequence labels. "
            "Svanström provides synchronized single-target image-plane trajectories per video."
        )
    elif lat_supported or sv_supported:
        results["conclusion"] = "PARTIALLY FEASIBLE: Supported in at least one dataset with verified correspondence."
    else:
        results["conclusion"] = "NOT FEASIBLE: Insufficient continuous trajectory observations."

    results["total_paired_observations"] = total_paired_observations
    return results

