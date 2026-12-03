"""Dataset discovery and media inspection scanner."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import Counter
import cv2

from bird_drone.common.types import DatasetInventorySummary, ValidationAnomaly


def scan_directory(
    root_path: Path | str,
    dataset_name: str = "Generic",
    deep_video_check: bool = False,
    video_limit: Optional[int] = None
) -> DatasetInventorySummary:
    """Recursively scan directory and inventory media files, annotations, and sizes."""
    p_root = Path(root_path)
    summary = DatasetInventorySummary(
        dataset_name=dataset_name,
        root_path=str(p_root),
    )

    if not p_root.exists():
        summary.anomalies.append(ValidationAnomaly(
            severity="ERROR",
            check_id=1,
            check_name="directory_not_found",
            dataset=dataset_name,
            source_video_id="",
            message=f"Root directory does not exist: {p_root}"
        ))
        return summary

    file_exts = Counter()
    total_size = 0
    all_files: List[Path] = []

    for item in p_root.rglob("*"):
        if item.is_file():
            all_files.append(item)
            ext = item.suffix.lower()
            file_exts[ext] += 1
            try:
                total_size += item.stat().st_size
            except OSError:
                pass

    summary.total_files = len(all_files)
    summary.total_size_bytes = total_size
    summary.file_extensions = dict(file_exts)
    summary.video_count = file_exts.get(".mp4", 0) + file_exts.get(".avi", 0) + file_exts.get(".mov", 0)
    summary.image_count = (
        file_exts.get(".jpg", 0) + file_exts.get(".jpeg", 0) +
        file_exts.get(".png", 0) + file_exts.get(".bmp", 0)
    )
    summary.annotation_file_count = (
        file_exts.get(".mat", 0) + file_exts.get(".json", 0) +
        file_exts.get(".txt", 0) + file_exts.get(".xml", 0)
    )

    if deep_video_check:
        video_paths = [
            f for f in all_files
            if f.suffix.lower() in [".mp4", ".avi", ".mov"]
        ]
        if video_limit:
            video_paths = video_paths[:video_limit]

        readable_cnt = 0
        dur_sum = 0.0
        res_counter = Counter()
        fps_counter = Counter()

        for vp in video_paths:
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                summary.corrupt_files.append(str(vp))
                summary.anomalies.append(ValidationAnomaly(
                    severity="ERROR",
                    check_id=16,
                    check_name="corrupt_video",
                    dataset=dataset_name,
                    source_video_id=vp.stem,
                    message=f"Failed to open video: {vp.name}"
                ))
            else:
                readable_cnt += 1
                fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                res_counter[f"{w}x{h}"] += 1
                fps_counter[f"{fps:.1f}"] += 1
                if fps > 0:
                    dur_sum += fc / fps
                cap.release()

        summary.readable_videos = readable_cnt
        summary.video_resolutions = dict(res_counter)
        summary.fps_distribution = dict(fps_counter)
        summary.total_duration_sec = dur_sum

    return summary

