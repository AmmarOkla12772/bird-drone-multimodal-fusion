"""Target object crop extraction with uniform causal sampling across video durations."""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import cv2
import numpy as np
import pandas as pd

from bird_drone.common.types import AnnotationRecord
from bird_drone.datasets.base import BaseDatasetAdapter


def extract_crops(
    records: List[AnnotationRecord],
    video_to_split: Dict[str, str],
    adapters: Dict[str, BaseDatasetAdapter],
    output_dir: Path | str,
    padding_factor: float = 0.15,
    target_size: Tuple[int, int] = (128, 128),
    stride: int = 5,
    max_crops_per_video: Optional[int] = 10,
    causal_keys: Optional[Set[Tuple[str, int, int]]] = None,
) -> Dict[str, Any]:
    """
    Extract padded object crops uniformly across each video's duration.
    When `causal_keys` is provided, only frames that possess an exact causal past
    kinematic window are eligible, guaranteeing zero future lookahead leakage in fusion.
    Opens each video file once for high-throughput frame reading.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Filter for valid boxes in partitioned videos
    valid_records = [
        r for r in records
        if r.source_video_id in video_to_split
        and r.annotation_status == "valid"
        and r.bbox is not None
        and r.canonical_class is not None
    ]

    if causal_keys is not None:
        valid_records = [
            r for r in valid_records
            if (r.source_video_id, r.track_id if r.track_id is not None else 0, r.frame_index) in causal_keys
        ]

    # Group by video
    by_video: Dict[str, List[AnnotationRecord]] = {}
    for r in valid_records:
        by_video.setdefault(r.source_video_id, []).append(r)

    manifest_rows = []
    class_counts: Dict[str, int] = {}

    for vid in sorted(by_video.keys()):
        v_recs = by_video[vid]
        split = video_to_split[vid]
        sorted_recs = sorted(v_recs, key=lambda x: (x.frame_index, x.track_id or 0))
        strided_recs = sorted_recs[::stride]
        if not strided_recs:
            strided_recs = sorted_recs

        # Sample evenly across the full temporal span of the video
        if max_crops_per_video and len(strided_recs) > max_crops_per_video:
            indices = np.linspace(0, len(strided_recs) - 1, max_crops_per_video, dtype=int)
            sampled_recs = [strided_recs[i] for i in indices]
        else:
            sampled_recs = strided_recs

        adapter = adapters.get(sampled_recs[0].dataset)
        if not adapter:
            continue

        v_path = adapter.get_video_path(vid)
        if not v_path or not v_path.exists():
            continue

        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            continue

        # Cache decoded frames by frame_index to read multiple targets if present
        frame_cache: Dict[int, Any] = {}
        try:
            for rec in sampled_recs:
                f_idx = rec.frame_index
                if f_idx not in frame_cache:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        continue
                    frame_cache[f_idx] = frame
                else:
                    frame = frame_cache[f_idx]

                img_h, img_w = frame.shape[:2]
                box = rec.bbox
                pad_w = box.w * padding_factor
                pad_h = box.h * padding_factor

                x1 = max(0, int(round(box.x - pad_w)))
                y1 = max(0, int(round(box.y - pad_h)))
                x2 = min(img_w, int(round(box.x + box.w + pad_w)))
                y2 = min(img_h, int(round(box.y + box.h + pad_h)))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                resized_crop = cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)

                cls_name = rec.canonical_class
                cls_dir = out_path / split / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)

                tid = rec.track_id if rec.track_id is not None else 0
                filename = f"{vid}_f{f_idx:06d}_t{tid}.jpg"
                save_path = cls_dir / filename
                cv2.imwrite(str(save_path), resized_crop)

                manifest_rows.append({
                    "crop_path": str(save_path.resolve()).replace("\\", "/"),
                    "relative_path": f"{split}/{cls_name}/{filename}",
                    "dataset": rec.dataset,
                    "modality": rec.modality,
                    "split": split,
                    "class_name": cls_name,
                    "canonical_class_id": rec.canonical_class_id,
                    "source_video_id": vid,
                    "frame_index": f_idx,
                    "timestamp_seconds": rec.timestamp_seconds,
                    "track_id": tid,
                    "original_box_x": box.x,
                    "original_box_y": box.y,
                    "original_box_w": box.w,
                    "original_box_h": box.h,
                    "original_box_area": box.area,
                    "image_width": img_w,
                    "image_height": img_h,
                })

                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        finally:
            cap.release()

    manifest_csv_path = out_path / "crops_manifest.csv"
    if manifest_rows:
        df_manifest = pd.DataFrame(manifest_rows)
        df_manifest.to_csv(manifest_csv_path, index=False)

    return {
        "total_crops": len(manifest_rows),
        "class_counts": class_counts,
        "manifest_path": str(manifest_csv_path),
    }
