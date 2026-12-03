"""Frame extraction and YOLO dataset generation."""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import cv2
import yaml

from bird_drone.common.types import AnnotationRecord, BoundingBox
from bird_drone.datasets.base import BaseDatasetAdapter


def extract_yolo_dataset(
    records: List[AnnotationRecord],
    video_to_split: Dict[str, str],
    adapters: Dict[str, BaseDatasetAdapter],
    output_base_dir: Path | str,
    stride: int = 5,
    include_background: bool = False,
    max_frames_per_video: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Extract frames at configurable strides and generate Ultralytics YOLO dataset.
    Organizes data separately by modality (RGB vs IR) into images/ and labels/.
    """
    out_base = Path(output_base_dir)

    # Group valid records by (dataset, modality, source_video_id, frame_index)
    frame_records: Dict[Tuple[str, str, str, int], List[AnnotationRecord]] = defaultdict(list)
    for r in records:
        if r.source_video_id not in video_to_split:
            continue
        # Only process recognized modalities and mapped binary classes
        if r.canonical_class_id is None and r.annotation_status != "target_absent":
            continue
        key = (r.dataset, r.modality, r.source_video_id, r.frame_index)
        frame_records[key].append(r)

    # Organize by video to apply stride and frame limits
    video_frames: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
    for (ds, mod, vid, f_idx) in frame_records.keys():
        video_frames[(ds, mod, vid)].append(f_idx)

    extracted_counts = defaultdict(lambda: defaultdict(int))
    generated_yamls = {}

    for (ds, mod, vid), f_indices in video_frames.items():
        split = video_to_split[vid]
        adapter = adapters.get(ds)
        if not adapter:
            continue

        sorted_frames = sorted(set(f_indices))
        # Apply stride
        sampled_frames = sorted_frames[::stride]
        if max_frames_per_video:
            sampled_frames = sampled_frames[:max_frames_per_video]

        mod_dir_name = mod.lower()  # 'rgb' or 'ir'
        mod_root = out_base / mod_dir_name
        img_dir = mod_root / "images" / split
        lbl_dir = mod_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for f_idx in sampled_frames:
            recs = frame_records[(ds, mod, vid, f_idx)]
            valid_boxes = [r for r in recs if r.annotation_status == "valid" and r.bbox is not None and r.canonical_class_id is not None]

            if not valid_boxes and not include_background:
                continue

            frame_res = adapter.get_frame(vid, f_idx)
            if not frame_res or not frame_res[0]:
                continue
            frame = frame_res[1]
            img_h, img_w = frame.shape[:2]

            stem = f"{vid}_f{f_idx:06d}"
            img_path = img_dir / f"{stem}.jpg"
            lbl_path = lbl_dir / f"{stem}.txt"

            # Write image
            cv2.imwrite(str(img_path), frame)

            # Write YOLO label lines: <class_id> <cx> <cy> <nw> <nh>
            lines = []
            for r in valid_boxes:
                cx, cy, nw, nh = r.bbox.to_yolo(img_w, img_h)
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                nw = max(0.0, min(1.0, nw))
                nh = max(0.0, min(1.0, nh))
                lines.append(f"{r.canonical_class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            extracted_counts[mod_dir_name][split] += 1

    # Generate dataset.yaml for each modality
    for mod_name in extracted_counts.keys():
        mod_root = out_base / mod_name
        yaml_content = {
            "path": str(mod_root.resolve()).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {
                0: "bird",
                1: "drone"
            }
        }
        yaml_path = mod_root / "dataset.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_content, f, sort_keys=False)
        generated_yamls[mod_name] = str(yaml_path)

    return {
        "extracted_counts": {k: dict(v) for k, v in extracted_counts.items()},
        "dataset_yamls": generated_yamls,
    }
