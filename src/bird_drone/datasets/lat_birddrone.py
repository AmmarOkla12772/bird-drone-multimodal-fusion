"""Adapter for LAT-BirdDrone Dataset.

Paper: M. Ke, X. Kang, Z. Zhang, L. Wang, G. Wang,
       'LAT-BirdDrone: A dedicated dataset for high-precision classification
       of low-altitude small target trajectories enhanced by hybrid neural networks',
       Data in Brief 64 (2026) 112333.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from collections import Counter
import re
import json
import cv2
import pandas as pd

from bird_drone.common.types import (
    DatasetInventorySummary,
    AnnotationRecord,
    ValidationAnomaly,
    BoundingBox,
)
from bird_drone.datasets.base import BaseDatasetAdapter


class LATBirdDroneDatasetAdapter(BaseDatasetAdapter):
    """Adapter for discovering, parsing, and validating LAT-BirdDrone dataset."""

    def __init__(self, root_dir: Path | str, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        super().__init__(root_dir, cfg)
        self.bird_dir = self.root_dir / cfg.get("bird_dir", "bird2025")
        self.drone_dir = self.root_dir / cfg.get("drone_dir", "drone2025")

        self.bird_video_dir = self.root_dir / cfg.get("bird_video_dir", "bird2025/birdvideo")
        self.bird_video_labels = self.root_dir / cfg.get("bird_video_labels", "bird2025/birdvideo/labels")
        self.bird_pic_images = self.root_dir / cfg.get("bird_picture_images", "bird2025/birdpicture/images")
        self.bird_pic_labels = self.root_dir / cfg.get("bird_picture_labels", "bird2025/birdpicture/labels")

        self.drone_video_dir = self.root_dir / cfg.get("drone_video_dir", "drone2025/dronevideo")
        self.drone_video_labels = self.root_dir / cfg.get("drone_video_labels", "drone2025/dronevideo/labels")
        self.drone_pic_images = self.root_dir / cfg.get("drone_picture_images", "drone2025/dronepicture/images")
        self.drone_pic_labels = self.root_dir / cfg.get("drone_picture_labels", "drone2025/dronepicture/labels")

        # Class ID mapping: in raw LAT, bird=1, drone=0.
        # Canonical target: bird=0, drone=1.
        self.raw_bird_id = cfg.get("classes", {}).get("bird_raw_id", 1)
        self.raw_drone_id = cfg.get("classes", {}).get("drone_raw_id", 0)

    def discover(self, deep_video_check: bool = False, video_limit: Optional[int] = None) -> DatasetInventorySummary:
        """Scan LAT-BirdDrone directories and summarize structure."""
        summary = DatasetInventorySummary(
            dataset_name="LAT-BirdDrone",
            root_path=str(self.root_dir),
        )

        if not self.root_dir.exists():
            summary.anomalies.append(ValidationAnomaly(
                severity="ERROR",
                check_id=1,
                check_name="missing_dataset_root",
                dataset="lat_birddrone",
                source_video_id="",
                message=f"Root directory does not exist: {self.root_dir}"
            ))
            return summary

        # Fast scan using os.walk
        import os
        file_exts = Counter()
        total_size = 0
        total_files = 0
        for root, _, files in os.walk(str(self.root_dir)):
            total_files += len(files)
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                file_exts[ext] += 1
                try:
                    total_size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass

        summary.total_files = total_files
        summary.total_size_bytes = total_size
        summary.file_extensions = dict(file_exts)
        summary.video_count = file_exts.get(".mp4", 0)
        summary.image_count = file_exts.get(".jpg", 0) + file_exts.get(".png", 0)
        summary.annotation_file_count = file_exts.get(".json", 0) + file_exts.get(".txt", 0)

        # Modality: all confirmed IR (infrared)
        summary.modalities = {"IR": summary.video_count}

        # Class breakdown from source video counts
        bird_vids = list(self.bird_video_dir.glob("*.mp4")) if self.bird_video_dir.exists() else []
        drone_vids = list(self.drone_video_dir.glob("*.mp4")) if self.drone_video_dir.exists() else []
        summary.class_counts = {
            "bird_videos": len(bird_vids),
            "drone_videos": len(drone_vids),
            "bird_picture_sequences": len(list(self.bird_pic_images.iterdir())) if self.bird_pic_images.exists() else 0,
            "drone_picture_sequences": len(list(self.drone_pic_images.iterdir())) if self.drone_pic_images.exists() else 0,
        }

        # Video inspection only if deep_video_check is requested
        readable_vids = 0
        total_dur = 0.0
        res_counter = Counter()
        fps_counter = Counter()

        if deep_video_check:
            vids_to_check = bird_vids + drone_vids
            if video_limit:
                vids_to_check = vids_to_check[:video_limit]

            for vp in vids_to_check:
                cap = cv2.VideoCapture(str(vp))
                if not cap.isOpened():
                    summary.corrupt_files.append(str(vp))
                    summary.anomalies.append(ValidationAnomaly(
                        severity="ERROR",
                        check_id=16,
                        check_name="unreadable_video",
                        dataset="lat_birddrone",
                        source_video_id=vp.stem,
                        message=f"Failed to open video: {vp.name}"
                    ))
                else:
                    readable_vids += 1
                    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    res_counter[f"{w}x{h}"] += 1
                    fps_counter[f"{fps:.1f}"] += 1
                    if fps > 0:
                        total_dur += fc / fps
                    cap.release()
        else:
            readable_vids = len(bird_vids) + len(drone_vids)
            summary.video_resolutions = {"1920x1080 (bird)": len(bird_vids), "640x512 (drone)": len(drone_vids)}
            summary.fps_distribution = {"25.0": len(bird_vids) + len(drone_vids)}
            # LAT videos average ~1000 frames at 25 fps (~40s each)
            summary.total_duration_sec = readable_vids * (1000.0 / 25.0)

        summary.readable_videos = readable_vids
        if deep_video_check:
            summary.video_resolutions = dict(res_counter)
            summary.fps_distribution = dict(fps_counter)
            summary.total_duration_sec = total_dur

        return summary

    def read_metadata(self) -> pd.DataFrame:
        """Construct recording metadata table for LAT-BirdDrone."""
        rows = []
        if self.bird_video_dir.exists():
            for vp in sorted(self.bird_video_dir.glob("*.mp4")):
                rows.append({
                    "video_id": vp.stem,
                    "class": "bird",
                    "canonical_class_id": 0,
                    "modality": "IR",
                    "file_path": str(vp),
                    "category_group": "birdvideo"
                })
        if self.drone_video_dir.exists():
            for vp in sorted(self.drone_video_dir.glob("*.mp4")):
                rows.append({
                    "video_id": vp.stem,
                    "class": "drone",
                    "canonical_class_id": 1,
                    "modality": "IR",
                    "file_path": str(vp),
                    "category_group": "dronevideo"
                })
        return pd.DataFrame(rows)

    def get_video_path(self, video_id: str) -> Optional[Path]:
        """Locate video by ID."""
        candidate_bird = self.bird_video_dir / f"{video_id}.mp4"
        if candidate_bird.exists():
            return candidate_bird
        candidate_drone = self.drone_video_dir / f"{video_id}.mp4"
        if candidate_drone.exists():
            return candidate_drone
        return None

    def _get_bird_coco_json(self, video_id: str) -> Optional[Path]:
        """Map bird video_id to its COCO JSON file."""
        if not self.bird_video_labels.exists():
            return None

        # Extract number: video_1 -> 1, video_828 -> 828
        m = re.search(r"video_(\d+)", video_id)
        if not m:
            return None
        num = m.group(1)

        # Search for matching folder
        for d in self.bird_video_labels.iterdir():
            if not d.is_dir():
                continue
            d_norm = d.name.replace("BIDR", "BIRD")
            if d_norm == f"BIRD-{num}-COCO" or d_norm.startswith(f"BIRD-{num}-"):
                jp = d / "annotations" / "instances_default.json"
                if jp.exists():
                    return jp
        return None

    def read_annotations(
        self,
        video_ids: Optional[List[str]] = None,
        limit_videos: Optional[int] = None
    ) -> List[AnnotationRecord]:
        """Parse annotations from bird COCO jsons and drone YOLO txt files."""
        records: List[AnnotationRecord] = []

        # 1. Parse bird annotations from COCO jsons
        bird_vids = sorted(self.bird_video_dir.glob("*.mp4")) if self.bird_video_dir.exists() else []
        drone_vids = sorted(self.drone_video_dir.glob("*.mp4")) if self.drone_video_dir.exists() else []

        selected_vids = []
        if video_ids:
            target_set = set(video_ids)
            selected_vids = [v for v in bird_vids + drone_vids if v.stem in target_set]
        else:
            selected_vids = bird_vids + drone_vids

        if limit_videos:
            selected_vids = selected_vids[:limit_videos]

        for vp in selected_vids:
            vid_id = vp.stem
            is_bird = ("bird2025" in str(vp).replace("\\", "/")) or vid_id.startswith("video_")

            cap = cv2.VideoCapture(str(vp))
            fc, fps, w, h = 0, 25.0, 1920, 1080
            if cap.isOpened():
                fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

            if is_bird:
                # Bird annotations via COCO JSON
                coco_json = self._get_bird_coco_json(vid_id)
                if not coco_json or not coco_json.exists():
                    records.append(AnnotationRecord(
                        dataset="lat_birddrone",
                        source_video_id=vid_id,
                        source_path=str(vp),
                        modality="IR",
                        frame_index=-1,
                        original_class="bird",
                        canonical_class="bird",
                        canonical_class_id=0,
                        annotation_status="corrupt",
                        notes="Missing corresponding COCO json annotation file"
                    ))
                    continue

                try:
                    with open(coco_json, "r", encoding="utf-8") as f:
                        coco_data = json.load(f)
                except Exception as e:
                    records.append(AnnotationRecord(
                        dataset="lat_birddrone",
                        source_video_id=vid_id,
                        source_path=str(coco_json),
                        modality="IR",
                        frame_index=-1,
                        original_class="bird",
                        canonical_class="bird",
                        canonical_class_id=0,
                        annotation_status="corrupt",
                        notes=f"Failed to read COCO json: {e}"
                    ))
                    continue

                # Map image_id to frame index
                image_id_to_frame = {}
                for img in coco_data.get("images", []):
                    img_id = img["id"]
                    fn = img.get("file_name", "")
                    m_f = re.search(r"frame_(\d+)", fn)
                    f_idx = int(m_f.group(1)) if m_f else (img_id - 1)
                    image_id_to_frame[img_id] = (f_idx, img.get("width", w), img.get("height", h))

                for ann in coco_data.get("annotations", []):
                    img_id = ann.get("image_id")
                    f_idx, img_w, img_h = image_id_to_frame.get(img_id, (-1, w, h))
                    track_id = ann.get("attributes", {}).get("track_id")
                    bbox_coco = ann.get("bbox", [])  # [x, y, w, h] in pixels

                    ts = (f_idx / fps) if fps > 0 else None
                    rec = AnnotationRecord(
                        dataset="lat_birddrone",
                        source_video_id=vid_id,
                        source_path=str(coco_json),
                        modality="IR",
                        frame_index=f_idx,
                        timestamp_seconds=ts,
                        track_id=track_id,
                        original_class="bird",
                        canonical_class="bird",
                        canonical_class_id=0,
                        image_width=img_w,
                        image_height=img_h,
                    )

                    if len(bbox_coco) == 4:
                        box = BoundingBox(
                            x=float(bbox_coco[0]),
                            y=float(bbox_coco[1]),
                            w=float(bbox_coco[2]),
                            h=float(bbox_coco[3])
                        )
                        rec.set_bbox(box)
                        valid, reason = box.validate(img_w, img_h)
                        if not valid:
                            rec.annotation_status = "out_of_bounds" if "bounds" in reason else "invalid_box"
                            rec.notes = reason
                        else:
                            rec.annotation_status = "valid"
                    else:
                        rec.annotation_status = "invalid_box"
                        rec.notes = f"Invalid bbox format in COCO: {bbox_coco}"

                    records.append(rec)

            else:
                # Drone annotations via per-frame YOLO text files
                label_dir = self.drone_video_labels / vid_id
                if not label_dir.exists():
                    records.append(AnnotationRecord(
                        dataset="lat_birddrone",
                        source_video_id=vid_id,
                        source_path=str(vp),
                        modality="IR",
                        frame_index=-1,
                        original_class="drone",
                        canonical_class="drone",
                        canonical_class_id=1,
                        annotation_status="corrupt",
                        notes=f"Missing label directory: {label_dir}"
                    ))
                    continue

                txt_files = sorted(label_dir.glob("*.txt"))
                for tf in txt_files:
                    m_f = re.search(r"-(\d+)\.txt$", tf.name)
                    if not m_f:
                        continue
                    # 1-based frame file number converted to 0-based frame index
                    f_num = int(m_f.group(1))
                    f_idx = f_num - 1

                    try:
                        content = tf.read_text(encoding="utf-8").strip()
                        lines = [l.strip() for l in content.splitlines() if l.strip()]
                    except Exception as e:
                        records.append(AnnotationRecord(
                            dataset="lat_birddrone",
                            source_video_id=vid_id,
                            source_path=str(tf),
                            modality="IR",
                            frame_index=f_idx,
                            original_class="drone",
                            canonical_class="drone",
                            canonical_class_id=1,
                            annotation_status="corrupt",
                            notes=f"Failed to read txt: {e}"
                        ))
                        continue

                    ts = (f_idx / fps) if fps > 0 else None
                    if not lines:
                        # Empty file: target absent
                        records.append(AnnotationRecord(
                            dataset="lat_birddrone",
                            source_video_id=vid_id,
                            source_path=str(tf),
                            modality="IR",
                            frame_index=f_idx,
                            timestamp_seconds=ts,
                            track_id=0,
                            original_class="drone",
                            canonical_class="drone",
                            canonical_class_id=1,
                            image_width=w,
                            image_height=h,
                            annotation_status="target_absent"
                        ))
                        continue

                    for line in lines:
                        parts = line.split()
                        if len(parts) >= 5:
                            raw_cid = int(parts[0])  # in LAT drone is 0
                            cx, cy, nw, nh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                            box = BoundingBox.from_yolo(cx, cy, nw, nh, img_w=w, img_h=h)
                            rec = AnnotationRecord(
                                dataset="lat_birddrone",
                                source_video_id=vid_id,
                                source_path=str(tf),
                                modality="IR",
                                frame_index=f_idx,
                                timestamp_seconds=ts,
                                track_id=0,
                                original_class=f"drone_raw_{raw_cid}",
                                canonical_class="drone",
                                canonical_class_id=1,
                                image_width=w,
                                image_height=h,
                            )
                            rec.set_bbox(box)
                            valid, reason = box.validate(w, h)
                            if not valid:
                                rec.annotation_status = "out_of_bounds" if "bounds" in reason else "invalid_box"
                                rec.notes = reason
                            else:
                                rec.annotation_status = "valid"
                            records.append(rec)

        return records

    def validate_annotations(
        self,
        records: Optional[List[AnnotationRecord]] = None
    ) -> List[ValidationAnomaly]:
        """Validate annotation records against all Stage 6 criteria."""
        from bird_drone.audit.validators import run_validation_checks
        if records is None:
            records = self.read_annotations()
        return run_validation_checks(records, self)
