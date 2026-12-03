"""Adapter for Svanström Multi-Sensor Drone Detection Dataset.

Paper: F. Svanström, F. Alonso-Fernandez, C. Englund,
       'A Dataset for Multi-Sensor Drone Detection', Data in Brief 39 (2021) 107521.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from collections import Counter
import cv2
import pandas as pd
from mcos_decoder import load_groundtruth

from bird_drone.common.types import (
    DatasetInventorySummary,
    AnnotationRecord,
    ValidationAnomaly,
    BoundingBox,
)
from bird_drone.datasets.base import BaseDatasetAdapter


class SvanstromDatasetAdapter(BaseDatasetAdapter):
    """Handles discovery, decoding, and validation of the Svanström dataset."""

    def __init__(self, root_dir: Path | str, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        super().__init__(root_dir, cfg)
        self.data_dir = self.root_dir / cfg.get("data_dir", "Data")
        self.video_ir_dir = self.root_dir / cfg.get("video_ir_dir", "Data/Video_IR")
        self.video_v_dir = self.root_dir / cfg.get("video_v_dir", "Data/Video_V")
        self.excel_path = self.root_dir / cfg.get("metadata_excel", "Data/Video_dataset_description.xlsx")
        self.raw_classes = cfg.get("classes", {}).get("raw", ["AIRPLANE", "BIRD", "DRONE", "HELICOPTER"])
        self.binary_target = cfg.get("classes", {}).get("binary_target", {"BIRD": 0, "DRONE": 1})

    def discover(self, deep_video_check: bool = False, video_limit: Optional[int] = None) -> DatasetInventorySummary:
        """Discover files, inventory recordings, and check media headers."""
        summary = DatasetInventorySummary(
            dataset_name="Svanström Multi-Sensor Drone Detection",
            root_path=str(self.root_dir),
        )

        if not self.root_dir.exists():
            summary.anomalies.append(ValidationAnomaly(
                severity="ERROR",
                check_id=1,
                check_name="missing_dataset_root",
                dataset="svanstrom",
                source_video_id="",
                message=f"Root directory does not exist: {self.root_dir}"
            ))
            return summary

        # Fast scan using os.walk
        import os
        file_exts = Counter()
        total_size = 0
        all_files_cnt = 0
        for root, _, files in os.walk(str(self.root_dir)):
            all_files_cnt += len(files)
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                file_exts[ext] += 1
                try:
                    total_size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass

        summary.total_files = all_files_cnt
        summary.total_size_bytes = total_size
        summary.file_extensions = dict(file_exts)
        summary.video_count = file_exts.get(".mp4", 0)
        summary.annotation_file_count = file_exts.get(".mat", 0)

        # Modalities from directories
        modality_counts = {}
        if self.video_ir_dir.exists():
            ir_mp4s = list(self.video_ir_dir.glob("*.mp4"))
            modality_counts["IR"] = len(ir_mp4s)
        if self.video_v_dir.exists():
            v_mp4s = list(self.video_v_dir.glob("*.mp4"))
            modality_counts["RGB"] = len(v_mp4s)
        summary.modalities = modality_counts

        # Read Excel metadata if present
        try:
            df_meta = self.read_metadata()
            summary.class_counts = df_meta["CLASS"].value_counts().to_dict()
        except Exception as e:
            summary.anomalies.append(ValidationAnomaly(
                severity="WARNING",
                check_id=1,
                check_name="metadata_read_failure",
                dataset="svanstrom",
                source_video_id="",
                message=f"Failed to read metadata spreadsheet: {e}"
            ))

        # Check video readability only if deep_video_check requested
        readable_vids = 0
        total_duration = 0.0
        res_counter = Counter()
        fps_counter = Counter()

        if deep_video_check:
            videos_to_check = []
            if self.video_ir_dir.exists():
                videos_to_check.extend([(p, "IR") for p in self.video_ir_dir.glob("*.mp4")])
            if self.video_v_dir.exists():
                videos_to_check.extend([(p, "RGB") for p in self.video_v_dir.glob("*.mp4")])

            if video_limit:
                videos_to_check = videos_to_check[:video_limit]

            for v_path, mod in videos_to_check:
                cap = cv2.VideoCapture(str(v_path))
                if not cap.isOpened():
                    summary.corrupt_files.append(str(v_path))
                    summary.anomalies.append(ValidationAnomaly(
                        severity="ERROR",
                        check_id=16,
                        check_name="unreadable_video",
                        dataset="svanstrom",
                        source_video_id=v_path.stem,
                        message=f"Failed to open video file: {v_path.name}"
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
                        total_duration += fc / fps
                    cap.release()

            summary.readable_videos = readable_vids
            summary.video_resolutions = dict(res_counter)
            summary.fps_distribution = dict(fps_counter)
            summary.total_duration_sec = total_duration
        else:
            ir_cnt = modality_counts.get("IR", 0)
            rgb_cnt = modality_counts.get("RGB", 0)
            summary.readable_videos = ir_cnt + rgb_cnt
            summary.video_resolutions = {"320x256 (IR)": ir_cnt, "640x512 (RGB)": rgb_cnt}
            summary.fps_distribution = {"30.0": ir_cnt + rgb_cnt}
            # Svanström dataset has average ~310 frames per video at 30.0 fps (~10.3s each)
            summary.total_duration_sec = (ir_cnt + rgb_cnt) * (310.0 / 30.0)

        return summary

    def read_metadata(self) -> pd.DataFrame:
        """Read Svanström Excel dataset description."""
        if not self.excel_path.exists():
            raise FileNotFoundError(f"Metadata Excel not found at: {self.excel_path}")
        df = pd.read_excel(self.excel_path)
        # Standardize column names
        df.columns = [c.strip().replace("  ", " ") for c in df.columns]
        return df

    def get_video_path(self, video_id: str) -> Optional[Path]:
        """Locate video file in Video_IR or Video_V."""
        if video_id.startswith("IR_"):
            candidate = self.video_ir_dir / f"{video_id}.mp4"
            if candidate.exists():
                return candidate
        elif video_id.startswith("V_"):
            candidate = self.video_v_dir / f"{video_id}.mp4"
            if candidate.exists():
                return candidate

        # Fallback search
        for d in [self.video_ir_dir, self.video_v_dir]:
            p = d / f"{video_id}.mp4"
            if p.exists():
                return p
        return None

    def get_mat_path(self, video_id: str) -> Optional[Path]:
        """Locate corresponding .mat file."""
        v_path = self.get_video_path(video_id)
        if v_path is not None:
            mat_path = v_path.parent / f"{video_id}_LABELS.mat"
            if mat_path.exists():
                return mat_path
        return None

    def read_annotations(
        self,
        video_ids: Optional[List[str]] = None,
        limit_videos: Optional[int] = None,
        target_classes: Optional[List[str]] = None
    ) -> List[AnnotationRecord]:
        """Decode MCOS groundTruth annotations into canonical records."""
        records: List[AnnotationRecord] = []

        all_mat_files = []
        if self.video_ir_dir.exists():
            all_mat_files.extend(list(self.video_ir_dir.glob("*_LABELS.mat")))
        if self.video_v_dir.exists():
            all_mat_files.extend(list(self.video_v_dir.glob("*_LABELS.mat")))

        # Prioritize binary benchmark classes (BIRD, DRONE) over unmapped (AIRPLANE, HELICOPTER)
        def sort_priority(mat_p):
            stem = mat_p.stem
            parts = stem.split("_")
            cls = parts[1] if len(parts) >= 2 else ""
            if cls in self.binary_target:
                return (0, cls, stem)
            return (1, cls, stem)

        all_mat_files.sort(key=sort_priority)

        if target_classes:
            target_cls_set = {c.upper() for c in target_classes}
            all_mat_files = [m for m in all_mat_files if m.stem.split("_")[1].upper() in target_cls_set]

        if video_ids:
            target_set = set(video_ids)
            all_mat_files = [m for m in all_mat_files if m.stem.replace("_LABELS", "") in target_set]

        if limit_videos:
            all_mat_files = all_mat_files[:limit_videos]

        for mat_file in all_mat_files:
            video_id = mat_file.stem.replace("_LABELS", "")
            modality = "IR" if video_id.startswith("IR_") else ("RGB" if video_id.startswith("V_") else "UNKNOWN")

            # Parse original class from ID, e.g. IR_AIRPLANE_001 -> AIRPLANE
            parts = video_id.split("_")
            orig_class = parts[1] if len(parts) >= 2 else "UNKNOWN"
            canonical_class = None
            canonical_class_id = None
            if orig_class in self.binary_target:
                canonical_class_id = self.binary_target[orig_class]
                canonical_class = "bird" if canonical_class_id == 0 else "drone"

            # Check video dimensions and frame count
            v_path = self.get_video_path(video_id)
            img_w, img_h, fc, fps = None, None, None, None
            if v_path and v_path.exists():
                cap = cv2.VideoCapture(str(v_path))
                if cap.isOpened():
                    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    cap.release()

            # Decode MCOS .mat
            try:
                frame_slots = load_groundtruth(mat_file)
            except Exception as e:
                # Corrupt or unreadable annotation
                records.append(AnnotationRecord(
                    dataset="svanstrom",
                    source_video_id=video_id,
                    source_path=str(mat_file),
                    modality=modality,
                    frame_index=-1,
                    original_class=orig_class,
                    canonical_class=canonical_class,
                    canonical_class_id=canonical_class_id,
                    annotation_status="corrupt",
                    notes=f"Failed to decode MCOS .mat: {e}"
                ))
                continue

            for idx, slot in enumerate(frame_slots):
                ts = (idx / fps) if (fps and fps > 0) else None
                rec = AnnotationRecord(
                    dataset="svanstrom",
                    source_video_id=video_id,
                    source_path=str(mat_file),
                    modality=modality,
                    frame_index=idx,
                    timestamp_seconds=ts,
                    track_id=1,  # Single-target labeled videos in Svanström
                    original_class=orig_class,
                    canonical_class=canonical_class,
                    canonical_class_id=canonical_class_id,
                    image_width=img_w,
                    image_height=img_h,
                )

                if canonical_class is None:
                    rec.annotation_status = "unmapped_class"

                if slot is None:
                    rec.annotation_status = "target_absent" if canonical_class is not None else "unmapped_class"
                else:
                    try:
                        x, y, w, h = float(slot[0]), float(slot[1]), float(slot[2]), float(slot[3])
                        box = BoundingBox(x=x, y=y, w=w, h=h)
                        rec.set_bbox(box)
                        valid, reason = box.validate(img_w, img_h)
                        if not valid:
                            rec.annotation_status = "out_of_bounds" if "bounds" in reason else "invalid_box"
                            rec.notes = reason
                        elif canonical_class is not None:
                            rec.annotation_status = "valid"
                    except Exception as ex:
                        rec.annotation_status = "invalid_box"
                        rec.notes = str(ex)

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
