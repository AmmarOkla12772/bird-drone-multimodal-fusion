"""Synthetic-fixture unit tests for Svanström and LAT-BirdDrone dataset adapters.

Exercises real filesystem discovery, OpenCV video header checks, Excel/COCO/YOLO
parsing, upstream quirks (e.g., LAT inverted class IDs and 'BIDR' folder typo),
distractor filtering, and corrupt/out-of-bounds error handling without requiring
the 12.35 GB raw dataset archives.
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest

from bird_drone.datasets.svanstrom import SvanstromDatasetAdapter
from bird_drone.datasets.lat_birddrone import LATBirdDroneDatasetAdapter


def _write_dummy_mp4(path: Path, width: int, height: int, frames: int = 5, fps: float = 25.0) -> None:
    """Write a real, OpenCV-readable synthetic MP4 video file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to initialize VideoWriter for {path}"
    for i in range(frames):
        frame = np.full((height, width, 3), fill_value=(i * 40) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


# ---------------------------------------------------------------------------
# Svanström Adapter Unit Tests
# ---------------------------------------------------------------------------

def test_svanstrom_missing_root_reports_error_anomaly(tmp_path):
    adapter = SvanstromDatasetAdapter(tmp_path / "does_not_exist")
    summary = adapter.discover(deep_video_check=False)
    assert summary.video_count == 0
    assert any(
        a.severity == "ERROR" and a.check_name == "missing_dataset_root"
        for a in summary.anomalies
    )


def test_svanstrom_discovery_metadata_and_deep_video_check(tmp_path):
    ir_dir = tmp_path / "Data" / "Video_IR"
    v_dir = tmp_path / "Data" / "Video_V"
    ir_dir.mkdir(parents=True)
    v_dir.mkdir(parents=True)

    _write_dummy_mp4(ir_dir / "IR_DRONE_001.mp4", width=320, height=256, frames=6, fps=30.0)
    _write_dummy_mp4(v_dir / "V_BIRD_001.mp4", width=640, height=512, frames=6, fps=30.0)
    # Deliberately corrupt MP4 to verify unreadable_video detection
    (ir_dir / "IR_BIRD_999.mp4").write_bytes(b"not a valid mp4 header")

    # Touch matching .mat placeholders
    (ir_dir / "IR_DRONE_001_LABELS.mat").write_bytes(b"placeholder")
    (v_dir / "V_BIRD_001_LABELS.mat").write_bytes(b"placeholder")

    # Metadata Excel with messy whitespace in column names
    df_meta = pd.DataFrame([
        {"SENSOR": "IR", "CLASS": "DRONE", "NUMBER": 1, "DISTANCE  BIN": "MEDIUM"},
        {"SENSOR": "V", "CLASS": "BIRD", "NUMBER": 1, "DISTANCE  BIN": "CLOSE"},
        {"SENSOR": "IR", "CLASS": "AIRPLANE", "NUMBER": 2, "DISTANCE  BIN": "DISTANT"},
    ])
    df_meta.to_excel(tmp_path / "Data" / "Video_dataset_description.xlsx", index=False)

    adapter = SvanstromDatasetAdapter(tmp_path)
    meta = adapter.read_metadata()
    assert "DISTANCE BIN" in meta.columns
    assert len(meta) == 3

    summary = adapter.discover(deep_video_check=True)
    assert summary.video_count == 3
    assert summary.annotation_file_count == 2
    assert summary.modalities == {"IR": 2, "RGB": 1}
    assert summary.readable_videos == 2
    assert len(summary.corrupt_files) == 1
    assert summary.video_resolutions == {"320x256": 1, "640x512": 1}
    assert any(a.check_name == "unreadable_video" for a in summary.anomalies)


def test_svanstrom_annotation_decoding_classes_absent_oob_and_corrupt(tmp_path, monkeypatch):
    ir_dir = tmp_path / "Data" / "Video_IR"
    v_dir = tmp_path / "Data" / "Video_V"
    ir_dir.mkdir(parents=True)
    v_dir.mkdir(parents=True)

    _write_dummy_mp4(ir_dir / "IR_BIRD_001.mp4", width=320, height=256, frames=4, fps=30.0)
    _write_dummy_mp4(v_dir / "V_DRONE_001.mp4", width=640, height=512, frames=3, fps=30.0)
    _write_dummy_mp4(ir_dir / "IR_AIRPLANE_001.mp4", width=320, height=256, frames=2, fps=30.0)
    _write_dummy_mp4(ir_dir / "IR_DRONE_002.mp4", width=320, height=256, frames=2, fps=30.0)

    mat_bird = ir_dir / "IR_BIRD_001_LABELS.mat"
    mat_drone = v_dir / "V_DRONE_001_LABELS.mat"
    mat_plane = ir_dir / "IR_AIRPLANE_001_LABELS.mat"
    mat_corrupt = ir_dir / "IR_DRONE_002_LABELS.mat"
    for p in (mat_bird, mat_drone, mat_plane, mat_corrupt):
        p.write_bytes(b"stub")

    fake_slots = {
        mat_bird.name: [
            [10.0, 20.0, 15.0, 12.0],    # valid
            None,                         # target_absent
            [315.0, 250.0, 20.0, 20.0],  # out_of_bounds for 320x256
        ],
        mat_drone.name: [
            [100.0, 100.0, 30.0, 20.0],  # valid RGB drone
        ],
        mat_plane.name: [
            [50.0, 50.0, 40.0, 20.0],    # unmapped distractor class
        ],
    }

    def _fake_load_groundtruth(mat_path):
        name = Path(mat_path).name
        if name == mat_corrupt.name:
            raise ValueError("corrupted MCOS stream")
        return fake_slots[name]

    monkeypatch.setattr("bird_drone.datasets.svanstrom.load_groundtruth", _fake_load_groundtruth)

    adapter = SvanstromDatasetAdapter(tmp_path)
    records = adapter.read_annotations()

    by_vid = {}
    for r in records:
        by_vid.setdefault(r.source_video_id, []).append(r)

    # Binary classes must be prioritized before AIRPLANE
    first_video_order = list(dict.fromkeys(r.source_video_id for r in records))
    assert first_video_order.index("IR_BIRD_001") < first_video_order.index("IR_AIRPLANE_001")

    bird_recs = by_vid["IR_BIRD_001"]
    assert [r.annotation_status for r in bird_recs] == ["valid", "target_absent", "out_of_bounds"]
    assert all(r.canonical_class == "bird" and r.canonical_class_id == 0 for r in bird_recs)
    assert bird_recs[0].modality == "IR" and bird_recs[0].image_width == 320

    drone_rec = by_vid["V_DRONE_001"][0]
    assert drone_rec.annotation_status == "valid"
    assert drone_rec.canonical_class == "drone" and drone_rec.canonical_class_id == 1
    assert drone_rec.modality == "RGB"

    plane_rec = by_vid["IR_AIRPLANE_001"][0]
    assert plane_rec.canonical_class is None
    assert plane_rec.canonical_class_id is None
    assert plane_rec.annotation_status == "unmapped_class"

    corrupt_rec = by_vid["IR_DRONE_002"][0]
    assert corrupt_rec.annotation_status == "corrupt"
    assert corrupt_rec.frame_index == -1

    # target_classes filter
    only_drones = adapter.read_annotations(target_classes=["DRONE"])
    assert all(r.original_class == "DRONE" for r in only_drones)


# ---------------------------------------------------------------------------
# LAT-BirdDrone Adapter Unit Tests
# ---------------------------------------------------------------------------

def test_lat_missing_root_reports_error_anomaly(tmp_path):
    adapter = LATBirdDroneDatasetAdapter(tmp_path / "missing_lat")
    summary = adapter.discover(deep_video_check=False)
    assert summary.video_count == 0
    assert any(
        a.severity == "ERROR" and a.check_name == "missing_dataset_root"
        for a in summary.anomalies
    )


def test_lat_discovery_metadata_and_coco_bird_decoding(tmp_path):
    bird_vids = tmp_path / "bird2025" / "birdvideo"
    bird_lbls = bird_vids / "labels"
    _write_dummy_mp4(bird_vids / "video_1.mp4", width=640, height=480, frames=5, fps=25.0)
    # Video 2 exercises upstream 'BIDR-2-COCO' folder typo normalization
    _write_dummy_mp4(bird_vids / "video_2.mp4", width=640, height=480, frames=5, fps=25.0)
    # Video 3 exercises missing COCO json handling
    _write_dummy_mp4(bird_vids / "video_3.mp4", width=640, height=480, frames=3, fps=25.0)
    # Video 4 exercises malformed JSON handling
    _write_dummy_mp4(bird_vids / "video_4.mp4", width=640, height=480, frames=3, fps=25.0)

    coco1 = bird_lbls / "BIRD-1-COCO" / "annotations" / "instances_default.json"
    coco1.parent.mkdir(parents=True)
    coco1.write_text(json.dumps({
        "images": [
            {"id": 1, "file_name": "frame_000010.png", "width": 640, "height": 480},
            {"id": 2, "file_name": "frame_000011.png", "width": 640, "height": 480},
            {"id": 3, "file_name": "frame_000012.png", "width": 640, "height": 480},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100.0, 120.0, 24.0, 18.0], "attributes": {"track_id": 7}},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [635.0, 475.0, 20.0, 20.0], "attributes": {"track_id": 7}},
            {"id": 3, "image_id": 3, "category_id": 1, "bbox": [10.0, 20.0], "attributes": {"track_id": 7}},
        ],
    }), encoding="utf-8")

    # Upstream typo: BIDR instead of BIRD
    coco2 = bird_lbls / "BIDR-2-COCO" / "annotations" / "instances_default.json"
    coco2.parent.mkdir(parents=True)
    coco2.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "frame_000005.png", "width": 640, "height": 480}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50.0, 60.0, 16.0, 12.0], "attributes": {"track_id": 3}},
        ],
    }), encoding="utf-8")

    coco4 = bird_lbls / "BIRD-4-COCO" / "annotations" / "instances_default.json"
    coco4.parent.mkdir(parents=True)
    coco4.write_text("{malformed json", encoding="utf-8")

    adapter = LATBirdDroneDatasetAdapter(tmp_path)
    summary = adapter.discover(deep_video_check=True)
    assert summary.video_count == 4
    assert summary.readable_videos == 4

    meta = adapter.read_metadata()
    assert len(meta) == 4
    assert set(meta["canonical_class_id"]) == {0}

    recs = adapter.read_annotations()
    by_vid = {}
    for r in recs:
        by_vid.setdefault(r.source_video_id, []).append(r)

    v1 = by_vid["video_1"]
    assert [r.frame_index for r in v1] == [10, 11, 12]
    assert [r.annotation_status for r in v1] == ["valid", "out_of_bounds", "invalid_box"]
    assert v1[0].track_id == 7
    assert v1[0].canonical_class == "bird" and v1[0].canonical_class_id == 0
    assert pytest.approx(v1[0].timestamp_seconds, abs=1e-4) == 10 / 25.0

    # BIDR typo directory must still resolve cleanly
    v2 = by_vid["video_2"]
    assert len(v2) == 1
    assert v2[0].annotation_status == "valid"
    assert v2[0].frame_index == 5
    assert v2[0].track_id == 3

    assert by_vid["video_3"][0].annotation_status == "corrupt"
    assert by_vid["video_4"][0].annotation_status == "corrupt"


def test_lat_yolo_drone_decoding_label_inversion_and_empty_frames(tmp_path):
    drone_vids = tmp_path / "drone2025" / "dronevideo"
    drone_lbls = drone_vids / "labels"
    vid_id = "20190926_095902_1_3"
    _write_dummy_mp4(drone_vids / f"{vid_id}.mp4", width=640, height=512, frames=4, fps=25.0)
    _write_dummy_mp4(drone_vids / "20190926_095902_1_9.mp4", width=640, height=512, frames=2, fps=25.0)

    seq_dir = drone_lbls / vid_id
    seq_dir.mkdir(parents=True)
    # Raw LAT drone class ID is 0 -> must remap to canonical_class_id = 1 ("drone")
    # 1-based filename (-1.txt) -> 0-based frame_index = 0
    (seq_dir / f"{vid_id}-1.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    # Empty file -> target_absent at frame_index = 1
    (seq_dir / f"{vid_id}-2.txt").write_text("\n", encoding="utf-8")
    # Out-of-bounds box -> out_of_bounds at frame_index = 2
    (seq_dir / f"{vid_id}-3.txt").write_text("0 0.99 0.99 0.2 0.2\n", encoding="utf-8")

    adapter = LATBirdDroneDatasetAdapter(tmp_path)
    recs = adapter.read_annotations()
    by_vid = {}
    for r in recs:
        by_vid.setdefault(r.source_video_id, []).append(r)

    d_recs = by_vid[vid_id]
    assert [r.frame_index for r in d_recs] == [0, 1, 2]
    assert [r.annotation_status for r in d_recs] == ["valid", "target_absent", "out_of_bounds"]
    assert all(r.canonical_class == "drone" and r.canonical_class_id == 1 for r in d_recs)
    assert d_recs[0].original_class == "drone_raw_0"

    # Verify exact YOLO -> pixel conversion on 640x512
    box = d_recs[0].bbox
    assert box is not None
    assert pytest.approx(box.center_x, abs=1e-3) == 320.0
    assert pytest.approx(box.center_y, abs=1e-3) == 256.0
    assert pytest.approx(box.w, abs=1e-3) == 64.0
    assert pytest.approx(box.h, abs=1e-3) == 51.2

    # Missing label directory must produce a corrupt record
    assert by_vid["20190926_095902_1_9"][0].annotation_status == "corrupt"

    # End-to-end validator integration on parsed records
    anomalies = adapter.validate_annotations(d_recs)
    assert any(a.check_name == "bbox_out_of_bounds" for a in anomalies)
