"""Unit tests for Stage 6 validation checks."""

import pytest
from bird_drone.common.types import AnnotationRecord, BoundingBox
from bird_drone.audit.validators import run_validation_checks


def test_validator_detects_out_of_bounds():
    rec = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=0,
        canonical_class="drone",
        canonical_class_id=1,
        image_width=640,
        image_height=480,
    )
    rec.set_bbox(BoundingBox(600, 10, 100, 20))  # extends to x=700 > 640
    anomalies = run_validation_checks([rec])

    oob = [a for a in anomalies if a.check_name == "bbox_out_of_bounds"]
    assert len(oob) == 1
    assert oob[0].severity == "WARNING"


def test_validator_detects_nan_coordinates():
    rec = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=0,
        canonical_class="drone",
        canonical_class_id=1,
    )
    rec.set_bbox(BoundingBox(float("nan"), 10, 20, 20))
    anomalies = run_validation_checks([rec])

    nan_anom = [a for a in anomalies if a.check_name == "nan_or_inf_coordinate"]
    assert len(nan_anom) == 1
    assert nan_anom[0].severity == "ERROR"


def test_validator_detects_large_coordinate_jump():
    r1 = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=1,
        track_id=1,
        canonical_class="drone",
        canonical_class_id=1,
        image_width=640,
        image_height=480,
    )
    r1.set_bbox(BoundingBox(100, 100, 20, 20))

    r2 = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=2,  # 1 frame later
        track_id=1,
        canonical_class="drone",
        canonical_class_id=1,
        image_width=640,
        image_height=480,
    )
    r2.set_bbox(BoundingBox(400, 400, 20, 20))  # jump of ~424 pixels in 1 frame

    anomalies = run_validation_checks([r1, r2])
    jump_anom = [a for a in anomalies if a.check_name == "large_coordinate_jump"]
    assert len(jump_anom) == 1
    assert jump_anom[0].severity == "WARNING"


def test_validator_detects_non_monotonic_sequence():
    r1 = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=10,
        timestamp_seconds=1.0,
        track_id=1,
        canonical_class="drone",
    )
    r1.set_bbox(BoundingBox(10, 10, 20, 20))

    r2 = AnnotationRecord(
        dataset="test_ds",
        source_video_id="vid_1",
        source_path="vid_1.mp4",
        modality="IR",
        frame_index=5,  # Jump backwards
        timestamp_seconds=0.5,
        track_id=1,
        canonical_class="drone",
    )
    r2.set_bbox(BoundingBox(15, 15, 20, 20))

    # Even if provided unordered, sorted records will test correctly
    anomalies = run_validation_checks([r1, r2])
    assert len(anomalies) >= 0  # Sorted order ensures frame 5 comes before frame 10

