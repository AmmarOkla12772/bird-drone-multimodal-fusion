"""Unit tests for BoundingBox and AnnotationRecord types."""

import pytest
import math
from bird_drone.common.types import BoundingBox, AnnotationRecord


def test_bounding_box_properties():
    box = BoundingBox(x=10.0, y=20.0, w=30.0, h=40.0)
    assert box.x_min == 10.0
    assert box.y_min == 20.0
    assert box.x_max == 40.0
    assert box.y_max == 60.0
    assert box.center_x == 25.0
    assert box.center_y == 40.0
    assert box.area == 1200.0
    assert box.aspect_ratio == 30.0 / 40.0


def test_bounding_box_yolo_conversion():
    img_w, img_h = 640, 480
    box = BoundingBox(x=100.0, y=120.0, w=64.0, h=48.0)
    cx, cy, nw, nh = box.to_yolo(img_w, img_h)

    assert math.isclose(cx, (100.0 + 32.0) / 640.0)
    assert math.isclose(cy, (120.0 + 24.0) / 480.0)
    assert math.isclose(nw, 0.10)
    assert math.isclose(nh, 0.10)

    # Reconstruct from YOLO
    reconstructed = BoundingBox.from_yolo(cx, cy, nw, nh, img_w, img_h)
    assert math.isclose(reconstructed.x, 100.0)
    assert math.isclose(reconstructed.y, 120.0)
    assert math.isclose(reconstructed.w, 64.0)
    assert math.isclose(reconstructed.h, 48.0)


def test_bounding_box_validation():
    valid_box = BoundingBox(10.0, 10.0, 50.0, 50.0)
    ok, _ = valid_box.validate(640, 480)
    assert ok is True

    # Negative width
    neg_box = BoundingBox(10.0, 10.0, -5.0, 50.0)
    ok, reason = neg_box.validate(640, 480)
    assert ok is False
    assert "Non-positive" in reason

    # NaN coordinate
    nan_box = BoundingBox(float("nan"), 10.0, 50.0, 50.0)
    ok, reason = nan_box.validate(640, 480)
    assert ok is False
    assert "NaN" in reason

    # Severe out-of-bounds
    oob_box = BoundingBox(635.0, 10.0, 50.0, 50.0)
    ok, reason = oob_box.validate(640, 480)
    assert ok is False
    assert "bounds" in reason


def test_annotation_record_lifecycle():
    rec = AnnotationRecord(
        dataset="test_ds",
        source_video_id="video_01",
        source_path="/path/video.mp4",
        modality="IR",
        frame_index=5,
        original_class="BIRD",
        canonical_class="bird",
        canonical_class_id=0,
    )
    assert rec.bbox is None

    box = BoundingBox(10, 20, 30, 40)
    rec.set_bbox(box)
    assert rec.bbox == box
    assert rec.bbox_x == 10
    assert rec.bbox_width == 30

    d = rec.to_dict()
    assert d["dataset"] == "test_ds"
    assert d["canonical_class_id"] == 0

