"""Unit tests for leakage-safe splitting, preprocessing, and visual embeddings."""

import pytest
import numpy as np
from pathlib import Path
from bird_drone.common.types import AnnotationRecord, BoundingBox
from bird_drone.preprocessing.splits import generate_leakage_safe_splits
from bird_drone.visual.embeddings import (
    compute_class_prototypes,
    evaluate_majority_baseline,
    evaluate_embedding_classifier,
    evaluate_mlp_classifier,
)


def test_leakage_safe_split_disjoint_videos():
    # Construct synthetic records across 10 videos
    records = []
    for v_idx in range(10):
        vid = f"video_{v_idx:02d}"
        cls = "bird" if v_idx < 5 else "drone"
        cid = 0 if cls == "bird" else 1
        for f_idx in range(20):
            r = AnnotationRecord(
                dataset="test_ds",
                source_video_id=vid,
                source_path=f"/path/{vid}.mp4",
                modality="IR",
                frame_index=f_idx,
                canonical_class=cls,
                canonical_class_id=cid,
            )
            r.set_bbox(BoundingBox(10, 10, 20, 20))
            records.append(r)

    manifest = generate_leakage_safe_splits(records, seed=42)
    splits = manifest["splits"]
    train_vids = set(splits["train"])
    val_vids = set(splits["val"])
    test_vids = set(splits["test"])

    # Strict zero-leakage check: intersections must be empty
    assert len(train_vids.intersection(val_vids)) == 0
    assert len(train_vids.intersection(test_vids)) == 0
    assert len(val_vids.intersection(test_vids)) == 0
    assert len(train_vids.union(val_vids).union(test_vids)) == 10


def test_lat_session_grouping_prevents_clip_leakage():
    records = []
    sessions = ["20190926_100001", "20190926_110002", "20190926_120003", "20190926_130004"]
    for s in sessions:
        for sub in range(3):
            vid = f"{s}_1_{sub}"
            r = AnnotationRecord(
                dataset="lat_birddrone",
                source_video_id=vid,
                source_path=f"{vid}.mp4",
                modality="IR",
                frame_index=0,
                canonical_class="drone",
                canonical_class_id=1,
            )
            r.set_bbox(BoundingBox(10, 10, 20, 20))
            records.append(r)

    manifest = generate_leakage_safe_splits(records, seed=42)
    va = manifest["video_assignments"]
    for s in sessions:
        assigned = {va[f"{s}_1_{sub}"] for sub in range(3)}
        # All sub-clips from one flight session must reside in the same split
        assert len(assigned) == 1


def test_svanstrom_rgb_ir_stem_grouping_prevents_leakage():
    records = []
    for num in range(1, 7):
        for prefix, mod in [("IR", "IR"), ("V", "RGB")]:
            vid = f"{prefix}_DRONE_{num:03d}"
            r = AnnotationRecord(
                dataset="svanstrom",
                source_video_id=vid,
                source_path=f"{vid}.mp4",
                modality=mod,
                frame_index=0,
                canonical_class="drone",
                canonical_class_id=1,
            )
            r.set_bbox(BoundingBox(10, 10, 20, 20))
            records.append(r)

    manifest = generate_leakage_safe_splits(records, seed=42)
    va = manifest["video_assignments"]
    for num in range(1, 7):
        assert va[f"IR_DRONE_{num:03d}"] == va[f"V_DRONE_{num:03d}"]


def test_prototypes_and_embedding_classifier():
    np.random.seed(42)
    dim = 64
    # Class 0 centered around +1, Class 1 centered around -1
    train_X = np.vstack([
        np.random.randn(20, dim) + 1.0,
        np.random.randn(20, dim) - 1.0
    ])
    train_X /= np.linalg.norm(train_X, axis=1, keepdims=True)
    train_y = np.array([0] * 20 + [1] * 20)

    val_X = np.vstack([
        np.random.randn(10, dim) + 1.0,
        np.random.randn(10, dim) - 1.0
    ])
    val_X /= np.linalg.norm(val_X, axis=1, keepdims=True)
    val_y = np.array([0] * 10 + [1] * 10)

    test_X = np.vstack([
        np.random.randn(10, dim) + 1.0,
        np.random.randn(10, dim) - 1.0
    ])
    test_X /= np.linalg.norm(test_X, axis=1, keepdims=True)
    test_y = np.array([0] * 10 + [1] * 10)

    # Majority baseline
    maj = evaluate_majority_baseline(train_y, test_y)
    assert maj["accuracy"] == 0.5

    # Compute prototypes
    prototypes = compute_class_prototypes(train_X, train_y)
    assert 0 in prototypes and 1 in prototypes
    assert np.isclose(np.linalg.norm(prototypes[0]["average"]), 1.0)
    assert np.isclose(np.linalg.norm(prototypes[1]["average"]), 1.0)

    # Evaluate calibrated SVM & MLP with validation tuning
    metrics = evaluate_embedding_classifier(train_X, train_y, test_X, test_y, val_X=val_X, val_y=val_y)
    assert metrics["accuracy"] >= 0.90
    assert metrics["macro_f1"] >= 0.90
    assert "confusion_matrix" in metrics

    mlp_metrics = evaluate_mlp_classifier(train_X, train_y, test_X, test_y, val_X=val_X, val_y=val_y)
    assert mlp_metrics["accuracy"] >= 0.90
