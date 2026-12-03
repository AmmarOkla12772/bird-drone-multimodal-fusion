"""Unit tests for kinematic motion feature extraction and Random Forest classifier."""

import pytest
import numpy as np
import pandas as pd
from bird_drone.common.types import AnnotationRecord, BoundingBox
from bird_drone.motion.features import extract_trajectory_features, FEATURE_NAMES
from bird_drone.motion.classifier import KinematicRandomForestClassifier


def create_synthetic_track(
    video_id: str,
    track_id: int,
    class_name: str,
    class_id: int,
    n_frames: int = 30,
    motion_type: str = "straight",
):
    """Helper to generate synthetic track for testing."""
    records = []
    for i in range(n_frames):
        t = i / 30.0
        if motion_type == "straight":
            # Linear horizontal flight with rigid box
            x = 100.0 + i * 5.0
            y = 100.0
            w = 30.0
            h = 20.0
        elif motion_type == "zigzag":
            # Undulating flight with oscillating aspect ratio (like bird flapping)
            x = 100.0 + i * 3.0
            y = 100.0 + 20.0 * np.sin(i * 0.5)
            w = 25.0 + 10.0 * np.sin(i * 0.8)
            h = 20.0 - 5.0 * np.sin(i * 0.8)
        else:
            x, y, w, h = 100.0, 100.0, 20.0, 20.0

        rec = AnnotationRecord(
            source_video_id=video_id,
            source_path=f"{video_id}.mp4",
            frame_index=i,
            timestamp_seconds=t,
            dataset="synthetic",
            modality="RGB",
            original_class=class_name,
            canonical_class=class_name,
            canonical_class_id=class_id,
            bbox_x=x,
            bbox_y=y,
            bbox_width=w,
            bbox_height=h,
            track_id=track_id,
            image_width=640,
            image_height=480,
            annotation_status="valid",
        )
        records.append(rec)
    return records


def test_trajectory_feature_extraction():
    straight_track = create_synthetic_track("vid1", 1, "drone", 1, n_frames=25, motion_type="straight")
    features_straight = extract_trajectory_features(straight_track, window_size=10)

    assert len(features_straight) == 15  # 25 - 10 = 15 sliding windows
    for feat in features_straight:
        for fname in FEATURE_NAMES:
            assert fname in feat, f"Missing feature {fname}"
        # Straight motion should have straightness close to 1.0
        assert feat["tortuosity_straightness"] > 0.95

    zigzag_track = create_synthetic_track("vid2", 1, "bird", 0, n_frames=25, motion_type="zigzag")
    features_zigzag = extract_trajectory_features(zigzag_track, window_size=10)

    assert len(features_zigzag) == 15
    # Flapping / zigzag motion should have lower straightness and higher aspect ratio variation
    mean_straightness_zigzag = np.mean([f["tortuosity_straightness"] for f in features_zigzag])
    assert mean_straightness_zigzag < 0.95
    mean_ar_var_zigzag = np.mean([f["aspect_ratio_var_coef"] for f in features_zigzag])
    assert mean_ar_var_zigzag > 0.05


def test_kinematic_random_forest_fit_eval():
    # Build toy dataset
    drones = create_synthetic_track("d1", 1, "drone", 1, n_frames=30, motion_type="straight")
    birds = create_synthetic_track("b1", 1, "bird", 0, n_frames=30, motion_type="zigzag")

    drone_feats = extract_trajectory_features(drones, window_size=10)
    bird_feats = extract_trajectory_features(birds, window_size=10)

    df_train = pd.DataFrame(drone_feats[:10] + bird_feats[:10])
    df_test = pd.DataFrame(drone_feats[10:] + bird_feats[10:])

    clf = KinematicRandomForestClassifier(n_estimators=20, random_state=42)
    clf.fit(df_train)

    assert clf.is_fitted
    results = clf.evaluate(df_test)

    assert "accuracy" in results
    assert "macro_f1" in results
    assert "confusion_matrix" in results
    assert len(results["feature_importances"]) == len(FEATURE_NAMES)
    assert results["accuracy"] >= 0.8


def test_frame_gap_splitting_and_scale_invariance():
    # Track with a 30-frame gap between frames 14 and 44: two 15-frame segments
    seg1 = create_synthetic_track("gap_vid", 1, "drone", 1, n_frames=15, motion_type="straight")
    seg2 = create_synthetic_track("gap_vid", 1, "drone", 1, n_frames=15, motion_type="straight")
    for idx, r in enumerate(seg2):
        r.frame_index = 45 + idx
        r.timestamp_seconds = (45 + idx) / 30.0
        r.bbox_x = 400.0 + idx * 5.0

    feats = extract_trajectory_features(seg1 + seg2, window_size=10, max_frame_gap=2)
    # 15 - 10 = 5 windows per segment -> 10 total, none spanning the 30-frame gap
    assert len(feats) == 10

    # Resolution invariance: scaling 640x480 by 2x -> 1280x960 must preserve norm_mean_speed
    scaled_track = create_synthetic_track("scale_vid", 1, "drone", 1, n_frames=20, motion_type="straight")
    for r in scaled_track:
        r.image_width *= 2
        r.image_height *= 2
        r.bbox_x *= 2.0
        r.bbox_y *= 2.0
        r.bbox_width *= 2.0
        r.bbox_height *= 2.0

    base_track = create_synthetic_track("base_vid", 1, "drone", 1, n_frames=20, motion_type="straight")
    f_base = extract_trajectory_features(base_track, window_size=10)
    f_scaled = extract_trajectory_features(scaled_track, window_size=10)
    assert np.isclose(f_base[0]["norm_mean_speed"], f_scaled[0]["norm_mean_speed"], rtol=1e-5)
