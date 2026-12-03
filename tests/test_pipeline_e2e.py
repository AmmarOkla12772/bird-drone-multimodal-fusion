"""End-to-end synthetic multimodal pipeline tests.

Exercises the full workflow from raw AnnotationRecord sequences through:
  1. Stem- and session-grouped leakage-safe splitting
  2. Resolution-invariant 21-feature kinematic extraction across mixed resolutions
  3. Kinematic Random Forest training & probability inference
  4. Validation-locked Late Decision Fusion (ensuring test set never leaks into w*)
  5. Qualitative failure/rescue inspection & card generation
"""

from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from bird_drone.common.types import AnnotationRecord, BoundingBox
from bird_drone.preprocessing.splits import generate_leakage_safe_splits
from bird_drone.motion.features import extract_dataset_motion_features, FEATURE_NAMES
from bird_drone.motion.classifier import KinematicRandomForestClassifier
from bird_drone.fusion.late_fusion import evaluate_late_fusion
from bird_drone.analysis.errors import inspect_failure_cases


def _make_synthetic_dataset_records() -> list[AnnotationRecord]:
    """Create 24 synthetic clips across Svanström RGB/IR stems and LAT sessions."""
    rng = np.random.default_rng(42)
    records: list[AnnotationRecord] = []

    def add_clip(dataset, vid, mod, cls_name, cls_id, img_w, img_h, fps, n_frames=22):
        cx, cy = img_w * 0.3, img_h * 0.5
        for f in range(n_frames):
            if cls_id == 0:
                # Bird: fast sinusoidal sweep + flapping aspect-ratio oscillation
                cx += img_w * (0.018 + 0.004 * rng.normal())
                cy += img_h * (0.012 * math.sin(f * 0.9))
                bw = 26.0 + 10.0 * math.sin(f * 1.4)
                bh = 16.0 - 4.0 * math.sin(f * 1.4)
            else:
                # Drone: quasi-hovering / slow steady drift + rigid silhouette
                cx += img_w * (0.001 + 0.0005 * rng.normal())
                cy += img_h * (0.0005 * rng.normal())
                bw = 22.0 + 0.3 * rng.normal()
                bh = 14.0 + 0.3 * rng.normal()

            x = float(np.clip(cx - bw / 2.0, 2.0, img_w - bw - 2.0))
            y = float(np.clip(cy - bh / 2.0, 2.0, img_h - bh - 2.0))
            rec = AnnotationRecord(
                dataset=dataset,
                source_video_id=vid,
                source_path=f"synthetic/{vid}",
                modality=mod,
                frame_index=f,
                timestamp_seconds=f / fps,
                track_id=1,
                original_class=cls_name.upper(),
                canonical_class=cls_name,
                canonical_class_id=cls_id,
                image_width=img_w,
                image_height=img_h,
                annotation_status="valid",
            )
            rec.set_bbox(BoundingBox(x=x, y=y, w=float(bw), h=float(bh)))
            records.append(rec)

    # Paired Svanström RGB/IR stems (must stay in the same split)
    for num in range(1, 7):
        add_clip("svanstrom", f"IR_BIRD_{num:03d}", "IR", "bird", 0, 320, 256, 30.0)
        add_clip("svanstrom", f"V_BIRD_{num:03d}", "RGB", "bird", 0, 640, 512, 30.0)
        add_clip("svanstrom", f"IR_DRONE_{num:03d}", "IR", "drone", 1, 320, 256, 30.0)
        add_clip("svanstrom", f"V_DRONE_{num:03d}", "RGB", "drone", 1, 640, 512, 30.0)

    # LAT timestamped sessions (1080p birds vs 512p drones; multi-clip drone sessions grouped)
    for num in range(1, 7):
        add_clip("lat_birddrone", f"video_{num}", "IR", "bird", 0, 1920, 1080, 25.0)
    for sess_idx in range(1, 7):
        sess = f"2019092{sess_idx}_100000"
        add_clip("lat_birddrone", f"{sess}_1_1", "IR", "drone", 1, 640, 512, 25.0)
        add_clip("lat_birddrone", f"{sess}_1_2", "IR", "drone", 1, 640, 512, 25.0)

    return records


def test_end_to_end_split_motion_fusion_and_error_inspection(tmp_path):
    records = _make_synthetic_dataset_records()

    # 1. Leakage-safe split
    manifest = generate_leakage_safe_splits(records, seed=42)
    va = manifest["video_assignments"]

    # Every Svanström IR/V stem pair must stay in the same partition
    for num in range(1, 7):
        assert va[f"IR_BIRD_{num:03d}"] == va[f"V_BIRD_{num:03d}"]
        assert va[f"IR_DRONE_{num:03d}"] == va[f"V_DRONE_{num:03d}"]
    # Every LAT drone recording session must stay in the same partition
    for sess_idx in range(1, 7):
        sess = f"2019092{sess_idx}_100000"
        assert va[f"{sess}_1_1"] == va[f"{sess}_1_2"]

    # 2. Extract 21 causal motion features across mixed 1080p / 512p / 256p resolutions
    df_feat = extract_dataset_motion_features(records, video_to_split=va, window_size=10, stride=2)
    assert len(df_feat) > 0
    for col in FEATURE_NAMES:
        assert col in df_feat.columns
        assert np.all(np.isfinite(df_feat[col].values))
    assert (df_feat["frame_index"] >= 10).all()

    tr = df_feat[df_feat["split"] == "train"].copy()
    val = df_feat[df_feat["split"] == "val"].copy()
    te = df_feat[df_feat["split"] == "test"].copy()
    assert len(tr) > 0 and len(val) > 0 and len(te) > 0

    # 3. Tune & train Kinematic RF strictly on Train/Val, then score Val and Test
    clf = KinematicRandomForestClassifier(n_estimators=40, max_depth=8, random_state=42)
    best_depth = clf.tune_and_fit(tr, val, depth_grid=[4, 8])
    assert best_depth in (4, 8)
    p_mot_val = clf.predict_proba(val)[:, 1]
    p_mot_te = clf.predict_proba(te)[:, 1]

    y_val = val["canonical_class_id"].values.astype(int)
    y_te = te["canonical_class_id"].values.astype(int)

    # Synthetic visual probabilities (noisy on a subset to exercise fusion)
    rng = np.random.default_rng(123)
    p_vis_val = np.clip(y_val * 0.85 + (1 - y_val) * 0.15 + rng.normal(0, 0.12, len(y_val)), 0.01, 0.99)
    p_vis_te = np.clip(y_te * 0.85 + (1 - y_te) * 0.15 + rng.normal(0, 0.12, len(y_te)), 0.01, 0.99)

    # 4. Validation-locked Late Fusion
    fus = evaluate_late_fusion(
        p_vis=p_vis_te,
        p_motion=p_mot_te,
        y_true=y_te,
        p_vis_val=p_vis_val,
        p_motion_val=p_mot_val,
        y_val=y_val,
    )
    assert 0.0 <= fus["best_visual_weight"] <= 1.0
    assert fus["best_accuracy"] >= 0.85
    cm = np.array(fus["best_confusion_matrix"])
    assert int(cm.sum()) == len(y_te)

    # 5. End-to-end error_analysis card generation on synthetic test crops
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    crop_paths = []
    for i in range(len(te)):
        cp = crops_dir / f"crop_{i:04d}.jpg"
        cv2.imwrite(str(cp), np.full((128, 128, 3), 120, dtype=np.uint8))
        crop_paths.append(str(cp))

    vis_df = pd.DataFrame({
        "crop_path": crop_paths,
        "dataset": te["dataset"].values,
        "modality": te["modality"].values,
        "class_name": te["canonical_class"].values,
        "canonical_class_id": y_te,
        "source_video_id": te["source_video_id"].values,
        "frame_index": te["frame_index"].values,
        "track_id": te["track_id"].values,
        "original_box_w": 20.0,
        "original_box_h": 15.0,
        "dino_mlp_p_drone": p_vis_te,
        "dino_svm_p_drone": p_vis_te,
        "hog_p_drone": p_vis_te,
    })
    mot_df = te.copy()
    mot_df["motion_p_drone"] = p_mot_te

    vis_csv = tmp_path / "visual_test_predictions.csv"
    mot_csv = tmp_path / "motion_test_predictions.csv"
    vis_df.to_csv(vis_csv, index=False)
    mot_df.to_csv(mot_csv, index=False)

    err_out = tmp_path / "errors_out"
    err_res = inspect_failure_cases(
        visual_csv=vis_csv,
        motion_csv=mot_csv,
        output_dir=err_out,
        visual_weight=fus["best_visual_weight"],
    )
    assert err_res["total_paired"] == len(te)
    assert Path(err_res["report_file"]).exists()
    assert (err_out / "error_cases.json").exists()
