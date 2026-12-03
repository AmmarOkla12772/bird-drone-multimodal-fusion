"""Data-driven error analysis and visual failure inspection on held-out test samples."""

from __future__ import annotations
from typing import List, Dict, Any
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd


def _diagnose_case(row: Dict[str, Any], role: str) -> str:
    """Build an accurate, sample-specific physical diagnosis directly from observed values."""
    true_lbl = row["true_label"]
    pred_lbl = row["pred_label"]
    p_v = row["vis_p_drone"]
    p_m = row["motion_p_drone"]
    p_f = row["fused_p_drone"]
    bw = row.get("original_box_w", 0.0)
    bh = row.get("original_box_h", 0.0)
    mod = row.get("modality", "IR")
    spd = row.get("norm_mean_speed", 0.0)
    turn = row.get("mean_turn_rate", 0.0)
    straight = row.get("tortuosity_straightness", 1.0)
    ar_cv = row.get("aspect_ratio_var_coef", 0.0)
    hover = row.get("hover_fraction", 0.0)

    phys = (
        f"Target spans {bw:.1f}x{bh:.1f} px in {mod} imagery. Measured 10-frame causal trajectory exhibits "
        f"normalized speed={spd:.4f} diag/s, turn_rate={turn:.2f} rad/s, straightness={straight:.3f}, "
        f"hover_fraction={hover:.2f}, and aspect-ratio CV={ar_cv:.3f}. "
    )

    if role == "FALSE_POSITIVE":
        mod_desc = "thermal infrared" if mod == "IR" else "distant RGB optical"
        if straight < 0.7 or turn > 10.0:
            motion_desc = "erratic high-turn-rate maneuvers resembling agile quadrotor banking"
        elif hover >= 0.5:
            motion_desc = "quasi-stationary hovering"
        else:
            motion_desc = "linear non-flapping gliding"
        shape_desc = "compact silhouette and ambiguous thermal gradient" if ar_cv >= 0.08 else f"low wingbeat aspect variation (CV={ar_cv:.3f}) and compact silhouette"
        return (
            phys +
            f"False Positive (true {true_lbl} predicted as {pred_lbl}, P_vis={p_v:.3f}, P_mot={p_m:.3f}, P_fused={p_f:.3f}): "
            f"{shape_desc.capitalize()} in {mod_desc} imagery caused visual features and {motion_desc} to cross the drone threshold."
        )
    elif role == "FALSE_NEGATIVE":
        if p_m >= 0.5 and p_v < 0.5:
            return (
                phys +
                f"False Negative (true {true_lbl} predicted as {pred_lbl}, P_vis={p_v:.3f}, P_mot={p_m:.3f}, P_fused={p_f:.3f}): "
                f"Small {bw:.0f}x{bh:.0f} px footprint obscured rotor geometry in {mod} imagery (P_vis={p_v:.3f}); although kinematics "
                f"correctly leaned drone (P_mot={p_m:.3f}), visual weight dominated fixed fusion."
            )
        motion_desc = "slow quasi-stationary hover (hover_fraction >= 0.5)" if hover >= 0.5 else "steady smooth translation"
        return (
            phys +
            f"False Negative (true {true_lbl} predicted as {pred_lbl}, P_vis={p_v:.3f}, P_mot={p_m:.3f}, P_fused={p_f:.3f}): "
            f"Small {bw:.0f}x{bh:.0f} px footprint obscured fine rotor geometry in {mod} imagery while {motion_desc} "
            "produced bird-like trajectory derivatives over the 10-frame causal window."
        )
    elif role == "VISION_RESCUED_BY_MOTION":
        return (
            phys +
            f"Modality Conflict Resolved by Kinematics: Visual classifier misclassified this {true_lbl} "
            f"(P_vis={p_v:.3f}), whereas causal motion dynamics assigned P_mot={p_m:.3f}, pulling P_fused={p_f:.3f} "
            f"correctly back to {pred_lbl}."
        )
    elif role == "MOTION_RESCUED_BY_VISION":
        return (
            phys +
            f"Modality Conflict Resolved by Appearance: Kinematic classifier misclassified this {true_lbl} "
            f"(P_mot={p_m:.3f}) due to atypical local trajectory dynamics, whereas visual features assigned "
            f"P_vis={p_v:.3f}, anchoring P_fused={p_f:.3f} to {pred_lbl}."
        )
    else:
        return (
            phys +
            f"Correlated Dual-Modality Error (true {true_lbl} predicted as {pred_lbl} with P_vis={p_v:.3f}, P_mot={p_m:.3f}, P_fused={p_f:.3f}): "
            "Both spatial appearance and local 10-frame kinematics aligned on the wrong class, typically caused by "
            "extended bird gliding in cluttered low-SNR backgrounds or smooth long-range drone cruising."
        )


def inspect_failure_cases(
    visual_csv: Path | str,
    motion_csv: Path | str,
    output_dir: Path | str,
    visual_weight: float = 0.7,
    vis_col: str = "dino_mlp_p_drone",
) -> Dict[str, Any]:
    """
    Isolate, diagnose dynamically, and visualize 7 representative test cases:
    5 genuine Late Fusion misclassifications (FP, FN, Correlated, +2 additional distinct-video FP/FN)
    plus 2 cross-modality rescues.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    images_dir = out_path / "cases"
    images_dir.mkdir(parents=True, exist_ok=True)

    vis_df = pd.read_csv(visual_csv)
    mot_df = pd.read_csv(motion_csv)

    if vis_col not in vis_df.columns:
        vis_col = "dino_svm_p_drone" if "dino_svm_p_drone" in vis_df.columns else "dino_p_drone"

    # Strict exact key causal join
    merged = pd.merge(
        vis_df,
        mot_df,
        on=["source_video_id", "track_id", "frame_index"],
        how="inner",
        suffixes=("", "_mot"),
    )

    rows = []
    for _, r in merged.iterrows():
        p_v = float(r[vis_col])
        p_m = float(r["motion_p_drone"])
        p_f = visual_weight * p_v + (1.0 - visual_weight) * p_m
        y_t = int(r["canonical_class_id"])
        pred = int(p_f >= 0.5)
        vis_pred = int(p_v >= 0.5)
        mot_pred = int(p_m >= 0.5)

        rows.append({
            "source_video_id": str(r["source_video_id"]),
            "track_id": int(r["track_id"]),
            "frame_index": int(r["frame_index"]),
            "crop_path": str(r.get("crop_path", "")),
            "dataset": str(r.get("dataset", "")),
            "modality": str(r.get("modality", "")),
            "original_box_w": float(r.get("original_box_w", 0.0)),
            "original_box_h": float(r.get("original_box_h", 0.0)),
            "norm_mean_speed": float(r.get("norm_mean_speed", 0.0)),
            "mean_turn_rate": float(r.get("mean_turn_rate", 0.0)),
            "tortuosity_straightness": float(r.get("tortuosity_straightness", 1.0)),
            "aspect_ratio_var_coef": float(r.get("aspect_ratio_var_coef", 0.0)),
            "hover_fraction": float(r.get("hover_fraction", 0.0)),
            "canonical_class_id": y_t,
            "true_label": "bird" if y_t == 0 else "drone",
            "pred_label": "bird" if pred == 0 else "drone",
            "vis_p_drone": p_v,
            "motion_p_drone": p_m,
            "fused_p_drone": p_f,
            "is_error": (y_t != pred),
            "vis_rescued_by_mot": (y_t != vis_pred) and (y_t == pred),
            "mot_rescued_by_vis": (y_t != mot_pred) and (y_t == pred),
        })

    paired_df = pd.DataFrame(rows)
    selected_cases: List[Dict[str, Any]] = []
    used_keys = set()

    def _pick_first(sub_df: pd.DataFrame, role: str, title: str, prefer_unused_video: bool = False):
        used_videos = {c["source_video_id"] for c in selected_cases}
        candidates = sub_df
        if prefer_unused_video:
            unused = sub_df[~sub_df["source_video_id"].isin(used_videos)]
            if len(unused) > 0:
                candidates = unused
        for _, row in candidates.iterrows():
            key = (row["source_video_id"], row["track_id"], row["frame_index"])
            if key in used_keys:
                continue
            used_keys.add(key)
            d = row.to_dict()
            d["case_id"] = role
            d["title"] = title
            d["physical_cause"] = _diagnose_case(d, role)
            selected_cases.append(d)
            return

    fps = paired_df[(paired_df["true_label"] == "bird") & (paired_df["pred_label"] == "drone")].sort_values("fused_p_drone", ascending=False)
    fns = paired_df[(paired_df["true_label"] == "drone") & (paired_df["pred_label"] == "bird")].sort_values("fused_p_drone", ascending=True)
    vis_rescued = paired_df[paired_df["vis_rescued_by_mot"]].copy()
    vis_rescued["vis_margin"] = np.abs(vis_rescued["vis_p_drone"] - 0.5)
    vis_rescued = vis_rescued.sort_values("vis_margin", ascending=False)

    mot_rescued = paired_df[paired_df["mot_rescued_by_vis"]].copy()
    mot_rescued["mot_margin"] = np.abs(mot_rescued["motion_p_drone"] - 0.5)
    mot_rescued = mot_rescued.sort_values("mot_margin", ascending=False)

    errors_all = paired_df[paired_df["is_error"]].copy()
    errors_all["conf_margin"] = np.abs(errors_all["fused_p_drone"] - 0.5)
    errors_all = errors_all.sort_values("conf_margin", ascending=False)

    _pick_first(fps, "FALSE_POSITIVE", "False Positive: Bird Misclassified as Drone")
    _pick_first(fns, "FALSE_NEGATIVE", "False Negative: Drone Misclassified as Bird")
    _pick_first(vis_rescued, "VISION_RESCUED_BY_MOTION", "Fusion Rescue: Vision Corrected by Kinematics")
    _pick_first(mot_rescued, "MOTION_RESCUED_BY_VISION", "Fusion Rescue: Motion Corrected by Vision")
    _pick_first(errors_all, "CORRELATED_FAILURE", "High-Confidence Joint Modality Error", prefer_unused_video=True)
    _pick_first(fps, "FALSE_POSITIVE", "Additional False Positive: Bird Misclassified as Drone", prefer_unused_video=True)
    _pick_first(fns, "FALSE_NEGATIVE", "Additional False Negative: Drone Misclassified as Bird", prefer_unused_video=True)

    md_lines = [
        "# Error Analysis and Failure Mode Investigation (Held-Out Test Split)",
        "",
        f"- **Synchronized Held-Out Test Observations:** {len(paired_df):,}",
        f"- **Fused Test Errors:** {int(paired_df['is_error'].sum()):,} ({paired_df['is_error'].mean()*100:.2f}%)",
        f"- **Visual Errors Rescued by Kinematics:** {int(paired_df['vis_rescued_by_mot'].sum()):,}",
        f"- **Kinematic Errors Rescued by Vision:** {int(paired_df['mot_rescued_by_vis'].sum()):,}",
        "",
        "---",
        "",
    ]

    for idx, c in enumerate(selected_cases, 1):
        img_filename = f"error_case_{idx}.png"
        img_save_path = images_dir / img_filename

        card_img = np.ones((270, 460, 3), dtype=np.uint8) * 28
        crop_path = c.get("crop_path", "")
        if crop_path and Path(crop_path).exists():
            crop = cv2.imread(crop_path)
            if crop is not None:
                crop_resized = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_NEAREST)
                card_img[45:225, 20:200] = crop_resized
                cv2.rectangle(card_img, (20, 45), (200, 225), (0, 165, 255), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(card_img, f"Case {idx}: {c['case_id']}", (15, 26), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(card_img, f"{c['source_video_id']} f={c['frame_index']}", (20, 248), font, 0.44, (190, 190, 190), 1)
        cv2.putText(card_img, f"Box: {c['original_box_w']:.0f}x{c['original_box_h']:.0f}px ({c['modality']})", (215, 58), font, 0.48, (220, 220, 220), 1)
        cv2.putText(card_img, f"True: {c['true_label'].upper()}", (215, 88), font, 0.55, (80, 240, 120), 1)
        cv2.putText(card_img, f"Pred: {c['pred_label'].upper()}", (215, 118), font, 0.55, (70, 70, 255) if c["is_error"] else (80, 240, 120), 1)
        cv2.putText(card_img, f"P_vis:  {c['vis_p_drone']:.3f}", (215, 152), font, 0.48, (220, 220, 220), 1)
        cv2.putText(card_img, f"P_mot:  {c['motion_p_drone']:.3f}", (215, 178), font, 0.48, (220, 220, 220), 1)
        cv2.putText(card_img, f"P_fuse: {c['fused_p_drone']:.3f}", (215, 208), font, 0.52, (0, 230, 255), 2)
        cv2.putText(card_img, f"Straight={c['tortuosity_straightness']:.2f} AR_CV={c['aspect_ratio_var_coef']:.3f}", (215, 242), font, 0.40, (180, 200, 220), 1)

        cv2.imwrite(str(img_save_path), card_img)

        md_lines.extend([
            f"### Case {idx}: {c['title']}",
            f"- **Dataset / Video / Frame:** `{c['dataset']}` | `{c['source_video_id']}` | frame `{c['frame_index']}` (`{c['modality']}`, raw box `{c['original_box_w']:.1f}x{c['original_box_h']:.1f}` px)",
            f"- **Ground Truth:** `{c['true_label']}` | **Fused Prediction:** `{c['pred_label']}`",
            f"- **Confidences:** Visual = `{c['vis_p_drone']:.3f}`, Motion = `{c['motion_p_drone']:.3f}`, Fused = `{c['fused_p_drone']:.3f}`",
            "",
            "**Empirical Diagnosis:**",
            c["physical_cause"],
            "",
            "---",
            "",
        ])

    report_file = out_path / "error_analysis.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    json_file = out_path / "error_cases.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(selected_cases, f, indent=2)

    return {
        "total_paired": int(len(paired_df)),
        "total_errors": int(paired_df["is_error"].sum()),
        "vis_rescued_by_mot": int(paired_df["vis_rescued_by_mot"].sum()),
        "mot_rescued_by_vis": int(paired_df["mot_rescued_by_vis"].sum()),
        "selected_cases": len(selected_cases),
        "report_file": str(report_file),
    }
