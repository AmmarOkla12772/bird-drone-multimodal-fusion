"""Automated visual quality assurance and diagnostic contact sheet generator."""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
import random
import cv2
import numpy as np
import pandas as pd

from bird_drone.common.types import AnnotationRecord, ValidationAnomaly
from bird_drone.datasets.base import BaseDatasetAdapter


def draw_bounding_box(
    img: np.ndarray,
    rec: AnnotationRecord,
    color: tuple = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """Draw bounding box and label metadata onto an image."""
    annotated = img.copy()
    if rec.bbox is None:
        return annotated

    box = rec.bbox
    x1, y1 = int(round(box.x_min)), int(round(box.y_min))
    x2, y2 = int(round(box.x_max)), int(round(box.y_max))

    # Clamp coordinates to image boundaries for safe drawing
    h_img, w_img = annotated.shape[:2]
    x1_c, y1_c = max(0, min(w_img - 1, x1)), max(0, min(h_img - 1, y1))
    x2_c, y2_c = max(0, min(w_img - 1, x2)), max(0, min(h_img - 1, y2))

    cv2.rectangle(annotated, (x1_c, y1_c), (x2_c, y2_c), color, thickness)

    label_text = f"{rec.canonical_class or rec.original_class} | f{rec.frame_index} | {int(box.w)}x{int(box.h)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    txt_th = 1
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, txt_th)

    # Background banner for text readability
    bg_y1 = max(0, y1_c - th - baseline - 4)
    bg_y2 = y1_c
    cv2.rectangle(annotated, (x1_c, bg_y1), (min(w_img, x1_c + tw + 6), bg_y2), color, -1)
    cv2.putText(annotated, label_text, (x1_c + 3, bg_y2 - baseline), font, font_scale, (0, 0, 0), txt_th, cv2.LINE_AA)

    return annotated


def create_contact_sheet(
    tiles: List[np.ndarray],
    grid_size: tuple[int, int] = (2, 4),
    tile_size: tuple[int, int] = (320, 240),
    title: str = ""
) -> np.ndarray:
    """Compose multiple image tiles into a single grid contact sheet."""
    rows, cols = grid_size
    max_tiles = rows * cols
    selected_tiles = tiles[:max_tiles]

    tw, th = tile_size
    title_height = 40 if title else 0
    sheet = np.zeros((rows * th + title_height, cols * tw, 3), dtype=np.uint8)

    if title:
        cv2.putText(sheet, title, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    for idx, tile in enumerate(selected_tiles):
        r = idx // cols
        c = idx % cols
        y_offset = r * th + title_height
        x_offset = c * tw

        # Resize tile to uniform grid cell
        resized = cv2.resize(tile, (tw, th))
        sheet[y_offset:y_offset + th, x_offset:x_offset + tw] = resized

    return sheet


def generate_diagnostic_samples(
    records: List[AnnotationRecord],
    adapters: Dict[str, BaseDatasetAdapter],
    output_dir: Path | str,
    seed: int = 42,
    max_samples_per_category: int = 8
) -> Dict[str, Any]:
    """Generate categorized diagnostic image samples and contact sheets."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    random.seed(seed)

    # Categories to sample
    valid_records = [r for r in records if r.annotation_status == "valid" and r.bbox is not None]

    categories = {
        "rgb_bird": [r for r in valid_records if r.modality == "RGB" and r.canonical_class == "bird"],
        "rgb_drone": [r for r in valid_records if r.modality == "RGB" and r.canonical_class == "drone"],
        "ir_bird": [r for r in valid_records if r.modality == "IR" and r.canonical_class == "bird"],
        "ir_drone": [r for r in valid_records if r.modality == "IR" and r.canonical_class == "drone"],
        "small_target": [r for r in valid_records if r.bbox.area <= 400.0],
        "large_target": [r for r in valid_records if r.bbox.area >= 2500.0],
        "anomalies": [r for r in records if r.annotation_status in ("out_of_bounds", "invalid_box")],
    }

    manifest_rows = []
    generated_sheets = []

    for cat_name, cat_recs in categories.items():
        if not cat_recs:
            continue

        sampled = random.sample(cat_recs, min(len(cat_recs), max_samples_per_category))
        tiles = []

        for rec in sampled:
            adapter = adapters.get(rec.dataset)
            if not adapter:
                continue

            frame_res = adapter.get_frame(rec.source_video_id, rec.frame_index)
            if not frame_res or not frame_res[0]:
                continue

            frame = frame_res[1]
            # Color code: Bird = Light Green (80, 220, 80), Drone = Cyan (255, 200, 0), Anomaly = Orange/Red (0, 0, 255)
            if rec.annotation_status != "valid":
                color = (0, 0, 255)
            elif rec.canonical_class == "bird":
                color = (80, 220, 80)
            else:
                color = (255, 200, 0)

            annotated_frame = draw_bounding_box(frame, rec, color=color, thickness=2)
            tiles.append(annotated_frame)

            # Record provenance
            manifest_rows.append({
                "category": cat_name,
                "dataset": rec.dataset,
                "source_video_id": rec.source_video_id,
                "frame_index": rec.frame_index,
                "timestamp_seconds": rec.timestamp_seconds,
                "modality": rec.modality,
                "class": rec.canonical_class or rec.original_class,
                "status": rec.annotation_status,
                "bbox_x": rec.bbox.x if rec.bbox else None,
                "bbox_y": rec.bbox.y if rec.bbox else None,
                "bbox_w": rec.bbox.w if rec.bbox else None,
                "bbox_h": rec.bbox.h if rec.bbox else None,
                "area_px": rec.bbox.area if rec.bbox else None,
            })

        if tiles:
            # Create contact sheet
            n_cols = 4 if len(tiles) >= 4 else len(tiles)
            n_rows = (len(tiles) + n_cols - 1) // n_cols
            sheet_title = f"Diagnostic QA: {cat_name.upper()} (n={len(tiles)})"
            sheet = create_contact_sheet(tiles, grid_size=(n_rows, n_cols), tile_size=(320, 240), title=sheet_title)

            sheet_filename = f"contact_sheet_{cat_name}.png"
            sheet_file_path = out_path / sheet_filename
            cv2.imwrite(str(sheet_file_path), sheet)
            generated_sheets.append(str(sheet_file_path))

    # Save manifest table
    if manifest_rows:
        df_manifest = pd.DataFrame(manifest_rows)
        manifest_csv_path = out_path / "samples_manifest.csv"
        df_manifest.to_csv(manifest_csv_path, index=False)

    return {
        "generated_sheets": generated_sheets,
        "sample_count": len(manifest_rows),
        "manifest_path": str(out_path / "samples_manifest.csv") if manifest_rows else "",
    }

