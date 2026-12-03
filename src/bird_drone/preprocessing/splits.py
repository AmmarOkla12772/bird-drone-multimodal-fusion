"""Leakage-safe, video-level dataset partitioning."""

from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import random
import re
from collections import defaultdict, Counter
import pandas as pd

from bird_drone.common.types import AnnotationRecord


def _resolve_split_group(dataset: str, video_id: str) -> str:
    """Resolve group identifier to prevent multi-clip session and cross-modal stem leakage."""
    if dataset == "lat_birddrone":
        # Drone clips are named YYYYMMDD_HHMMSS_part_subclip; group by recording session
        m = re.match(r"^(\d{8}_\d{6})_", video_id)
        if m:
            return f"lat_session_{m.group(1)}"
    elif dataset == "svanstrom":
        # Group matching IR_* and V_* stems (same CLASS_NUMBER) atomically across modalities
        m = re.match(r"^(?:IR|V)_([A-Z]+_\d+)$", video_id)
        if m:
            return f"svanstrom_stem_{m.group(1)}"
    return f"{dataset}_{video_id}"


def generate_leakage_safe_splits(
    records: List[AnnotationRecord],
    ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
    output_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Partition dataset recordings strictly by session/video group.
    Prevents frames, trajectories, or sub-clips from the same recording
    session from leaking across train, val, and test splits.
    """
    if ratios is None:
        ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    random.seed(seed)

    # 1. Group records by unique video and inspect primary metadata
    video_meta: Dict[str, Dict[str, Any]] = {}
    for r in records:
        vid = r.source_video_id
        if vid not in video_meta:
            video_meta[vid] = {
                "source_video_id": vid,
                "dataset": r.dataset,
                "modality": r.modality,
                "split_group": _resolve_split_group(r.dataset, vid),
                "classes": Counter(),
                "frame_count": 0,
            }
        video_meta[vid]["frame_count"] += 1
        if r.canonical_class:
            video_meta[vid]["classes"][r.canonical_class] += 1
        elif r.original_class:
            video_meta[vid]["classes"][f"unmapped_{r.original_class}"] += 1

    # Determine dominant class per video
    for vid, meta in video_meta.items():
        if meta["classes"]:
            top_cls = meta["classes"].most_common(1)[0][0]
        else:
            top_cls = "unknown"
        meta["dominant_class"] = top_cls

    # 2. Stratify split groups by (dataset, dominant_class) so paired RGB/IR stems move together
    strata_groups: Dict[Tuple[str, str], Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for vid, meta in video_meta.items():
        if meta["dominant_class"].startswith("unmapped_"):
            continue
        key = (meta["dataset"], meta["dominant_class"])
        strata_groups[key][meta["split_group"]].append(vid)

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for stratum_key, group_map in strata_groups.items():
        sorted_groups = sorted(group_map.keys())
        random.shuffle(sorted_groups)
        n = len(sorted_groups)

        n_train = int(round(n * ratios.get("train", 0.70)))
        n_val = int(round(n * ratios.get("val", 0.15)))

        # Ensure at least 1 group in val and test if stratum has >= 3 groups
        if n >= 3:
            n_val = max(1, n_val)
            n_train = min(n - 2, max(1, n_train))

        train_grps = sorted_groups[:n_train]
        val_grps = sorted_groups[n_train:n_train + n_val]
        test_grps = sorted_groups[n_train + n_val:]

        for g in train_grps:
            splits["train"].extend(sorted(group_map[g]))
        for g in val_grps:
            splits["val"].extend(sorted(group_map[g]))
        for g in test_grps:
            splits["test"].extend(sorted(group_map[g]))

    # Invert mapping: video_id -> split
    video_to_split: Dict[str, str] = {}
    for s_name, v_list in splits.items():
        for vid in v_list:
            video_to_split[vid] = s_name

    manifest_data = {
        "metadata": {
            "seed": seed,
            "ratios": ratios,
            "total_included_videos": len(video_to_split),
            "split_counts": {k: len(v) for k, v in splits.items()},
            "group_aware_sessions": True,
        },
        "video_assignments": video_to_split,
        "splits": splits,
    }

    # Save to disk if requested
    if output_dir:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        json_path = out_p / "split_manifest.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        # Also save CSV table
        rows = []
        for vid, split in video_to_split.items():
            meta = video_meta[vid]
            rows.append({
                "source_video_id": vid,
                "split_group": meta["split_group"],
                "split": split,
                "dataset": meta["dataset"],
                "modality": meta["modality"],
                "dominant_class": meta["dominant_class"],
                "frame_count": meta["frame_count"],
            })
        df = pd.DataFrame(rows)
        df.to_csv(out_p / "split_manifest.csv", index=False)

    return manifest_data
