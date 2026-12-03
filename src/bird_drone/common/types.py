"""Shared types and data classes for bird-drone recognition pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple, Dict, Any, List
import math


@dataclass(frozen=True)
class BoundingBox:
    """Bounding box in pixel coordinates: top-left (x, y) with width and height."""
    x: float
    y: float
    w: float
    h: float

    @property
    def x_min(self) -> float:
        return self.x

    @property
    def y_min(self) -> float:
        return self.y

    @property
    def x_max(self) -> float:
        return self.x + self.w

    @property
    def y_max(self) -> float:
        return self.y + self.h

    @property
    def center_x(self) -> float:
        return self.x + self.w / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def aspect_ratio(self) -> float:
        return self.w / self.h if self.h > 0 else 0.0

    def to_xywh(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)

    def to_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    def to_yolo(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        """Convert to YOLO format: normalized center_x, center_y, width, height."""
        if img_w <= 0 or img_h <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
        cx = self.center_x / img_w
        cy = self.center_y / img_h
        nw = self.w / img_w
        nh = self.h / img_h
        return (cx, cy, nw, nh)

    @classmethod
    def from_yolo(cls, cx: float, cy: float, nw: float, nh: float, img_w: int, img_h: int) -> BoundingBox:
        """Convert from YOLO normalized (cx, cy, nw, nh) to pixel (x, y, w, h)."""
        w = nw * img_w
        h = nh * img_h
        x = (cx * img_w) - (w / 2.0)
        y = (cy * img_h) - (h / 2.0)
        return cls(x=x, y=y, w=w, h=h)

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
        return cls(x=x1, y=y1, w=max(0.0, x2 - x1), h=max(0.0, y2 - y1))

    def validate(self, img_w: Optional[int] = None, img_h: Optional[int] = None) -> Tuple[bool, str]:
        """Validate bounding box geometry and optional boundary constraints."""
        for val, name in [(self.x, 'x'), (self.y, 'y'), (self.w, 'w'), (self.h, 'h')]:
            if math.isnan(val) or math.isinf(val):
                return False, f"Coordinate {name} is NaN or Inf: {val}"
        if self.w <= 0 or self.h <= 0:
            return False, f"Non-positive dimensions: w={self.w}, h={self.h}"
        if img_w is not None and img_h is not None:
            if self.x_min < 0 or self.y_min < 0 or self.x_max > img_w or self.y_max > img_h:
                # Slight boundary spill can happen, check severity
                spill_x = max(0.0, -self.x_min, self.x_max - img_w)
                spill_y = max(0.0, -self.y_min, self.y_max - img_h)
                if spill_x > 5.0 or spill_y > 5.0:
                    return False, f"Box exceeds image bounds ({img_w}x{img_h}): ({self.x:.1f}, {self.y:.1f}, {self.w:.1f}, {self.h:.1f})"
        return True, "valid"


@dataclass
class AnnotationRecord:
    """Canonical frame-level annotation representation."""
    dataset: str
    source_video_id: str
    source_path: str
    modality: str  # 'RGB', 'IR', 'UNKNOWN'
    frame_index: int
    timestamp_seconds: Optional[float] = None
    track_id: Optional[int] = None
    original_class: str = ""
    canonical_class: Optional[str] = None  # 'bird', 'drone', or None
    canonical_class_id: Optional[int] = None  # 0 for bird, 1 for drone, None if unmapped
    bbox_x: Optional[float] = None
    bbox_y: Optional[float] = None
    bbox_width: Optional[float] = None
    bbox_height: Optional[float] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    annotation_status: str = "valid"  # 'valid', 'target_absent', 'invalid_box', 'out_of_bounds', 'unmapped_class'
    notes: str = ""

    @property
    def bbox(self) -> Optional[BoundingBox]:
        if (self.bbox_x is not None and self.bbox_y is not None and
            self.bbox_width is not None and self.bbox_height is not None):
            return BoundingBox(self.bbox_x, self.bbox_y, self.bbox_width, self.bbox_height)
        return None

    def set_bbox(self, box: Optional[BoundingBox]) -> None:
        if box is not None:
            self.bbox_x = box.x
            self.bbox_y = box.y
            self.bbox_width = box.w
            self.bbox_height = box.h
        else:
            self.bbox_x = None
            self.bbox_y = None
            self.bbox_width = None
            self.bbox_height = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationAnomaly:
    """Represents a dataset or annotation anomaly identified during audit."""
    severity: str  # 'ERROR', 'WARNING', 'INFO'
    check_id: int
    check_name: str
    dataset: str
    source_video_id: str
    frame_index: Optional[int] = None
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetInventorySummary:
    """Summary of discovered files, media streams, and classes in a dataset."""
    dataset_name: str
    root_path: str
    total_files: int = 0
    total_size_bytes: int = 0
    file_extensions: Dict[str, int] = field(default_factory=dict)
    video_count: int = 0
    image_count: int = 0
    annotation_file_count: int = 0
    readable_videos: int = 0
    corrupt_files: List[str] = field(default_factory=list)
    modalities: Dict[str, int] = field(default_factory=dict)
    class_counts: Dict[str, int] = field(default_factory=dict)
    video_resolutions: Dict[str, int] = field(default_factory=dict)
    fps_distribution: Dict[str, int] = field(default_factory=dict)
    total_duration_sec: float = 0.0
    total_annotated_frames: int = 0
    valid_annotations: int = 0
    target_absent_frames: int = 0
    invalid_annotations: int = 0
    available_trajectories: int = 0
    trajectory_lengths: List[int] = field(default_factory=list)
    anomalies: List[ValidationAnomaly] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['anomalies'] = [a.to_dict() for a in self.anomalies]
        return d

