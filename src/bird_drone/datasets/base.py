"""Abstract base class for dataset adapters."""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Dict, Any, Generator, Tuple
import cv2
import pandas as pd

from bird_drone.common.types import (
    DatasetInventorySummary,
    AnnotationRecord,
    ValidationAnomaly,
    BoundingBox,
)


class BaseDatasetAdapter(ABC):
    """Abstract interface for dataset discovery, parsing, and validation."""

    def __init__(self, root_dir: Path | str, config: Dict[str, Any]):
        self.root_dir = Path(root_dir)
        self.config = config
        self.name: str = self.config.get("name", self.__class__.__name__)

    @abstractmethod
    def discover(self, deep_video_check: bool = False, video_limit: Optional[int] = None) -> DatasetInventorySummary:
        """Scan directory and summarize files, media streams, and classes."""
        pass

    @abstractmethod
    def read_metadata(self) -> pd.DataFrame:
        """Read and normalize dataset-level recording metadata table."""
        pass

    @abstractmethod
    def read_annotations(
        self,
        video_ids: Optional[List[str]] = None,
        limit_videos: Optional[int] = None
    ) -> List[AnnotationRecord]:
        """Decode annotations into standardized AnnotationRecord objects."""
        pass

    @abstractmethod
    def validate_annotations(
        self,
        records: Optional[List[AnnotationRecord]] = None
    ) -> List[ValidationAnomaly]:
        """Perform validation checks on decoded records and return anomalies."""
        pass

    @abstractmethod
    def get_video_path(self, video_id: str) -> Optional[Path]:
        """Retrieve path to video file by video_id."""
        pass

    def get_frame(self, video_id: str, frame_index: int) -> Optional[Tuple[bool, Any]]:
        """Fetch a specific frame from a video using OpenCV."""
        v_path = self.get_video_path(video_id)
        if not v_path or not v_path.exists():
            return None

        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()
        return ret, frame

