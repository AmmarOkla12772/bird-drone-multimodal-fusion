"""Kinematic motion feature extraction and trajectory classification."""

from bird_drone.motion.features import extract_trajectory_features, extract_dataset_motion_features
from bird_drone.motion.classifier import KinematicRandomForestClassifier

__all__ = [
    "extract_trajectory_features",
    "extract_dataset_motion_features",
    "KinematicRandomForestClassifier",
]
