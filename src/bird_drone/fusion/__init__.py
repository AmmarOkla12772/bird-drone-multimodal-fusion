"""Visual-motion fusion modules."""

from bird_drone.fusion.pairing import evaluate_pairing_feasibility
from bird_drone.fusion.late_fusion import LateFusionClassifier, evaluate_late_fusion

__all__ = [
    "evaluate_pairing_feasibility",
    "LateFusionClassifier",
    "evaluate_late_fusion",
]
