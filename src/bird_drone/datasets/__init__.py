"""Dataset adapters for Svanström and LAT-BirdDrone."""

from bird_drone.datasets.base import BaseDatasetAdapter
from bird_drone.datasets.svanstrom import SvanstromDatasetAdapter
from bird_drone.datasets.lat_birddrone import LATBirdDroneDatasetAdapter

__all__ = [
    "BaseDatasetAdapter",
    "SvanstromDatasetAdapter",
    "LATBirdDroneDatasetAdapter",
]

