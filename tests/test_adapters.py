"""Full-dataset integration tests for Svanström and LAT-BirdDrone adapters.

Run locally when both raw datasets are available:
    pytest -m integration -v
"""

from pathlib import Path
import pytest

from bird_drone.common.config import load_config
from bird_drone.datasets.svanstrom import SvanstromDatasetAdapter
from bird_drone.datasets.lat_birddrone import LATBirdDroneDatasetAdapter


@pytest.fixture
def config():
    return load_config()


@pytest.mark.integration
def test_svanstrom_adapter_discovery_and_decoding(config):
    sv_cfg = config["datasets"]["svanstrom"]
    root = Path(sv_cfg.get("resolved_root", ""))
    if not root.exists():
        pytest.skip(f"Svanström dataset not found at {root}; see DATASETS.md")

    adapter = SvanstromDatasetAdapter(root, sv_cfg)

    summary = adapter.discover(deep_video_check=False)
    assert summary.video_count >= 650
    assert summary.annotation_file_count == 650
    assert summary.modalities.get("IR") == 365
    assert summary.modalities.get("RGB") == 285

    meta = adapter.read_metadata()
    assert len(meta) == 650
    assert "CLASS" in meta.columns
    assert set(meta["CLASS"].unique()) == {"AIRPLANE", "BIRD", "DRONE", "HELICOPTER"}

    records = adapter.read_annotations(video_ids=["IR_AIRPLANE_001", "V_AIRPLANE_001"])
    assert len(records) > 0
    assert all(r.canonical_class is None for r in records)
    assert all(r.original_class == "AIRPLANE" for r in records)

    records_bird = adapter.read_annotations(video_ids=["IR_BIRD_001"])
    if records_bird:
        valid_recs = [r for r in records_bird if r.annotation_status == "valid"]
        if valid_recs:
            assert valid_recs[0].canonical_class == "bird"
            assert valid_recs[0].canonical_class_id == 0
            assert valid_recs[0].bbox is not None


@pytest.mark.integration
def test_lat_adapter_discovery_and_decoding(config):
    lat_cfg = config["datasets"]["lat_birddrone"]
    root = Path(lat_cfg.get("resolved_root", ""))
    if not root.exists():
        pytest.skip(f"LAT-BirdDrone dataset not found at {root}; see DATASETS.md")

    adapter = LATBirdDroneDatasetAdapter(root, lat_cfg)

    summary = adapter.discover(deep_video_check=False)
    assert summary.video_count == 75
    assert summary.modalities.get("IR") == 75

    meta = adapter.read_metadata()
    assert len(meta) == 75
    assert set(meta["class"].unique()) == {"bird", "drone"}

    records_bird = adapter.read_annotations(video_ids=["video_1"])
    assert len(records_bird) > 0
    assert all(r.canonical_class == "bird" for r in records_bird)
    assert all(r.canonical_class_id == 0 for r in records_bird)
    assert any(r.track_id is not None for r in records_bird)

    records_drone = adapter.read_annotations(video_ids=["20190926_095902_1_3"])
    assert len(records_drone) > 0
    assert all(r.canonical_class == "drone" for r in records_drone)
    assert all(r.canonical_class_id == 1 for r in records_drone)
