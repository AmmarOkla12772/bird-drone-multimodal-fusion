"""Configuration loader for datasets, paths, and experiments."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Optional
import yaml


def find_project_root() -> Path:
    """Locate the project root directory by searching upward for markers."""
    current = Path(__file__).resolve().parent
    for p in [current] + list(current.parents):
        if (p / "configs" / "datasets.yaml").exists() or (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load and resolve datasets configuration."""
    project_root = find_project_root()
    if config_path is None:
        target = project_root / "configs" / "datasets.yaml"
    else:
        target = Path(config_path)
        if not target.is_absolute():
            target = project_root / target

    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    with open(target, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve dataset paths relative to project root
    for d_key, d_val in cfg.get("datasets", {}).items():
        if "root_dir" in d_val:
            raw_path = Path(d_val["root_dir"])
            if not raw_path.is_absolute():
                resolved = (project_root / raw_path).resolve()
            else:
                resolved = raw_path
            d_val["resolved_root"] = str(resolved)
            d_val["exists"] = resolved.exists()

    # Resolve output directories
    outputs = cfg.get("output", {})
    resolved_outputs = {}
    for out_key, out_val in outputs.items():
        out_path = Path(out_val)
        if not out_path.is_absolute():
            out_path = (project_root / out_path).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        resolved_outputs[out_key] = str(out_path)
    cfg["resolved_output"] = resolved_outputs

    return cfg

