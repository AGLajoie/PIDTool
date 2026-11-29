from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_HYPERPARAMS_PATH = Path("config/hyperparameters.yaml")

DEFAULTS: dict[str, dict[str, Any]] = {
    "preprocess": {
        "tile_size": 1024,
        "tile_overlap": 0.20,
        "deskew_max_angle": 5.0,
        "adaptive_block_size": 35,
    },
    "detection": {
        "conf_threshold": 0.35,
        "nms_iou_threshold": 0.45,
        "imgsz": 1024,
        "epochs": 80,
        "batch": 8,
        "workers": 2,
    },
    "topology": {
        "endpoint_snap_tol_px": 22.0,
        "junction_snap_tol_px": 12.0,
        "tag_attach_max_dist_px": 65.0,
        "line_tag_max_dist_px": 45.0,
        "synthetic_tag_box_pad_px": 12.0,
        "symbol_dedup_radius_px": 60.0,
        "symbol_cover_tol_px": 45.0,
    },
}


def load_hyperparameters(
    hp_path: Path | str = DEFAULT_HYPERPARAMS_PATH,
    override_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load centralized hyperparameters and apply optional config overrides."""
    merged: dict[str, Any] = {
        "seed": 42,
        **{section: dict(values) for section, values in DEFAULTS.items()},
    }

    path = Path(hp_path)
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "seed" in loaded:
            merged["seed"] = loaded["seed"]
        for section, values in loaded.items():
            if isinstance(values, dict):
                merged.setdefault(section, {}).update(values)

    if override_cfg:
        if "seed" in override_cfg:
            merged["seed"] = override_cfg["seed"]
        for section, values in override_cfg.items():
            if isinstance(values, dict):
                merged.setdefault(section, {}).update(values)

    return merged
