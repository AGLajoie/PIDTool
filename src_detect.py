from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from pid2graph.infer import run_tiled_yolo_inference
from pid2graph.types import SymbolDetection

logger = logging.getLogger(__name__)


def detect_symbols(
    gray_image: np.ndarray,
    det_cfg: dict[str, Any],
    tile_size: int = 1024,
    tile_overlap: float = 0.20,
    no_model: bool = False,
    weights_override: Path | None = None,
) -> list[SymbolDetection]:
    """
    Dispatch symbol detection. When `no_model=True`, returns an empty list so
    topology relies solely on OCR tags and line intersections.
    """
    if no_model:
        logger.info("Running in --no-model mode: skipping YOLO symbol detection.")
        return []

    weights = weights_override or Path(det_cfg.get("weights_path", "weights/pid_yolo.pt"))
    raw_map = det_cfg.get("class_map", {})
    class_map = {int(k): str(v) for k, v in raw_map.items()}

    return run_tiled_yolo_inference(
        gray_image=gray_image,
        weights_path=weights,
        class_map=class_map,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        conf_threshold=float(det_cfg.get("conf_threshold", 0.35)),
        nms_iou_threshold=float(det_cfg.get("nms_iou_threshold", 0.45)),
    )