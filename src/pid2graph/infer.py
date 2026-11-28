from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pid2graph.preprocess import generate_tiles, nms_boxes
from pid2graph.types import BBox, SymbolDetection

logger = logging.getLogger(__name__)


def run_tiled_yolo_inference(
    gray_image: np.ndarray,
    weights_path: Path,
    class_map: dict[int, str],
    tile_size: int = 1024,
    tile_overlap: float = 0.20,
    conf_threshold: float = 0.35,
    nms_iou_threshold: float = 0.45,
) -> list[SymbolDetection]:
    """Run deterministic tiled YOLOv8 inference on CPU/GPU and merge detections via NMS."""
    from ultralytics import YOLO  # type: ignore

    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights not found at: {weights_path}")

    model = YOLO(str(weights_path))
    tiles = generate_tiles(gray_image, tile_size=tile_size, overlap=tile_overlap)

    raw_boxes: list[BBox] = []
    raw_scores: list[float] = []
    raw_labels: list[str] = []

    for tile in tiles:
        rgb_tile = cv2.cvtColor(tile.image, cv2.COLOR_GRAY2RGB)
        preds = model.predict(
            source=rgb_tile,
            imgsz=tile_size,
            conf=conf_threshold,
            device="cpu",
            verbose=False,
        )
        if not preds or preds[0].boxes is None:
            continue
        boxes_xyxy = preds[0].boxes.xyxy.cpu().numpy()
        confs = preds[0].boxes.conf.cpu().numpy()
        clss = preds[0].boxes.cls.cpu().numpy().astype(int)

        for box, score, cls_id in zip(boxes_xyxy, confs, clss):
            gbox: BBox = (
                float(box[0]) + tile.x_offset,
                float(box[1]) + tile.y_offset,
                float(box[2]) + tile.x_offset,
                float(box[3]) + tile.y_offset,
            )
            raw_boxes.append(gbox)
            raw_scores.append(float(score))
            raw_labels.append(class_map.get(int(cls_id), f"class_{cls_id}"))

    keep = nms_boxes(raw_boxes, raw_scores, iou_threshold=nms_iou_threshold)
    detections = [
        SymbolDetection(
            symbol_id=f"SYM_{idx + 1:04d}",
            label=raw_labels[k],
            bbox=raw_boxes[k],
            conf=raw_scores[k],
        )
        for idx, k in enumerate(keep)
    ]
    logger.info("YOLO detected %d symbols (%d raw across %d tiles)", len(detections), len(raw_boxes), len(tiles))
    return detections