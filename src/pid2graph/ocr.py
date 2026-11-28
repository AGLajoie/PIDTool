from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np

from pid2graph.preprocess import Tile, generate_tiles, nms_boxes
from pid2graph.types import BBox, TagCategory, TextDetection

logger = logging.getLogger(__name__)


class OCREngineRunner:
    """Wrapper supporting PaddleOCR, EasyOCR, and Tesseract fallback."""

    def __init__(self, preferred_engines: list[str]) -> None:
        self.engine_name: str = ""
        self._engine: Any = None
        for name in preferred_engines:
            if name == "paddle":
                try:
                    from paddleocr import PaddleOCR  # type: ignore

                    self._engine = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
                    self.engine_name = "paddle"
                    break
                except Exception as exc:
                    logger.debug("PaddleOCR unavailable: %s", exc)
            elif name == "easyocr":
                try:
                    import easyocr  # type: ignore

                    self._engine = easyocr.Reader(["en"], gpu=False, verbose=False)
                    self.engine_name = "easyocr"
                    break
                except Exception as exc:
                    logger.debug("EasyOCR unavailable: %s", exc)
            elif name == "tesseract":
                try:
                    import pytesseract  # type: ignore

                    _ = pytesseract.get_tesseract_version()
                    self._engine = pytesseract
                    self.engine_name = "tesseract"
                    break
                except Exception as exc:
                    logger.debug("Tesseract unavailable: %s", exc)

        if not self.engine_name:
            raise RuntimeError(
                f"No OCR engine available among {preferred_engines}. "
                "Install paddleocr, easyocr, or tesseract-ocr."
            )
        logger.info("Initialized OCR backend: %s", self.engine_name)

    def infer_image(self, gray_tile: np.ndarray) -> list[tuple[str, BBox, float]]:
        rgb = cv2.cvtColor(gray_tile, cv2.COLOR_GRAY2RGB)
        results: list[tuple[str, BBox, float]] = []

        if self.engine_name == "paddle":
            raw = self._engine.ocr(rgb, cls=False)
            if raw and raw[0]:
                for line in raw[0]:
                    pts = np.array(line[0], dtype=np.float32)
                    text, conf = str(line[1][0]), float(line[1][1])
                    bbox: BBox = (
                        float(pts[:, 0].min()),
                        float(pts[:, 1].min()),
                        float(pts[:, 0].max()),
                        float(pts[:, 1].max()),
                    )
                    results.append((text, bbox, conf))

        elif self.engine_name == "easyocr":
            raw = self._engine.readtext(rgb)
            for pts_list, text, conf in raw:
                pts = np.array(pts_list, dtype=np.float32)
                bbox = (
                    float(pts[:, 0].min()),
                    float(pts[:, 1].min()),
                    float(pts[:, 0].max()),
                    float(pts[:, 1].max()),
                )
                results.append((str(text), bbox, float(conf)))

        elif self.engine_name == "tesseract":
            data = self._engine.image_to_data(
                rgb, output_type=self._engine.Output.DICT, config="--psm 6"
            )
            n = len(data["text"])
            for i in range(n):
                txt = str(data["text"][i]).strip()
                conf_raw = float(data["conf"][i])
                if not txt or conf_raw < 0:
                    continue
                x, y, w, h = (
                    float(data["left"][i]),
                    float(data["top"][i]),
                    float(data["width"][i]),
                    float(data["height"][i]),
                )
                results.append((txt, (x, y, x + w, y + h), conf_raw / 100.0))

        return results


def _rotate_tile(tile_img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0:
        return tile_img
    if angle == 90:
        return cv2.rotate(tile_img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 270:
        return cv2.rotate(tile_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported OCR rotation angle: {angle}")


def _unrotate_bbox(bbox: BBox, angle: int, orig_w: int, orig_h: int) -> BBox:
    x1, y1, x2, y2 = bbox
    if angle == 0:
        return (x1, y1, x2, y2)
    if angle == 90:
        # Forward 90 CW: (x, y) -> (orig_h - 1 - y, x)
        # Inverse: x_orig = y_rot, y_orig = orig_h - x_rot
        nx1, nx2 = y1, y2
        ny1, ny2 = orig_h - x2, orig_h - x1
        return (min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2))
    if angle == 270:
        # Forward 270 CW (90 CCW): (x, y) -> (y, orig_w - 1 - x)
        # Inverse: x_orig = orig_w - y_rot, y_orig = x_rot
        nx1, nx2 = orig_w - y2, orig_w - y1
        ny1, ny2 = x1, x2
        return (min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2))
    raise ValueError(f"Unsupported OCR rotation angle: {angle}")


def classify_text(text: str, compiled_rules: list[tuple[TagCategory, re.Pattern[str]]]) -> TagCategory:
    cleaned = text.strip().upper()
    for category, pattern in compiled_rules:
        if pattern.match(cleaned):
            return category
    return TagCategory.NOTE


def run_ocr_pipeline(
    gray_image: np.ndarray,
    ocr_cfg: dict[str, Any],
    tile_size: int = 1024,
    tile_overlap: float = 0.20,
    runner: OCREngineRunner | None = None,
) -> list[TextDetection]:
    """Run rotated OCR across overlapping tiles, merge via NMS, and classify P&ID tags."""
    engine = runner or OCREngineRunner(ocr_cfg.get("engines", ["paddle", "easyocr", "tesseract"]))
    rotations: list[int] = ocr_cfg.get("rotations", [0, 90, 270])
    min_conf: float = float(ocr_cfg.get("min_confidence", 0.50))
    iou_thresh: float = float(ocr_cfg.get("nms_iou_threshold", 0.45))

    rules_cfg: dict[str, str] = ocr_cfg.get("regex_rules", {})
    compiled_rules: list[tuple[TagCategory, re.Pattern[str]]] = []
    for key in ("instrument", "equipment", "line_number", "off_page"):
        if key in rules_cfg:
            compiled_rules.append((TagCategory(key), re.compile(rules_cfg[key], re.IGNORECASE)))

    tiles: list[Tile] = generate_tiles(gray_image, tile_size=tile_size, overlap=tile_overlap)
    raw_detections: list[TextDetection] = []

    for tile in tiles:
        th, tw = tile.image.shape[:2]
        for angle in rotations:
            rot_img = _rotate_tile(tile.image, angle)
            preds = engine.infer_image(rot_img)
            for text, rot_bbox, conf in preds:
                clean_txt = text.strip()
                if not clean_txt or conf < min_conf:
                    continue
                ux1, uy1, ux2, uy2 = _unrotate_bbox(rot_bbox, angle, tw, th)
                global_bbox: BBox = (
                    ux1 + tile.x_offset,
                    uy1 + tile.y_offset,
                    ux2 + tile.x_offset,
                    uy2 + tile.y_offset,
                )
                cat = classify_text(clean_txt, compiled_rules)
                raw_detections.append(
                    TextDetection(
                        text=clean_txt,
                        bbox=global_bbox,
                        conf=conf,
                        angle=angle,
                        category=cat,
                    )
                )

    if not raw_detections:
        return []

    # Boost tag-matching detections slightly during NMS so valid tags beat partial noise
    scores = [
        d.conf + (0.15 if d.category != TagCategory.NOTE else 0.0) for d in raw_detections
    ]
    keep_indices = nms_boxes([d.bbox for d in raw_detections], scores, iou_threshold=iou_thresh)
    merged = [raw_detections[i] for i in keep_indices]
    logger.info("OCR extracted %d merged text boxes (%d raw)", len(merged), len(raw_detections))
    return merged