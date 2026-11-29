from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pid2graph.preprocess import compute_iou
from pid2graph.types import BBox, TextDetection

logger = logging.getLogger(__name__)


def _merge_vertical_bubble_text(
    boxes: list[TextDetection], max_v_gap: float = 12.0
) -> list[TextDetection]:
    """Merge stacked ISA-5.1 bubble text (e.g., 'TICSA' above '4750.03') into one detection."""
    boxes = sorted(boxes, key=lambda b: (b.bbox.y1, b.bbox.x1))
    used = [False] * len(boxes)
    merged: list[TextDetection] = []
    for i, top in enumerate(boxes):
        if used[i]:
            continue
        cur = top
        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            bot = boxes[j]
            v_gap = bot.bbox.y1 - cur.bbox.y2
            if v_gap > max_v_gap:
                break
            x_overlap = max(0.0, min(cur.bbox.x2, bot.bbox.x2) - max(cur.bbox.x1, bot.bbox.x1))
            min_w = max(1.0, min(cur.bbox.x2 - cur.bbox.x1, bot.bbox.x2 - bot.bbox.x1))
            if v_gap >= -4.0 and (x_overlap / min_w) > 0.5:
                cur = TextDetection(
                    text=f"{cur.text.strip()} {bot.text.strip()}",
                    bbox=BBox(
                        min(cur.bbox.x1, bot.bbox.x1),
                        min(cur.bbox.y1, bot.bbox.y1),
                        max(cur.bbox.x2, bot.bbox.x2),
                        max(cur.bbox.y2, bot.bbox.y2),
                    ),
                    confidence=min(cur.confidence, bot.confidence),
                )
                used[j] = True
        merged.append(cur)
    return merged


def run_ocr_pipeline(
    gray: np.ndarray, cfg: dict[str, Any] | None = None
) -> list[TextDetection]:
    """Run multi-scale OCR with EasyOCR (or Tesseract fallback) and merge stacked bubble tags."""
    ocr_cfg = (cfg or {}).get("ocr", {})
    min_conf = float(ocr_cfg.get("min_confidence", 0.35))
    iou_thresh = float(ocr_cfg.get("nms_iou_threshold", 0.45))

    raw_detections: list[TextDetection] = []
    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        for scale in (1.0, 1.5):
            if scale != 1.0:
                import cv2

                img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            else:
                img = gray
            results = reader.readtext(img)
            for quad, text, conf in results:
                if float(conf) < min_conf or not str(text).strip():
                    continue
                xs = [pt[0] / scale for pt in quad]
                ys = [pt[1] / scale for pt in quad]
                raw_detections.append(
                    TextDetection(
                        text=str(text).strip(),
                        bbox=BBox(min(xs), min(ys), max(xs), max(ys)),
                        confidence=float(conf),
                    )
                )
    except Exception as exc:
        logger.warning("EasyOCR unavailable (%s); falling back to pytesseract", exc)
        try:
            import pytesseract

            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            for idx, txt in enumerate(data.get("text", [])):
                txt = str(txt).strip()
                conf = float(data["conf"][idx]) / 100.0
                if not txt or conf < min_conf:
                    continue
                x, y, w, h = (
                    float(data["left"][idx]),
                    float(data["top"][idx]),
                    float(data["width"][idx]),
                    float(data["height"][idx]),
                )
                raw_detections.append(
                    TextDetection(text=txt, bbox=BBox(x, y, x + w, y + h), confidence=conf)
                )
        except Exception as tess_exc:
            logger.error("OCR failed completely: %s", tess_exc)
            return []

    # Non-maximum suppression across scales
    raw_detections.sort(key=lambda d: d.confidence, reverse=True)
    kept: list[TextDetection] = []
    for det in raw_detections:
        if any(compute_iou(det.bbox, prev.bbox) > iou_thresh for prev in kept):
            continue
        kept.append(det)

    # Merge two-line ISA-5.1 instrument bubble tags (e.g., TICSA + 4750.03)
    merged = _merge_vertical_bubble_text(kept)
    logger.info("OCR detected %d text boxes after merge", len(merged))
    return merged