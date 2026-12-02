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
    boxes = sorted(boxes, key=lambda b: (b.bbox[1], b.bbox[0]))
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
            v_gap = bot.bbox[1] - cur.bbox[3]
            if v_gap > max_v_gap:
                break
            x_overlap = max(0.0, min(cur.bbox[2], bot.bbox[2]) - max(cur.bbox[0], bot.bbox[0]))
            min_w = max(1.0, min(cur.bbox[2] - cur.bbox[0], bot.bbox[2] - bot.bbox[0]))
            if v_gap >= -4.0 and (x_overlap / min_w) > 0.5:
                cur = TextDetection(
                    text=f"{cur.text.strip()} {bot.text.strip()}",
                    bbox=(min(cur.bbox[0], bot.bbox[0]),
                        min(cur.bbox[1], bot.bbox[1]),
                        max(cur.bbox[2], bot.bbox[2]),
                        max(cur.bbox[3], bot.bbox[3])),
                    conf=min(cur.conf, bot.conf),
                    angle=cur.angle,
                    category=cur.category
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
                        bbox=(min(xs), min(ys), max(xs), max(ys)),
                        conf=float(conf), angle=0,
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
                    TextDetection(text=txt, bbox=(x, y, x + w, y + h), conf=conf, angle=0)
                )
        except Exception as tess_exc:
            logger.error("OCR failed completely: %s", tess_exc)
            return []

    # Non-maximum suppression across scales
    raw_detections.sort(key=lambda d: d.conf, reverse=True)
    kept: list[TextDetection] = []
    for det in raw_detections:
        if any(compute_iou(det.bbox, prev.bbox) > iou_thresh for prev in kept):
            continue
        kept.append(det)

    # Merge two-line ISA-5.1 instrument bubble tags (e.g., TICSA + 4750.03)
    merged = _merge_vertical_bubble_text(kept)
    logger.info("OCR detected %d text boxes after merge", len(merged))
    return merged
class OCREngineRunner:
    """Wrapper supporting PaddleOCR, EasyOCR, and Tesseract fallback."""

    def __init__(self, preferred_engines: list[str] | None = None) -> None:
        self.engine_name: str = ""
        self._engine: Any = None
        engines = preferred_engines or ["paddle", "easyocr", "tesseract"]
        for name in engines:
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
                f"No OCR engine available among {engines}. "
                "Install paddleocr, easyocr, or tesseract-ocr."
            )
        logger.info("Initialized OCR backend: %s", self.engine_name)

    def infer_image(self, gray_tile: np.ndarray) -> list[tuple[str, BBox, float]]:
        import cv2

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
            for i in range(len(data["text"])):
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

# --- COMPATIBLE RUN_OCR_PIPELINE ---
def run_ocr_pipeline(
    gray_image: np.ndarray | None = None,
    ocr_cfg: dict[str, Any] | None = None,
    tile_size: int = 1024,
    tile_overlap: float = 0.20,
    runner: OCREngineRunner | None = None,
    *,
    gray: np.ndarray | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[TextDetection]:
    """Run OCR via a provided runner (such as MockOCREngine) or fallback engines, then merge stacked tags."""
    img = gray_image if gray_image is not None else gray
    if img is None:
        raise ValueError("gray_image must be provided")

    effective_cfg = ocr_cfg if ocr_cfg is not None else ((cfg or {}).get("ocr", {}) if cfg else {})
    min_conf = float(effective_cfg.get("min_confidence", 0.35))
    iou_thresh = float(effective_cfg.get("nms_iou_threshold", 0.45))

    raw_detections: list[TextDetection] = []
    if runner is not None:
        preds = runner.infer_image(img)
        for text, bbox, conf in preds:
            clean_txt = str(text).strip()
            if not clean_txt or float(conf) < min_conf:
                continue
            x1, y1, x2, y2 = bbox
            raw_detections.append(
                TextDetection(
                    text=clean_txt,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    conf=float(conf), angle=0,
                )
            )
    else:
        try:
            import easyocr

            reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            for scale in (1.0, 1.5):
                if scale != 1.0:
                    import cv2

                    scaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                else:
                    scaled = img
                for quad, text, conf in reader.readtext(scaled):
                    if float(conf) < min_conf or not str(text).strip():
                        continue
                    xs = [pt[0] / scale for pt in quad]
                    ys = [pt[1] / scale for pt in quad]
                    raw_detections.append(
                        TextDetection(
                            text=str(text).strip(),
                            bbox=(min(xs), min(ys), max(xs), max(ys)),
                            conf=float(conf), angle=0,
                        )
                    )
        except Exception as exc:
            logger.warning("EasyOCR unavailable (%s); falling back to pytesseract", exc)
            try:
                import pytesseract

                data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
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
                        TextDetection(text=txt, bbox=(x, y, x + w, y + h), conf=conf, angle=0)
                    )
            except Exception as tess_exc:
                logger.error("OCR failed completely: %s", tess_exc)
                return []

    raw_detections.sort(key=lambda d: d.conf, reverse=True)
    kept: list[TextDetection] = []
    for det in raw_detections:
        if any(compute_iou(det.bbox, prev.bbox) > iou_thresh for prev in kept):
            continue
        kept.append(det)

    merged = _merge_vertical_bubble_text(kept)
    logger.info("OCR detected %d text boxes after merge", len(merged))
    return merged













