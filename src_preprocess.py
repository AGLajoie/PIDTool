from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pid2graph.types import BBox

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Tile:
    x_offset: int
    y_offset: int
    image: np.ndarray


def load_and_preprocess(
    image_path: Path,
    deskew_max_angle: float = 5.0,
    adaptive_block_size: int = 35,
    adaptive_c: int = 15,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Load PNG, convert to grayscale, deskew via Hough/minAreaRect line angle median,
    and compute an inverted binary image (foreground lines/text = 255, background = 0).
    Returns: (deskewed_gray, binary_fg_mask, applied_angle_deg)
    """
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image at: {image_path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    angle = _estimate_skew_angle(gray, max_angle=deskew_max_angle)
    if abs(angle) > 0.05:
        gray = _rotate_bound(gray, -angle, border_val=255)
        logger.info("Deskewed image by %.2f deg", -angle)

    block_size = adaptive_block_size if adaptive_block_size % 2 == 1 else adaptive_block_size + 1
    binary_fg = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        adaptive_c,
    )
    return gray, binary_fg, angle


def _estimate_skew_angle(gray: np.ndarray, max_angle: float) -> float:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 1800, threshold=100, minLineLength=120, maxLineGap=10
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        # Normalize near-horizontal or near-vertical lines to [-45, 45]
        while deg > 45.0:
            deg -= 90.0
        while deg < -45.0:
            deg += 90.0
        if abs(deg) <= max_angle:
            angles.append(deg)

    if not angles:
        return 0.0
    return float(np.median(angles))


def _rotate_bound(image: np.ndarray, angle_deg: float, border_val: int = 255) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val
    )


def generate_tiles(image: np.ndarray, tile_size: int = 1024, overlap: float = 0.20) -> list[Tile]:
    """Slice an image into deterministic overlapping tiles."""
    h, w = image.shape[:2]
    if h <= tile_size and w <= tile_size:
        return [Tile(x_offset=0, y_offset=0, image=image)]

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))

    tiles: list[Tile] = []
    for y in ys:
        for x in xs:
            crop = image[y : min(y + tile_size, h), x : min(x + tile_size, w)]
            tiles.append(Tile(x_offset=x, y_offset=y, image=crop))
    logger.debug("Generated %d tiles (%dx%d, overlap=%.2f)", len(tiles), tile_size, tile_size, overlap)
    return tiles


def compute_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def nms_boxes(boxes: list[BBox], scores: list[float], iou_threshold: float) -> list[int]:
    """Deterministic class-agnostic Non-Maximum Suppression returning kept indices."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: (-scores[i], boxes[i][0], boxes[i][1]))
    keep: list[int] = []
    while order:
        curr = order.pop(0)
        keep.append(curr)
        order = [idx for idx in order if compute_iou(boxes[curr], boxes[idx]) < iou_threshold]
    return keep