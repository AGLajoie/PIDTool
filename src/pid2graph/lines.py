from __future__ import annotations

import logging
import math
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from pid2graph.types import Arrowhead, BBox, LinePolyline, Point, SymbolDetection, TextDetection

logger = logging.getLogger(__name__)


def _point_to_segment_dist(px: float, py: float, a: Point, b: Point) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = px - a[0], py - a[1]
    c1 = vx * wx + vy * wy
    if c1 <= 0:
        return math.hypot(px - a[0], py - a[1])
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(px - b[0], py - b[1])
    t = c1 / c2
    proj_x = a[0] + t * vx
    proj_y = a[1] + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def mask_detections(
    binary_fg: np.ndarray,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    pad_px: int = 3,
) -> np.ndarray:
    """Zero out symbol and text bounding boxes so line tracing only sees piping."""
    masked = binary_fg.copy()
    h, w = masked.shape[:2]
    for s in symbols:
        x1 = max(0, int(s.bbox[0]) - pad_px)
        y1 = max(0, int(s.bbox[1]) - pad_px)
        x2 = min(w, int(s.bbox[2]) + pad_px)
        y2 = min(h, int(s.bbox[3]) + pad_px)
        masked[y1:y2, x1:x2] = 0
    for t in text_boxes:
        x1 = max(0, int(t.bbox[0]) - pad_px)
        y1 = max(0, int(t.bbox[1]) - pad_px)
        x2 = min(w, int(t.bbox[2]) + pad_px)
        y2 = min(h, int(t.bbox[3]) + pad_px)
        masked[y1:y2, x1:x2] = 0
    return masked


def _stitch_collinear_polylines(
    polylines: list[LinePolyline], gap_tol_px: float = 45.0, axis_tol_px: float = 3.0
) -> list[LinePolyline]:
    """Reconnect collinear horizontal/vertical polylines broken by text masks or crossings."""
    merged = list(polylines)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                p1, p2 = merged[i].points, merged[j].points
                if len(p1) < 2 or len(p2) < 2:
                    continue
                pairs = [
                    (p1[-1], p2[0], p1 + p2),
                    (p1[-1], p2[-1], p1 + list(reversed(p2))),
                    (p1[0], p2[0], list(reversed(p1)) + p2),
                    (p1[0], p2[-1], p2 + p1),
                ]
                for a, b, combined in pairs:
                    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
                    horiz = dy <= axis_tol_px and dx <= gap_tol_px
                    vert = dx <= axis_tol_px and dy <= gap_tol_px
                    if horiz or vert:
                        merged[i] = LinePolyline(
                            line_id=merged[i].line_id,
                            points=combined,
                            line_number=merged[i].line_number or merged[j].line_number,
                            direction=merged[i].direction,
                        )
                        merged.pop(j)
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    return merged


def _trace_skeleton_polylines(skel: np.ndarray, min_length_px: float = 12.0) -> tuple[list[LinePolyline], list[Point]]:
    """Trace 8-connected skeleton pixels into simplified polylines and junction nodes."""
    h, w = skel.shape
    ys, xs = np.where(skel > 0)
    fg_set = set(zip(xs.tolist(), ys.tolist()))
    if not fg_set:
        return [], []

    neighbors_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in fg_set:
        nbs = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in fg_set:
                    nbs.append(nb)
        neighbors_map[(x, y)] = nbs

    junctions = [pt for pt, nbs in neighbors_map.items() if len(nbs) >= 3]
    endpoints = [pt for pt, nbs in neighbors_map.items() if len(nbs) == 1]
    nodes = set(junctions) | set(endpoints)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[LinePolyline] = []
    line_idx = 1

    start_nodes = list(nodes) if nodes else [next(iter(fg_set))]
    for start in start_nodes:
        for nb in neighbors_map.get(start, []):
            edge_key = (min(start, nb), max(start, nb))
            if edge_key in visited_edges:
                continue
            path = [start, nb]
            visited_edges.add(edge_key)
            prev, curr = start, nb
            while curr not in nodes:
                next_cands = [p for p in neighbors_map[curr] if p != prev]
                if not next_cands:
                    break
                nxt = next_cands[0]
                ek = (min(curr, nxt), max(curr, nxt))
                if ek in visited_edges:
                    break
                visited_edges.add(ek)
                path.append(nxt)
                prev, curr = curr, nxt

            if len(path) >= 2:
                pts_arr = np.array(path, dtype=np.float32).reshape((-1, 1, 2))
                approx = cv2.approxPolyDP(pts_arr, epsilon=2.0, closed=False).reshape(-1, 2)
                pts = [(float(x), float(y)) for x, y in approx]
                length = sum(
                    math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                    for k in range(len(pts) - 1)
                )
                if length >= min_length_px:
                    polylines.append(LinePolyline(line_id=f"L_{line_idx:04d}", points=pts))
                    line_idx += 1

    junction_pts = [(float(x), float(y)) for x, y in junctions]
    return polylines, junction_pts


def _detect_arrowheads(
    binary_fg: np.ndarray, polylines: list[LinePolyline], max_dist_px: float = 14.0
) -> list[Arrowhead]:
    """Detect small triangular/compact contours near line endpoints as flow arrowheads."""
    contours, _ = cv2.findContours(binary_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrows: list[Arrowhead] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (15.0 <= area <= 450.0):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w / 2.0, y + h / 2.0
        for poly in polylines:
            if not poly.points:
                continue
            d_start = math.hypot(cx - poly.points[0][0], cy - poly.points[0][1])
            d_end = math.hypot(cx - poly.points[-1][0], cy - poly.points[-1][1])
            if min(d_start, d_end) <= max_dist_px:
                arrows.append(
                    Arrowhead(
                        tip=Point(cx, cy),
                        direction_vec=(1.0, 0.0) if d_end <= d_start else (-1.0, 0.0),
                        bbox=BBox(float(x), float(y), float(x + w), float(y + h)),
                    )
                )
                break
    return arrows


def extract_lines_and_arrows(
    binary_fg: np.ndarray,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    lines_cfg: dict[str, Any] | None = None,
) -> tuple[list[LinePolyline], list[Point], list[Arrowhead]]:
    """Extract piping polylines, junctions, and flow arrowheads from binary foreground."""
    line_cfg = (lines_cfg or {})
    pad_px = int(line_cfg.get("mask_pad_px", 3))
    min_len = float(line_cfg.get("min_segment_length_px", 12.0))
    gap_tol = float(line_cfg.get("stitch_gap_tol_px", 45.0))

    masked = mask_detections(binary_fg, symbols, text_boxes, pad_px=pad_px)
    skel = skeletonize(masked > 0).astype(np.uint8) * 255
    polylines, junctions = _trace_skeleton_polylines(skel, min_length_px=min_len)
    polylines = _stitch_collinear_polylines(polylines, gap_tol_px=gap_tol)
    arrows = _detect_arrowheads(binary_fg, polylines)

    img_h, img_w = binary_fg.shape[:2]
    filtered_polys: list[LinePolyline] = []
    for poly in polylines:
        if not poly.points:
            continue
        xs = [p[0] for p in poly.points]
        ys = [p[1] for p in poly.points]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        is_full_border = (span_x > 0.90 * img_w) and (span_y > 0.90 * img_h)
        is_bottom_table = (min(ys) > 0.78 * img_h) or (min(ys) > 930.0 and span_x > 0.25 * img_w)
        if is_full_border or is_bottom_table:
            continue
        filtered_polys.append(poly)
    polylines = filtered_polys

    logger.info(
        "Extracted %d polylines, %d junctions, %d arrowheads",
        len(polylines),
        len(junctions),
        len(arrows),
    )
    return polylines, junctions, arrows







