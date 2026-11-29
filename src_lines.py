from __future__ import annotations

import logging
import math
from typing import Any

import cv2
import networkx as nx
import numpy as np
from skimage.morphology import skeletonize

from pid2graph.types import Arrowhead, BBox, LinePolyline, Point, Segment, SymbolDetection, TextDetection

logger = logging.getLogger(__name__)


def mask_detections(
    binary_fg: np.ndarray,
    text_boxes: list[TextDetection],
    symbols: list[SymbolDetection],
    padding_px: int = 3,
) -> np.ndarray:
    """
    Erase detected text and symbol bboxes from the binary foreground mask (set to 0),
    leaving only process/signal lines and arrowheads.
    """
    masked = binary_fg.copy()
    h, w = masked.shape[:2]

    all_boxes: list[BBox] = [t.bbox for t in text_boxes] + [s.bbox for s in symbols]
    for x1, y1, x2, y2 in all_boxes:
        ix1 = max(0, int(math.floor(x1)) - padding_px)
        iy1 = max(0, int(math.floor(y1)) - padding_px)
        ix2 = min(w, int(math.ceil(x2)) + padding_px)
        iy2 = min(h, int(math.ceil(y2)) + padding_px)
        masked[iy1:iy2, ix1:ix2] = 0

    return masked


def detect_arrowheads(
    lines_fg: np.ndarray,
    min_area: int = 18,
    max_area: int = 250,
) -> list[Arrowhead]:
    """Detect filled triangular arrowheads via contour polygon approximation."""
    # Isolate solid filled blobs (arrowheads) using morphological opening
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(lines_fg, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    arrowheads: list[Arrowhead] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.08 * peri, True)
        if len(approx) != 3:
            continue

        pts = approx.reshape(3, 2).astype(np.float64)
        # Identify the sharpest vertex (tip) vs the base opposite it
        dists = [
            np.linalg.norm(pts[1] - pts[2]),
            np.linalg.norm(pts[0] - pts[2]),
            np.linalg.norm(pts[0] - pts[1]),
        ]
        # Shortest edge is typically the base of an isosceles flow arrow
        base_idx = int(np.argmin(dists))
        tip_pt = pts[base_idx]
        base_pts = np.delete(pts, base_idx, axis=0)
        base_center = base_pts.mean(axis=0)
        vec = tip_pt - base_center
        norm = float(np.linalg.norm(vec))
        if norm < 1e-3:
            continue
        unit_vec = (float(vec[0] / norm), float(vec[1] / norm))
        x, y, w, h = cv2.boundingRect(cnt)
        arrowheads.append(
            Arrowhead(
                tip=(float(tip_pt[0]), float(tip_pt[1])),
                base_center=(float(base_center[0]), float(base_center[1])),
                direction=unit_vec,
                bbox=(float(x), float(y), float(x + w), float(y + h)),
            )
        )
    logger.debug("Detected %d arrowheads", len(arrowheads))
    return arrowheads


def _snap_orthogonal(p1: Point, p2: Point, tol_deg: float) -> Segment:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    angle = abs(math.degrees(math.atan2(dy, dx)))
    if angle <= tol_deg or abs(angle - 180.0) <= tol_deg:
        ym = 0.5 * (p1[1] + p2[1])
        a, b = (p1[0], ym), (p2[0], ym)
        return Segment(p1=min(a, b), p2=max(a, b), orientation="H")
    if abs(angle - 90.0) <= tol_deg:
        xm = 0.5 * (p1[0] + p2[0])
        a, b = (xm, p1[1]), (xm, p2[1])
        return Segment(p1=min(a, b), p2=max(a, b), orientation="V")
    return Segment(p1=p1, p2=p2, orientation="D")


def _merge_collinear_segments(
    segments: list[Segment], dist_tol: float, gap_tol: float
) -> list[Segment]:
    """Merge collinear horizontal and vertical segments deterministically."""
    horz = [s for s in segments if s.orientation == "H"]
    vert = [s for s in segments if s.orientation == "V"]
    diag = [s for s in segments if s.orientation == "D"]

    merged_h = _merge_1d_axis(horz, is_horizontal=True, dist_tol=dist_tol, gap_tol=gap_tol)
    merged_v = _merge_1d_axis(vert, is_horizontal=False, dist_tol=dist_tol, gap_tol=gap_tol)
    return merged_h + merged_v + diag


def _merge_1d_axis(
    segs: list[Segment], is_horizontal: bool, dist_tol: float, gap_tol: float
) -> list[Segment]:
    if not segs:
        return []
    # Sort by transverse coordinate then longitudinal start
    key_fn = (lambda s: (s.p1[1], s.p1[0])) if is_horizontal else (lambda s: (s.p1[0], s.p1[1]))
    ordered = sorted(segs, key=key_fn)

    clusters: list[list[Segment]] = []
    for seg in ordered:
        trans = seg.p1[1] if is_horizontal else seg.p1[0]
        placed = False
        for cluster in clusters:
            c_trans = float(np.mean([c.p1[1] if is_horizontal else c.p1[0] for c in cluster]))
            if abs(trans - c_trans) <= dist_tol:
                cluster.append(seg)
                placed = True
                break
        if not placed:
            clusters.append([seg])

    out: list[Segment] = []
    for cluster in clusters:
        c_trans = float(np.mean([c.p1[1] if is_horizontal else c.p1[0] for c in cluster]))
        intervals = sorted(
            [(c.p1[0], c.p2[0]) if is_horizontal else (c.p1[1], c.p2[1]) for c in cluster]
        )
        cur_start, cur_end = intervals[0]
        for s_start, s_end in intervals[1:]:
            if s_start <= cur_end + gap_tol:
                cur_end = max(cur_end, s_end)
            else:
                out.append(
                    Segment((cur_start, c_trans), (cur_end, c_trans), "H")
                    if is_horizontal
                    else Segment((c_trans, cur_start), (c_trans, cur_end), "V")
                )
                cur_start, cur_end = s_start, s_end
        out.append(
            Segment((cur_start, c_trans), (cur_end, c_trans), "H")
            if is_horizontal
            else Segment((c_trans, cur_start), (c_trans, cur_end), "V")
        )
    return out


def _has_junction_dot(
    lines_fg: np.ndarray, pt: Point, radius_px: int, fill_ratio_thresh: float
) -> bool:
    """Check if an orthogonal crossing has a filled solder/junction dot in the original line mask."""
    h, w = lines_fg.shape[:2]
    cx, cy = int(round(pt[0])), int(round(pt[1]))
    x1, y1 = max(0, cx - radius_px), max(0, cy - radius_px)
    x2, y2 = min(w, cx + radius_px + 1), min(h, cy + radius_px + 1)
    patch = lines_fg[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    yy, xx = np.ogrid[y1:y2, x1:x2]
    circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius_px**2
    circle_pixels = patch[circle]
    if circle_pixels.size == 0:
        return False
    fill_ratio = float(np.count_nonzero(circle_pixels)) / float(circle_pixels.size)
    return fill_ratio >= fill_ratio_thresh


def extract_lines_and_arrows(
    binary_fg: np.ndarray,
    text_boxes: list[TextDetection],
    symbols: list[SymbolDetection],
    lines_cfg: dict[str, Any],
) -> tuple[list[LinePolyline], list[Point], list[Arrowhead]]:
    """
    Skeletonize masked lines, detect orthogonal segments, resolve junctions vs non-connecting
    crossings, trace polylines between endpoints/junctions, and associate flow arrowheads.
    """
    lines_fg = mask_detections(
        binary_fg,
        text_boxes,
        symbols,
        padding_px=int(lines_cfg.get("mask_padding_px", 3)),
    )
    arrowheads = detect_arrowheads(
        lines_fg,
        min_area=int(lines_cfg.get("arrowhead_min_area", 18)),
        max_area=int(lines_cfg.get("arrowhead_max_area", 250)),
    )

    skel = skeletonize(lines_fg > 0).astype(np.uint8) * 255
    raw_lines = cv2.HoughLinesP(
        skel,
        rho=1,
        theta=np.pi / 180,
        threshold=int(lines_cfg.get("hough_threshold", 25)),
        minLineLength=int(lines_cfg.get("hough_min_length", 18)),
        maxLineGap=int(lines_cfg.get("hough_max_gap", 8)),
    )
    if raw_lines is None:
        return [], [], arrowheads

    tol_deg = float(lines_cfg.get("ortho_angle_tol_deg", 6.0))
    snapped = [
        _snap_orthogonal((float(x1), float(y1)), (float(x2), float(y2)), tol_deg)
        for x1, y1, x2, y2 in raw_lines.reshape(-1, 4)
    ]
    merged = _merge_collinear_segments(
        snapped,
        dist_tol=float(lines_cfg.get("collinear_dist_tol_px", 6.0)),
        gap_tol=float(lines_cfg.get("collinear_gap_tol_px", 15.0)),
    )

    # Split segments at true T-junctions and dot-marked X-crossings; keep non-dot crossings separate
    junc_rad = float(lines_cfg.get("junction_radius_px", 6))
    dot_rad = int(lines_cfg.get("crossing_dot_radius_px", 5))
    dot_fill = float(lines_cfg.get("crossing_dot_fill_ratio", 0.55))

    split_points: dict[int, list[Point]] = {i: [s.p1, s.p2] for i, s in enumerate(merged)}
    junction_nodes: list[Point] = []

    for i, s1 in enumerate(merged):
        for j in range(i + 1, len(merged)):
            s2 = merged[j]
            if s1.orientation == "H" and s2.orientation == "V":
                h_seg, v_seg, h_idx, v_idx = s1, s2, i, j
            elif s1.orientation == "V" and s2.orientation == "H":
                h_seg, v_seg, h_idx, v_idx = s2, s1, j, i
            else:
                continue

            ix, iy = v_seg.p1[0], h_seg.p1[1]
            in_h = (h_seg.p1[0] - junc_rad) <= ix <= (h_seg.p2[0] + junc_rad)
            in_v = (v_seg.p1[1] - junc_rad) <= iy <= (v_seg.p2[1] + junc_rad)
            if not (in_h and in_v):
                continue

            pt = (ix, iy)
            # T-junction if intersection lies near an endpoint of either segment
            near_h_end = min(abs(ix - h_seg.p1[0]), abs(ix - h_seg.p2[0])) <= junc_rad
            near_v_end = min(abs(iy - v_seg.p1[1]), abs(iy - v_seg.p2[1])) <= junc_rad
            is_connected = near_h_end or near_v_end or _has_junction_dot(lines_fg, pt, dot_rad, dot_fill)

            if is_connected:
                split_points[h_idx].append(pt)
                split_points[v_idx].append(pt)
                junction_nodes.append(pt)

    # Build planar segment graph where non-connecting crossings remain disjoint paths
    seg_graph = nx.Graph()
    for idx, seg in enumerate(merged):
        pts = sorted(set(split_points[idx]))
        for a, b in zip(pts[:-1], pts[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) >= 2.0:
                seg_graph.add_edge(a, b)

    # Snap very close endpoints together (corners / slight Hough gaps)
    nodes = list(seg_graph.nodes)
    remap: dict[Point, Point] = {}
    for i, p in enumerate(nodes):
        if p in remap:
            continue
        remap[p] = p
        for q in nodes[i + 1 :]:
            if q not in remap and math.hypot(p[0] - q[0], p[1] - q[1]) <= junc_rad:
                remap[q] = p

    collapsed = nx.Graph()
    for u, v in seg_graph.edges:
        ru, rv = remap[u], remap[v]
        if ru != rv:
            collapsed.add_edge(ru, rv)

    # Extract maximal degree-2 polylines between terminals (degree != 2)
    polylines = _extract_polylines(collapsed, arrowheads)
    unique_junctions = [n for n, deg in collapsed.degree if deg >= 3]
    logger.info("Extracted %d polylines and %d junctions", len(polylines), len(unique_junctions))
    return polylines, unique_junctions, arrowheads


def _extract_polylines(g: nx.Graph, arrowheads: list[Arrowhead]) -> list[LinePolyline]:
    terminals = {n for n, d in g.degree if d != 2}
    visited_edges: set[tuple[Point, Point]] = set()
    polylines: list[LinePolyline] = []

    def edge_key(u: Point, v: Point) -> tuple[Point, Point]:
        return (u, v) if u <= v else (v, u)

    # Trace starting from every terminal node
    for start in sorted(terminals):
        for nbr in sorted(g.neighbors(start)):
            ek = edge_key(start, nbr)
            if ek in visited_edges:
                continue
            path = [start, nbr]
            visited_edges.add(ek)
            curr, prev = nbr, start
            while curr not in terminals:
                nexts = [n for n in g.neighbors(curr) if n != prev]
                if not nexts:
                    break
                nxt = nexts[0]
                ek2 = edge_key(curr, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, curr = curr, nxt

            polylines.append(
                LinePolyline(
                    line_id=f"L_{len(polylines) + 1:04d}",
                    points=path,
                    direction=_infer_polyline_direction(path, arrowheads),
                )
            )
    return polylines


def _infer_polyline_direction(points: list[Point], arrowheads: list[Arrowhead]) -> str:
    if len(points) < 2 or not arrowheads:
        return "undirected"
    votes_fwd = 0
    votes_rev = 0
    for arrow in arrowheads:
        for p1, p2 in zip(points[:-1], points[1:]):
            dist = _point_to_segment_dist(arrow.tip, p1, p2)
            if dist <= 12.0:
                seg_vec = (p2[0] - p1[0], p2[1] - p1[1])
                norm = math.hypot(*seg_vec)
                if norm < 1e-3:
                    continue
                dot = (seg_vec[0] / norm) * arrow.direction[0] + (seg_vec[1] / norm) * arrow.direction[1]
                if dot > 0.7:
                    votes_fwd += 1
                elif dot < -0.7:
                    votes_rev += 1
    if votes_fwd > votes_rev:
        return "forward"
    if votes_rev > votes_fwd:
        return "reverse"
    return "undirected"


def _point_to_segment_dist(p: Point, a: Point, b: Point) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    c1 = vx * wx + vy * wy
    if c1 <= 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(p[0] - b[0], p[1] - b[1])
    t = c1 / c2
    proj = (a[0] + t * vx, a[1] + t * vy)
    return math.hypot(p[0] - proj[0], p[1] - proj[1])