from __future__ import annotations

import logging
import math
import re
from typing import Any

import networkx as nx

from pid2graph.lines import _point_to_segment_dist
from pid2graph.standards_parser import parse_dexpi_line_tag, parse_isa51_tag
from pid2graph.types import ArrowheadDetection, LinePolyline, Point2D, SymbolDetection, TextDetection

logger = logging.getLogger(__name__)

_EQUIP_TAG_RE = re.compile(r"^[PTHV]\d{3,5}[A-Z]?$", re.IGNORECASE)
_VALVE_TAG_RE = re.compile(r"^(?:PV|TV|FV|LV|HV|SV|V)\s*\d{2,5}(?:[.\-]\d{1,3})?$", re.IGNORECASE)


def _snap_to_symbols(
    pt: Point2D, symbols: list[SymbolDetection], tol_px: float
) -> tuple[str | None, Point2D]:
    best_id: str | None = None
    best_dist = tol_px
    best_pt = pt
    for s in symbols:
        cx = min(max(pt.x, s.bbox.x1), s.bbox.x2)
        cy = min(max(pt.y, s.bbox.y1), s.bbox.y2)
        d = math.hypot(pt.x - cx, pt.y - cy)
        if d <= best_dist:
            best_dist = d
            best_id = s.symbol_id
            best_pt = Point2D(cx, cy)
    return best_id, best_pt


def _snap_to_junctions(
    pt: Point2D, junctions: list[Point2D], tol_px: float
) -> tuple[str | None, Point2D]:
    best_id: str | None = None
    best_dist = tol_px
    best_pt = pt
    for idx, j in enumerate(junctions, start=1):
        d = math.hypot(pt.x - j.x, pt.y - j.y)
        if d <= best_dist:
            best_dist = d
            best_id = f"J_{idx:04d}"
            best_pt = j
    return best_id, best_pt


def build_process_graph(
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    polylines: list[LinePolyline],
    junctions: list[Point2D],
    arrowheads: list[ArrowheadDetection],
    cfg: dict[str, Any] | None = None,
) -> tuple[nx.DiGraph, list[TextDetection]]:
    """Assemble a directed process topology graph from symbols, OCR text, and traced lines."""
    topo_cfg = (cfg or {}).get("topology", {})
    snap_tol = float(topo_cfg.get("endpoint_snap_tol_px", 35.0))
    junction_tol = float(topo_cfg.get("junction_snap_tol_px", 12.0))
    tag_dist = float(topo_cfg.get("tag_attach_max_dist_px", 65.0))

    # 1. Match DEXPI piping line callouts to nearest polylines before node promotion
    remaining_text: list[TextDetection] = []
    for tb in text_boxes:
        parsed_line = parse_dexpi_line_tag(tb.text)
        if parsed_line.piping_class:
            cx = (tb.bbox.x1 + tb.bbox.x2) / 2.0
            cy = (tb.bbox.y1 + tb.bbox.y2) / 2.0
            best_poly: LinePolyline | None = None
            best_d = tag_dist
            for poly in polylines:
                for k in range(len(poly.points) - 1):
                    d = _point_to_segment_dist(cx, cy, poly.points[k], poly.points[k + 1])
                    if d < best_d:
                        best_d = d
                        best_poly = poly
            if best_poly is not None and not best_poly.line_number:
                best_poly.line_number = parsed_line.full_tag
                continue
        remaining_text.append(tb)

    # 2. Promote OCR tags to synthetic nodes when running without a trained detector (--no-model)
    all_symbols = list(symbols)
    unassigned_after_promotion: list[TextDetection] = []
    ocr_idx = 1
    for tb in remaining_text:
        txt = tb.text.strip()
        is_equip = bool(_EQUIP_TAG_RE.match(txt))
        is_valve = bool(_VALVE_TAG_RE.match(txt))
        is_inst = parse_isa51_tag(txt).is_valid_isa51
        if is_equip or is_valve or is_inst:
            label = "instrument_bubble" if is_inst else "equipment_tag"
            already_covered = any(
                abs(((s.bbox.x1 + s.bbox.x2) / 2.0) - ((tb.bbox.x1 + tb.bbox.x2) / 2.0)) < 45.0
                and abs(((s.bbox.y1 + s.bbox.y2) / 2.0) - ((tb.bbox.y1 + tb.bbox.y2) / 2.0)) < 45.0
                for s in all_symbols
            )
            if not already_covered:
                all_symbols.append(
                    SymbolDetection(
                        symbol_id=f"OCR_{ocr_idx:04d}",
                        label=label,
                        bbox=tb.bbox,
                        confidence=tb.confidence,
                        tag=txt,
                    )
                )
                ocr_idx += 1
                continue
        unassigned_after_promotion.append(tb)

    # 3. Attach remaining nearby text labels to symbols or polylines
    orphan_tags: list[TextDetection] = []
    for tb in unassigned_after_promotion:
        cx = (tb.bbox.x1 + tb.bbox.x2) / 2.0
        cy = (tb.bbox.y1 + tb.bbox.y2) / 2.0
        best_sym: SymbolDetection | None = None
        best_d = tag_dist
        for s in all_symbols:
            scx = (s.bbox.x1 + s.bbox.x2) / 2.0
            scy = (s.bbox.y1 + s.bbox.y2) / 2.0
            d = math.hypot(cx - scx, cy - scy)
            if d < best_d and not s.tag:
                best_d = d
                best_sym = s
        if best_sym is not None:
            best_sym.tag = tb.text.strip()
        else:
            orphan_tags.append(tb)

    # 4. Build NetworkX DiGraph
    graph = nx.DiGraph()
    for s in all_symbols:
        kind = "instrument" if "instrument" in s.label.lower() else "symbol"
        graph.add_node(
            s.symbol_id,
            kind=kind,
            label=s.label,
            tag=s.tag or "",
            confidence=s.confidence,
            bbox=[s.bbox.x1, s.bbox.y1, s.bbox.x2, s.bbox.y2],
        )

    for poly in polylines:
        if len(poly.points) < 2:
            continue
        p_start, p_end = poly.points[0], poly.points[-1]

        u_id, snapped_start = _snap_to_symbols(p_start, all_symbols, snap_tol)
        if u_id is None:
            u_id, snapped_start = _snap_to_junctions(p_start, junctions, junction_tol)
            if u_id is not None and u_id not in graph:
                graph.add_node(u_id, kind="junction", x=snapped_start.x, y=snapped_start.y)
        if u_id is None:
            u_id = f"DANGLE_S_{poly.line_id}"
            graph.add_node(u_id, kind="dangling", x=p_start.x, y=p_start.y)

        v_id, snapped_end = _snap_to_symbols(p_end, all_symbols, snap_tol)
        if v_id is None:
            v_id, snapped_end = _snap_to_junctions(p_end, junctions, junction_tol)
            if v_id is not None and v_id not in graph:
                graph.add_node(v_id, kind="junction", x=snapped_end.x, y=snapped_end.y)
        if v_id is None:
            v_id = f"DANGLE_E_{poly.line_id}"
            graph.add_node(v_id, kind="dangling", x=p_end.x, y=p_end.y)

        if u_id == v_id:
            continue

        pts = [(snapped_start.x, snapped_start.y)] + [
            (p.x, p.y) for p in poly.points[1:-1]
        ] + [(snapped_end.x, snapped_end.y)]

        graph.add_edge(
            u_id,
            v_id,
            line_id=poly.line_id,
            line_number=poly.line_number or "",
            points=pts,
        )

    return graph, orphan_tags