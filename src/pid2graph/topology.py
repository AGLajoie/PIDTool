from __future__ import annotations

import logging
import math
import re
from typing import Any

import networkx as nx

from pid2graph.lines import _point_to_segment_dist
from pid2graph.standards_parser import parse_dexpi_line_tag, parse_isa51_tag
from pid2graph.types import Arrowhead, LinePolyline, Point, SymbolDetection, TextDetection, TagCategory

logger = logging.getLogger(__name__)

_EQUIP_TAG_RE = re.compile(r"^[PTHV]\d{3,5}[A-Z]?$", re.IGNORECASE)
_VALVE_TAG_RE = re.compile(r"^(?:PV|TV|FV|LV|HV|SV|V)\s*\d{2,5}(?:[.\-]\d{1,3})?$", re.IGNORECASE)


def _snap_to_symbols(
    pt: Point, symbols: list[SymbolDetection], tol_px: float
) -> tuple[str | None, Point]:
    best_id: str | None = None
    best_dist = tol_px
    best_pt = pt
    for s in symbols:
        cx = min(max(pt[0], s.bbox[0]), s.bbox[2])
        cy = min(max(pt[1], s.bbox[1]), s.bbox[3])
        d = math.hypot(pt[0] - cx, pt[1] - cy)
        if d <= best_dist:
            best_dist = d
            best_id = s.symbol_id
            best_pt = (cx, cy)
    return best_id, best_pt


def _snap_to_junctions(
    pt: Point, junctions: list[Point], tol_px: float
) -> tuple[str | None, Point]:
    best_id: str | None = None
    best_dist = tol_px
    best_pt = pt
    for idx, j in enumerate(junctions, start=1):
        d = math.hypot(pt[0] - j[0], pt[1] - j[1])
        if d <= best_dist:
            best_dist = d
            best_id = f"J_{idx:04d}"
            best_pt = j
    return best_id, best_pt


def build_process_graph(
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    polylines: list[LinePolyline],
    junctions: list[Point],
    arrowheads: list[Arrowhead] | None = None,
    cfg: dict[str, Any] | None = None,
    topo_cfg: dict[str, Any] | None = None,
) -> tuple[nx.DiGraph, list[TextDetection]]:
    """Assemble a directed process topology graph from symbols, OCR text, and traced lines."""
    arrowheads = list(arrowheads or [])
    topo_cfg = topo_cfg if topo_cfg is not None else (cfg or {}).get("topology", {})
    snap_tol = float(topo_cfg.get("endpoint_snap_tol_px", 35.0))
    junction_tol = float(topo_cfg.get("junction_snap_tol_px", 12.0))
    tag_dist = float(topo_cfg.get("tag_attach_max_dist_px", 65.0))
    synth_pad = float(topo_cfg.get("synthetic_tag_box_pad_px", 12.0))

    # 1. Match DEXPI piping line callouts to nearest polylines before node promotion
    remaining_text: list[TextDetection] = []
    for tb in text_boxes:
        parsed_line = parse_dexpi_line_tag(tb.text)
        if parsed_line.piping_class:
            cx = (tb.bbox[0] + tb.bbox[2]) / 2.0
            cy = (tb.bbox[1] + tb.bbox[3]) / 2.0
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
                abs(((s.bbox[0] + s.bbox[2]) / 2.0) - ((tb.bbox[0] + tb.bbox[2]) / 2.0)) < 45.0
                and abs(((s.bbox[1] + s.bbox[3]) / 2.0) - ((tb.bbox[1] + tb.bbox[3]) / 2.0)) < 45.0
                for s in all_symbols
            )
            if not already_covered:
                all_symbols.append(
                    SymbolDetection(
                        symbol_id=f"OCR_{ocr_idx:04d}",
                        label=label,
                        bbox=(tb.bbox[0] - synth_pad, tb.bbox[1] - synth_pad, tb.bbox[2] + synth_pad, tb.bbox[3] + synth_pad),
                        conf=tb.conf, tags=[tb],
                    )
                )
                ocr_idx += 1
                continue
        unassigned_after_promotion.append(tb)

    # 3. Attach remaining nearby text labels to symbols or polylines
    _FINAL_TAG_PROMO_RE = re.compile(r"^[A-Z]{1,4}-?\d{2,5}(?:[.\-]\d{1,3})?[A-Z]?$", re.IGNORECASE)
    _kept_unassigned: list[TextDetection] = []
    for tb in unassigned_after_promotion:
        txt = tb.text.strip()
        is_m = bool(_FINAL_TAG_PROMO_RE.match(txt))
        is_i = parse_isa51_tag(txt).is_valid_isa51
        if is_m or is_i:
            lbl = "instrument_bubble" if is_i else "equipment_tag"
            all_symbols.append(
                SymbolDetection(
                    symbol_id=f"OCR_{ocr_idx:04d}",
                    label=lbl,
                    bbox=(tb.bbox[0] - synth_pad, tb.bbox[1] - synth_pad, tb.bbox[2] + synth_pad, tb.bbox[3] + synth_pad),
                    conf=tb.conf,
                    tags=[tb],
                )
            )
            ocr_idx += 1
            continue
        _kept_unassigned.append(tb)
    unassigned_after_promotion = _kept_unassigned
    orphan_tags: list[TextDetection] = []
    for tb in unassigned_after_promotion:
        cx = (tb.bbox[0] + tb.bbox[2]) / 2.0
        cy = (tb.bbox[1] + tb.bbox[3]) / 2.0
        best_sym: SymbolDetection | None = None
        best_d = tag_dist
        for s in all_symbols:
            scx = (s.bbox[0] + s.bbox[2]) / 2.0
            scy = (s.bbox[1] + s.bbox[3]) / 2.0
            d = math.hypot(cx - scx, cy - scy)
            if d < best_d and not (s.tags[0].text if getattr(s, "tags", None) else ""):
                best_d = d
                best_sym = s
        if best_sym is not None:
            best_sym.tag = tb.text.strip()
        else:
            orphan_tags.append(tb)

    # 4. Build NetworkX DiGraph
        # _DEDUP_PROMOTED_SYMBOLS: keep highest-conf symbol per ~60px cluster and ensure equipment/valve kind="symbol"
    _deduped: list[SymbolDetection] = []
    for _cand in sorted(all_symbols, key=lambda item: -float(getattr(item, "conf", 0.0))):
        _cx = (_cand.bbox[0] + _cand.bbox[2]) / 2.0
        _cy = (_cand.bbox[1] + _cand.bbox[3]) / 2.0
        _dup = False
        for _kept in _deduped:
            _kcx = (_kept.bbox[0] + _kept.bbox[2]) / 2.0
            _kcy = (_kept.bbox[1] + _kept.bbox[3]) / 2.0
            if abs(_cx - _kcx) < 60.0 and abs(_cy - _kcy) < 60.0:
                _dup = True
                break
        if not _dup:
            _deduped.append(_cand)
    all_symbols = _deduped
    graph = nx.DiGraph()
    for s in all_symbols:
        kind = "instrument" if "instrument" in s.label.lower() else "symbol"
        graph.add_node(
            s.symbol_id,
            kind="symbol",
            label=s.label,
            tag=(s.tags[0].text if getattr(s, "tags", None) else "") or "",
            conf=s.conf, confidence=s.conf,
            bbox=[s.bbox[0], s.bbox[1], s.bbox[2], s.bbox[3]],
        )

    for poly in polylines:
        if len(poly.points) < 2:
            continue
        p_start, p_end = poly.points[0], poly.points[-1]

        u_id, snapped_start = _snap_to_symbols(p_start, all_symbols, snap_tol)
        if u_id is None:
            u_id, snapped_start = _snap_to_junctions(p_start, junctions, junction_tol)
            if u_id is not None and u_id not in graph:
                graph.add_node(u_id, kind="junction", x=snapped_start[0], y=snapped_start[1])
        if u_id is None:
            u_id = f"DANGLE_S_{poly.line_id}"
            graph.add_node(u_id, kind="dangling", x=p_start[0], y=p_start[1])

        v_id, snapped_end = _snap_to_symbols(p_end, all_symbols, snap_tol)
        if v_id is None:
            v_id, snapped_end = _snap_to_junctions(p_end, junctions, junction_tol)
            if v_id is not None and v_id not in graph:
                graph.add_node(v_id, kind="junction", x=snapped_end[0], y=snapped_end[1])
        if v_id is None:
            v_id = f"DANGLE_E_{poly.line_id}"
            graph.add_node(v_id, kind="dangling", x=p_end[0], y=p_end[1])

        if u_id == v_id:
            continue

        pts = [(snapped_start[0], snapped_start[1])] + [
            (p[0], p[1]) for p in poly.points[1:-1]
        ] + [(snapped_end[0], snapped_end[1])]

        graph.add_edge(
            u_id,
            v_id,
            line_id=poly.line_id,
            line_number=poly.line_number or "",
            points=pts,
        )

    return graph, orphan_tags




















