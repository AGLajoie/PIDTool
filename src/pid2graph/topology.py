from __future__ import annotations

import logging
import math
import re
from typing import Any

import networkx as nx

from pid2graph.lines import _point_to_segment_dist
from pid2graph.preprocess import compute_iou
from pid2graph.types import (
    BBox,
    LinePolyline,
    Point,
    SymbolDetection,
    TagCategory,
    TextDetection,
)

logger = logging.getLogger(__name__)


def build_process_graph(
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    polylines: list[LinePolyline],
    junctions: list[Point],
    topo_cfg: dict[str, Any],
) -> tuple[nx.DiGraph, list[TextDetection]]:
    """
    Assemble a directed process-topology graph in NetworkX:
      - Nodes: detected symbols + OCR-only equipment/instrument/off-page tags (when --no-model or unmatched)
      - Edges: line polylines joining snapped nodes + off-page reference links
    Returns: (graph, orphan_tags)
    """
    snap_tol = float(topo_cfg.get("endpoint_snap_tol_px", 22.0))
    tag_max_dist = float(topo_cfg.get("tag_attach_max_dist_px", 65.0))
    line_tag_max_dist = float(topo_cfg.get("line_tag_max_dist_px", 45.0))
    synth_pad = float(topo_cfg.get("synthetic_tag_box_pad_px", 12))

    graph = nx.DiGraph()

    # Working copy of symbol detections
    active_symbols: list[SymbolDetection] = [
        SymbolDetection(
            symbol_id=s.symbol_id,
            label=s.label,
            bbox=s.bbox,
            conf=s.conf,
            tags=list(s.tags),
        )
        for s in symbols
    ]

    # Separate line numbers from entity tags
    line_tags = [t for t in text_boxes if t.category == TagCategory.LINE_NUMBER]
    entity_tags = [
        t
        for t in text_boxes
        if t.category in {TagCategory.EQUIPMENT, TagCategory.INSTRUMENT, TagCategory.OFF_PAGE}
    ]

    # Attach entity OCR tags to nearest symbol via overlap + center distance rule
    unmatched_entity_tags: list[TextDetection] = []
    for tag in entity_tags:
        best_sym: SymbolDetection | None = None
        best_score = float("inf")
        for sym in active_symbols:
            iou = compute_iou(tag.bbox, sym.bbox)
            dist = _bbox_distance(tag.bbox, sym.bbox)
            if iou > 0.0 or dist <= tag_max_dist:
                # Overlap strongly preferred (negative penalty)
                score = dist - (1000.0 * iou)
                if score < best_score:
                    best_score = score
                    best_sym = sym
        if best_sym is not None:
            best_sym.tags.append(tag)
        else:
            unmatched_entity_tags.append(tag)

    # Promote unmatched equipment/instrument/off-page tags to synthetic nodes
    # (handles --no-model mode and equipment labels drawn outside symbol boxes)
    orphan_tags: list[TextDetection] = []
    for idx, tag in enumerate(unmatched_entity_tags):
        x1, y1, x2, y2 = tag.bbox
        padded_bbox: BBox = (x1 - synth_pad, y1 - synth_pad, x2 + synth_pad, y2 + synth_pad)
        label_map = {
            TagCategory.EQUIPMENT: "equipment_tag",
            TagCategory.INSTRUMENT: "instrument_bubble",
            TagCategory.OFF_PAGE: "off_page_connector",
        }
        active_symbols.append(
            SymbolDetection(
                symbol_id=f"OCR_{idx + 1:04d}",
                label=label_map[tag.category],
                bbox=padded_bbox,
                conf=tag.conf,
                tags=[tag],
            )
        )

    # Register symbol nodes
    for sym in active_symbols:
        primary_tag = sym.tags[0].text if sym.tags else ""
        cx, cy = 0.5 * (sym.bbox[0] + sym.bbox[2]), 0.5 * (sym.bbox[1] + sym.bbox[3])
        graph.add_node(
            sym.symbol_id,
            kind="symbol",
            label=sym.label,
            tag=primary_tag,
            all_tags="|".join(t.text for t in sym.tags),
            bbox=list(sym.bbox),
            x=round(cx, 2),
            y=round(cy, 2),
            conf=round(sym.conf, 4),
        )

    # Register junction nodes
    junction_ids: list[tuple[str, Point]] = []
    for j_idx, pt in enumerate(junctions):
        jid = f"J_{j_idx + 1:04d}"
        junction_ids.append((jid, pt))
        graph.add_node(
            jid,
            kind="junction",
            label="junction",
            tag="",
            all_tags="",
            bbox=[pt[0] - 2, pt[1] - 2, pt[0] + 2, pt[1] + 2],
            x=round(pt[0], 2),
            y=round(pt[1], 2),
            conf=1.0,
        )

    # Attach line numbers to nearest polyline
    for ltag in line_tags:
        tcx = 0.5 * (ltag.bbox[0] + ltag.bbox[2])
        tcy = 0.5 * (ltag.bbox[1] + ltag.bbox[3])
        best_poly: LinePolyline | None = None
        best_d = line_tag_max_dist
        for poly in polylines:
            d = _point_to_polyline_dist((tcx, tcy), poly.points)
            if d <= best_d:
                best_d = d
                best_poly = poly
        if best_poly is not None:
            best_poly.line_number = ltag.text
        else:
            orphan_tags.append(ltag)

    # Connect polyline endpoints to nearest symbol bbox or junction
    dangling_count = 0
    for poly in polylines:
        p_start, p_end = poly.points[0], poly.points[-1]
        u_id = _snap_endpoint(p_start, active_symbols, junction_ids, snap_tol)
        v_id = _snap_endpoint(p_end, active_symbols, junction_ids, snap_tol)

        if u_id is None:
            dangling_count += 1
            u_id = f"DANGLE_S_{poly.line_id}"
            graph.add_node(
                u_id,
                kind="dangling",
                label="dangling_end",
                tag="",
                all_tags="",
                bbox=[p_start[0] - 2, p_start[1] - 2, p_start[0] + 2, p_start[1] + 2],
                x=round(p_start[0], 2),
                y=round(p_start[1], 2),
                conf=0.0,
            )
        if v_id is None:
            dangling_count += 1
            v_id = f"DANGLE_E_{poly.line_id}"
            graph.add_node(
                v_id,
                kind="dangling",
                label="dangling_end",
                tag="",
                all_tags="",
                bbox=[p_end[0] - 2, p_end[1] - 2, p_end[0] + 2, p_end[1] + 2],
                x=round(p_end[0], 2),
                y=round(p_end[1], 2),
                conf=0.0,
            )

        if u_id == v_id:
            continue

        src, dst = (v_id, u_id) if poly.direction == "reverse" else (u_id, v_id)
        directed = poly.direction in {"forward", "reverse"}
        line_type = (
            "signal"
            if (
                graph.nodes[src].get("label") == "instrument_bubble"
                or graph.nodes[dst].get("label") == "instrument_bubble"
            )
            else "process"
        )
        graph.add_edge(
            src,
            dst,
            line_id=poly.line_id,
            line_number=poly.line_number or "",
            line_type=line_type,
            directed=directed,
            points=[[round(p[0], 1), round(p[1], 1)] for p in poly.points],
        )

    # Link matching off-page connectors by normalized reference ID
    _link_off_page_connectors(graph)

    logger.info(
        "Built topology graph: %d nodes, %d edges (%d dangling endpoints)",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        dangling_count,
    )
    return graph, orphan_tags


def _link_off_page_connectors(graph: nx.DiGraph) -> None:
    opc_nodes: list[tuple[str, str, str]] = []  # (node_id, direction_word, ref_key)
    for nid, data in graph.nodes(data=True):
        if data.get("label") != "off_page_connector":
            continue
        tag = str(data.get("tag", "")).upper().strip()
        m = re.match(r"^(FROM|TO)\s+(.+)$", tag)
        if m:
            opc_nodes.append((nid, m.group(1), m.group(2).strip()))

    for i, (id_a, dir_a, ref_a) in enumerate(opc_nodes):
        for id_b, dir_b, ref_b in opc_nodes[i + 1 :]:
            if ref_a == ref_b and dir_a != dir_b:
                src, dst = (id_a, id_b) if dir_a == "TO" else (id_b, id_a)
                graph.add_edge(
                    src,
                    dst,
                    line_id=f"OPC_{ref_a}",
                    line_number=ref_a,
                    line_type="off_page_link",
                    directed=True,
                    points=[],
                )


def _snap_endpoint(
    pt: Point,
    symbols: list[SymbolDetection],
    junctions: list[tuple[str, Point]],
    tol: float,
) -> str | None:
    best_id: str | None = None
    best_dist = tol

    for sym in symbols:
        d = _point_to_bbox_dist(pt, sym.bbox)
        if d <= best_dist:
            best_dist = d
            best_id = sym.symbol_id

    for jid, jpt in junctions:
        d = math.hypot(pt[0] - jpt[0], pt[1] - jpt[1])
        if d <= best_dist:
            best_dist = d
            best_id = jid

    return best_id


def _point_to_bbox_dist(pt: Point, bbox: BBox) -> float:
    dx = max(bbox[0] - pt[0], 0.0, pt[0] - bbox[2])
    dy = max(bbox[1] - pt[1], 0.0, pt[1] - bbox[3])
    return math.hypot(dx, dy)


def _bbox_distance(a: BBox, b: BBox) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _point_to_polyline_dist(pt: Point, points: list[Point]) -> float:
    if len(points) == 1:
        return math.hypot(pt[0] - points[0][0], pt[1] - points[0][1])
    return min(_point_to_segment_dist(pt, a, b) for a, b in zip(points[:-1], points[1:]))