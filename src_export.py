from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import networkx as nx
import numpy as np
import pandas as pd

from pid2graph.dexpi_exporter import export_for_dexpi_studio
from pid2graph.types import Arrowhead, SymbolDetection, TextDetection, ValidationReport

logger = logging.getLogger(__name__)


def export_all(
    output_dir: Path,
    gray_image: np.ndarray,
    graph: nx.DiGraph,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    arrowheads: list[Arrowhead],
    report: ValidationReport,
) -> None:
    """Export graph.json, graph.graphml, nodes.csv, edges.csv, and overlay.png."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. graph.json
    nodes_list: list[dict[str, Any]] = []
    for nid, data in graph.nodes(data=True):
        nodes_list.append({"id": nid, **data})

    edges_list: list[dict[str, Any]] = []
    for u, v, data in graph.edges(data=True):
        edges_list.append({"source": u, "target": v, **data})

    payload = {
        "confidence_score": report.confidence_score,
        "warnings": report.warnings,
        "nodes": nodes_list,
        "edges": edges_list,
        "ocr_detections": [t.to_dict() for t in text_boxes],
    }
    (output_dir / "graph.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. graph.graphml (flatten list attributes to JSON strings for GraphML compliance)
    gml_graph = nx.DiGraph()
    for nid, data in graph.nodes(data=True):
        clean_node = {
            k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in data.items()
        }
        gml_graph.add_node(nid, **clean_node)
    for u, v, data in graph.edges(data=True):
        clean_edge = {
            k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in data.items()
        }
        gml_graph.add_edge(u, v, **clean_edge)
    nx.write_graphml(gml_graph, str(output_dir / "graph.graphml"))

    # 3. nodes.csv & edges.csv
    pd.DataFrame(nodes_list).to_csv(output_dir / "nodes.csv", index=False)
    pd.DataFrame(edges_list).to_csv(output_dir / "edges.csv", index=False)

    # 4. DEXPI Studio compliant exports (DEXPI 2.0.1 JSON & XML)
    img_height, img_width = gray_image.shape[:2]
    export_for_dexpi_studio(
        graph=graph,
        symbols=symbols,
        text_boxes=text_boxes,
        image_size=(img_width, img_height),
        output_path=output_dir / "dexpi_model.json",
        drawing_name=output_dir.name,
    )
    export_for_dexpi_studio(
        graph=graph,
        symbols=symbols,
        text_boxes=text_boxes,
        image_size=(img_width, img_height),
        output_path=output_dir / "dexpi_model.xml",
        drawing_name=output_dir.name,
    )
    # 5. overlay.png for visual QA
    overlay = _render_qa_overlay(gray_image, graph, symbols, text_boxes, arrowheads)
    cv2.imwrite(str(output_dir / "overlay.png"), overlay)
    logger.info("Exported artifacts to %s", output_dir)


def _render_qa_overlay(
    gray_image: np.ndarray,
    graph: nx.DiGraph,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    arrowheads: list[Arrowhead],
) -> np.ndarray:
    canvas = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

    # Draw OCR boxes in blue
    for txt in text_boxes:
        x1, y1, x2, y2 = map(int, txt.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 140, 0), 1)
        cv2.putText(
            canvas,
            f"{txt.text} [{txt.category.value}]",
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 100, 0),
            1,
            cv2.LINE_AA,
        )

    # Draw detected symbols in green
    for sym in symbols:
        x1, y1, x2, y2 = map(int, sym.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 0), 2)
        cv2.putText(
            canvas,
            f"{sym.symbol_id}:{sym.label}",
            (x1, min(canvas.shape[0] - 4, y2 + 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 140, 0),
            1,
            cv2.LINE_AA,
        )

    # Draw traced graph edges in red and junctions in magenta
    for _, _, data in graph.edges(data=True):
        pts = data.get("points", [])
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 0, 230), 2)

    for _, data in graph.nodes(data=True):
        if data.get("kind") == "junction":
            cv2.circle(canvas, (int(data["x"]), int(data["y"])), 5, (220, 0, 220), -1)
        elif data.get("kind") == "dangling":
            cv2.circle(canvas, (int(data["x"]), int(data["y"])), 5, (0, 165, 255), 2)

    # Draw arrowheads in cyan
    for arr in arrowheads:
        cv2.circle(canvas, (int(arr.tip[0]), int(arr.tip[1])), 4, (255, 255, 0), -1)

    return canvas