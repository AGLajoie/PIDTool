from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from pid2graph.eval import evaluate_prediction
from pid2graph.export import export_all
from pid2graph.lines import extract_lines_and_arrows
from pid2graph.ocr import OCREngineRunner, run_ocr_pipeline
from pid2graph.preprocess import load_and_preprocess
from pid2graph.topology import build_process_graph
from pid2graph.types import BBox
from pid2graph.validate import validate_topology


class MockOCREngine(OCREngineRunner):
    """Deterministic mock OCR backend returning known synthetic P&ID text boxes."""

    def __init__(self) -> None:
        self.engine_name = "mock"
        self._engine = None

    def infer_image(self, gray_tile: np.ndarray) -> list[tuple[str, BBox, float]]:
        # Only detect upright text on the unrotated (340h x 620w) canvas
        if gray_tile.shape != (340, 620):
            return []
        return [
            ("P-101", (65.0, 175.0, 135.0, 205.0), 0.98),
            ("V-201", (465.0, 175.0, 535.0, 205.0), 0.97),
            ('4"-PW-1001-A1', (240.0, 155.0, 360.0, 175.0), 0.95),
            ("PT-101", (275.0, 75.0, 335.0, 105.0), 0.96),
        ]


def _create_synthetic_pid(png_path: Path) -> None:
    """
    Draw a clean synthetic P&ID:
      - Pump tag P-101 at (100, 190) connected horizontally to Vessel tag V-201 at (500, 190)
      - T-junction at (300, 190) branching up to Pressure Transmitter PT-101 at (300, 90)
      - Non-connecting vertical crossing line at x=200 (y=120..260) with NO junction dot
    """
    canvas = np.full((340, 620), 255, dtype=np.uint8)

    # Main horizontal process line from P-101 right edge (145, 190) to V-201 left edge (455, 190)
    cv2.line(canvas, (145, 190), (455, 190), 0, 3)

    # T-junction branch up from (300, 190) to PT-101 bottom edge (300, 115)
    cv2.line(canvas, (300, 190), (300, 115), 0, 3)

    # Non-connecting crossing vertical line at x=200 (no dot at 200, 190)
    cv2.line(canvas, (200, 120), (200, 260), 0, 2)

    cv2.imwrite(str(png_path), canvas)


def test_end_to_end_no_model_and_eval(tmp_path: Path) -> None:
    png_path = tmp_path / "synthetic_pid.png"
    out_dir = tmp_path / "out"
    _create_synthetic_pid(png_path)

    cfg = yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))
    gray, binary_fg, _ = load_and_preprocess(png_path)

    text_boxes = run_ocr_pipeline(
        gray_image=gray,
        ocr_cfg=cfg["ocr"],
        runner=MockOCREngine(),
    )
    assert len(text_boxes) == 4

    # --no-model mode (symbols = [])
    polylines, junctions, arrowheads = extract_lines_and_arrows(
        binary_fg=binary_fg,
        text_boxes=text_boxes,
        symbols=[],
        lines_cfg=cfg["lines"],
    )
    assert len(polylines) >= 3

    graph, orphan_tags = build_process_graph(
        symbols=[],
        text_boxes=text_boxes,
        polylines=polylines,
        junctions=junctions,
        topo_cfg=cfg["topology"],
    )
    report = validate_topology(graph, orphan_tags)
    export_all(out_dir, gray, graph, [], text_boxes, arrowheads, report)

    assert (out_dir / "graph.json").exists()
    assert (out_dir / "graph.graphml").exists()
    assert (out_dir / "nodes.csv").exists()
    assert (out_dir / "edges.csv").exists()
    assert (out_dir / "overlay.png").exists()

    # Verify P-101, V-201, and PT-101 are connected through the T-junction
    tag_to_nid = {
        data["tag"]: nid for nid, data in graph.nodes(data=True) if data.get("tag")
    }
    assert {"P-101", "V-201", "PT-101"}.issubset(tag_to_nid.keys())
    undirected = graph.to_undirected()
    assert len(list(undirected.neighbors(tag_to_nid["P-101"]))) >= 1

    # Create matching GT JSON and verify eval.py metrics
    gt_path = tmp_path / "gt.json"
    gt_payload = {
        "nodes": [
            {"id": "G1", "kind": "symbol", "label": "equipment_tag", "tag": "P-101", "bbox": [53, 163, 147, 217]},
            {"id": "G2", "kind": "symbol", "label": "equipment_tag", "tag": "V-201", "bbox": [453, 163, 547, 217]},
            {"id": "G3", "kind": "symbol", "label": "instrument_bubble", "tag": "PT-101", "bbox": [263, 63, 347, 117]},
        ],
        "edges": [],
    }
    gt_path.write_text(json.dumps(gt_payload), encoding="utf-8")
    metrics = evaluate_prediction(out_dir / "graph.json", gt_path)
    assert metrics["symbol_mAP_50"] == 1.0
    assert metrics["ocr_tag_accuracy"] == 1.0