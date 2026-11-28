from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pid2graph.preprocess import compute_iou
from pid2graph.types import BBox

logger = logging.getLogger(__name__)


def evaluate_prediction(
    pred_json_path: Path,
    gt_json_path: Path,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """
    Evaluate predicted graph.json against PID2Graph ground truth JSON:
      - Symbol Detection mAP@0.5 (per-class AP averaged)
      - OCR Tag Accuracy (exact match on matched equipment/instrument/line tags)
      - Edge Precision / Recall / F1 (matching endpoints via node IoU >= 0.5)
    """
    pred = json.loads(pred_json_path.read_text(encoding="utf-8"))
    gt = json.loads(gt_json_path.read_text(encoding="utf-8"))

    pred_sym_nodes = [n for n in pred.get("nodes", []) if n.get("kind") == "symbol"]
    gt_sym_nodes = [n for n in gt.get("nodes", []) if n.get("kind", "symbol") == "symbol"]

    # 1. Node IoU matching (1-to-1 greedy by highest IoU)
    pred_to_gt: dict[str, str] = {}
    matched_gt: set[str] = set()
    pairs: list[tuple[float, str, str, dict[str, Any], dict[str, Any]]] = []

    for pn in pred_sym_nodes:
        pb: BBox = tuple(pn["bbox"])  # type: ignore
        for gn in gt_sym_nodes:
            gb: BBox = tuple(gn["bbox"])  # type: ignore
            iou = compute_iou(pb, gb)
            if iou >= iou_threshold:
                pairs.append((iou, pn["id"], gn["id"], pn, gn))

    pairs.sort(key=lambda x: -x[0])
    for iou, pid, gid, _, _ in pairs:
        if pid not in pred_to_gt and gid not in matched_gt:
            pred_to_gt[pid] = gid
            matched_gt.add(gid)

    # 2. Symbol mAP@0.5 across classes
    classes = sorted({g.get("label", "") for g in gt_sym_nodes})
    aps: list[float] = []
    for cls in classes:
        cls_preds = sorted(
            [p for p in pred_sym_nodes if p.get("label") == cls],
            key=lambda x: -float(x.get("conf", 0.0)),
        )
        cls_gts = {g["id"] for g in gt_sym_nodes if g.get("label") == cls}
        if not cls_gts:
            continue
        tp_cum, fp_cum = 0, 0
        precisions, recalls = [], []
        seen_gt: set[str] = set()
        for p in cls_preds:
            gid = pred_to_gt.get(p["id"])
            if gid in cls_gts and gid not in seen_gt:
                tp_cum += 1
                seen_gt.add(gid)
            else:
                fp_cum += 1
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / len(cls_gts))
        aps.append(_compute_ap_11pt(precisions, recalls))

    symbol_map = round(sum(aps) / len(aps), 4) if aps else 0.0

    # 3. OCR Tag Accuracy on matched nodes
    gt_by_id = {g["id"]: g for g in gt_sym_nodes}
    pred_by_id = {p["id"]: p for p in pred_sym_nodes}
    tag_matches = 0
    tag_total = 0
    for pid, gid in pred_to_gt.items():
        gt_tag = str(gt_by_id[gid].get("tag", "")).strip().upper()
        if not gt_tag:
            continue
        tag_total += 1
        pred_tag = str(pred_by_id[pid].get("tag", "")).strip().upper()
        if pred_tag == gt_tag:
            tag_matches += 1
    ocr_accuracy = round(tag_matches / tag_total, 4) if tag_total > 0 else 1.0

    # 4. Edge Precision / Recall / F1 (undirected canonical pair over mapped GT node IDs)
    gt_edges = {
        tuple(sorted((e["source"], e["target"])))
        for e in gt.get("edges", [])
        if e["source"] != e["target"]
    }
    pred_mapped_edges: set[tuple[str, str]] = set()
    for e in pred.get("edges", []):
        u = pred_to_gt.get(e["source"])
        v = pred_to_gt.get(e["target"])
        if u and v and u != v:
            pred_mapped_edges.add(tuple(sorted((u, v))))

    tp_edges = len(pred_mapped_edges & gt_edges)
    edge_prec = round(tp_edges / len(pred_mapped_edges), 4) if pred_mapped_edges else 0.0
    edge_rec = round(tp_edges / len(gt_edges), 4) if gt_edges else 0.0
    edge_f1 = (
        round(2 * edge_prec * edge_rec / (edge_prec + edge_rec), 4)
        if (edge_prec + edge_rec) > 0
        else 0.0
    )

    metrics = {
        "symbol_mAP_50": symbol_map,
        "ocr_tag_accuracy": ocr_accuracy,
        "edge_precision": edge_prec,
        "edge_recall": edge_rec,
        "edge_f1": edge_f1,
        "matched_nodes": len(pred_to_gt),
        "gt_nodes": len(gt_sym_nodes),
    }
    logger.info("Evaluation metrics: %s", metrics)
    return metrics


def _compute_ap_11pt(precisions: list[float], recalls: list[float]) -> float:
    if not precisions:
        return 0.0
    ap = 0.0
    for r_thresh in [i / 10.0 for i in range(11)]:
        valid_p = [p for p, r in zip(precisions, recalls) if r >= r_thresh]
        ap += max(valid_p) if valid_p else 0.0
    return ap / 11.0