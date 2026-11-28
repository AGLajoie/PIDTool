from __future__ import annotations

import logging
import networkx as nx

from pid2graph.types import TextDetection, ValidationReport

logger = logging.getLogger(__name__)


def validate_topology(
    graph: nx.DiGraph,
    orphan_tags: list[TextDetection],
) -> ValidationReport:
    """
    Validate P&ID topology rules:
      1. Every instrument connects to a process line or signal line (degree >= 1).
      2. No dangling line ends.
      3. No orphan tags left unattached.
    Compute a deterministic confidence score in [0.0, 1.0] and emit structured warnings.
    """
    warnings: list[str] = []
    penalties = 0.0

    # Rule 1: Instrument connectivity
    instruments = [
        (nid, data)
        for nid, data in graph.nodes(data=True)
        if data.get("label") == "instrument_bubble"
    ]
    for nid, data in instruments:
        deg = graph.in_degree(nid) + graph.out_degree(nid)
        if deg == 0:
            tag = data.get("tag") or nid
            warnings.append(f"Disconnected instrument '{tag}' ({nid}) has no line or signal connection.")
            penalties += 0.08

    # Rule 2: Dangling line ends
    dangling = [nid for nid, data in graph.nodes(data=True) if data.get("kind") == "dangling"]
    for nid in dangling:
        warnings.append(f"Dangling line endpoint at {nid} ({graph.nodes[nid]['x']}, {graph.nodes[nid]['y']}).")
        penalties += 0.05

    # Rule 3: Orphan tags
    for tag in orphan_tags:
        warnings.append(f"Orphan {tag.category.value} tag '{tag.text}' at bbox {[round(v, 1) for v in tag.bbox]}.")
        penalties += 0.04

    # Average detection/OCR confidence across symbol nodes
    sym_confs = [
        float(data.get("conf", 0.5))
        for _, data in graph.nodes(data=True)
        if data.get("kind") == "symbol"
    ]
    base_conf = sum(sym_confs) / len(sym_confs) if sym_confs else 0.5
    final_score = max(0.0, min(1.0, round(base_conf - penalties, 4)))

    for w in warnings:
        logger.warning("Validation: %s", w)
    logger.info("Validation complete: confidence=%.4f, warnings=%d", final_score, len(warnings))
    return ValidationReport(confidence_score=final_score, warnings=warnings)