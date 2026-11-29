from __future__ import annotations

import json
import logging
import math
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from pid2graph.types import SymbolDetection, TextDetection

logger = logging.getLogger(__name__)

# Map pid2graph detection labels to DEXPI classes & categories
LABEL_TO_DEXPI: dict[str, tuple[str, str]] = {
    "pump": ("equipment", "CentrifugalPump"),
    "vessel": ("equipment", "Vessel"),
    "tank": ("equipment", "StorageTank"),
    "heat_exchanger": ("equipment", "HeatExchanger"),
    "compressor": ("equipment", "Compressor"),
    "valve": ("piping_component", "Valve"),
    "check_valve": ("piping_component", "CheckValve"),
    "control_valve": ("piping_component", "ControlValve"),
    "reducer": ("piping_component", "PipeReducer"),
    "instrument": ("instrument", "ProcessInstrumentationFunction"),
    "transmitter": ("instrument", "ProcessInstrumentationFunction"),
    "indicator": ("instrument", "ProcessInstrumentationFunction"),
}


def _to_cad_coords(x: float, y: float, img_height: int) -> tuple[float, float]:
    """Convert image top-left pixel coordinates to DEXPI bottom-left Cartesian coordinates."""
    return (round(float(x), 2), round(float(img_height - y), 2))


def _nearest_tag(
    cx: float, cy: float, text_boxes: list[TextDetection], max_dist: float = 120.0
) -> str | None:
    """Find the closest OCR tag detection to a symbol center."""
    best_tag: str | None = None
    best_dist = max_dist
    for txt in text_boxes:
        x1, y1, x2, y2 = txt.bbox
        tx, ty = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dist = math.hypot(cx - tx, cy - ty)
        if dist < best_dist:
            best_dist = dist
            best_tag = txt.text.strip()
    return best_tag


def export_for_dexpi_studio(
    graph: nx.DiGraph,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    image_size: tuple[int, int],
    output_path: Path | str,
    drawing_name: str = "Extracted_PID",
) -> None:
    """Build and serialize a DEXPI 2.0.1 model (JSON or Proteus XML) from pid2graph artifacts."""
    output_path = Path(output_path)
    img_width, img_height = image_size

    node_to_dexpi_port: dict[Any, str] = {}
    equipment_items: list[dict[str, Any]] = []
    piping_components: list[dict[str, Any]] = []
    instruments: list[dict[str, Any]] = []
    piping_systems: list[dict[str, Any]] = []

    # 1. Convert detected symbols into Equipment, PipingComponents, or Instruments
    for sym in symbols:
        sym_id = str(sym.symbol_id)
        x1, y1, x2, y2 = sym.bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        cad_pos = _to_cad_coords(cx, cy, img_height)

        label_key = sym.label.lower().strip()
        category, dexpi_class = LABEL_TO_DEXPI.get(label_key, ("equipment", sym.label))
        tag = _nearest_tag(cx, cy, text_boxes) or sym_id

        if category == "instrument":
            instruments.append(
                {
                    "id": sym_id,
                    "type": dexpi_class,
                    "tagName": tag,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                }
            )
            node_to_dexpi_port[sym_id] = sym_id

        elif category == "piping_component":
            piping_components.append(
                {
                    "id": sym_id,
                    "type": dexpi_class,
                    "tagName": tag,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                }
            )
            node_to_dexpi_port[sym_id] = sym_id

        else:
            nozzles: list[dict[str, Any]] = []
            incident_edges = list(graph.in_edges(sym_id, data=True)) + list(
                graph.out_edges(sym_id, data=True)
            )
            if not incident_edges:
                noz_id = f"{sym_id}_N1"
                nozzles.append(
                    {
                        "id": noz_id,
                        "type": "Nozzle",
                        "position": {"x": cad_pos[0], "y": cad_pos[1]},
                    }
                )
                node_to_dexpi_port[sym_id] = noz_id
            else:
                for idx, (u, v, edata) in enumerate(incident_edges, start=1):
                    noz_id = f"{sym_id}_N{idx}"
                    pts = edata.get("points", [])
                    if pts:
                        attach_pt = pts[0] if str(u) == sym_id else pts[-1]
                        noz_pos = _to_cad_coords(attach_pt[0], attach_pt[1], img_height)
                    else:
                        noz_pos = cad_pos
                    nozzles.append(
                        {
                            "id": noz_id,
                            "type": "Nozzle",
                            "position": {"x": noz_pos[0], "y": noz_pos[1]},
                        }
                    )
                    node_to_dexpi_port[(sym_id, str(u), str(v))] = noz_id

            equipment_items.append(
                {
                    "id": sym_id,
                    "type": dexpi_class,
                    "tagName": tag,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                    "nozzles": nozzles,
                }
            )

    # 2. Convert traced graph edges into PipingNetworkSystem & PipingNetworkSegment
    for edge_idx, (u, v, data) in enumerate(graph.edges(data=True), start=1):
        u_str, v_str = str(u), str(v)
        pts = data.get("points", [])
        cad_polyline = [_to_cad_coords(p[0], p[1], img_height) for p in pts]

        src_id = node_to_dexpi_port.get((u_str, u_str, v_str)) or node_to_dexpi_port.get(
            u_str, u_str
        )
        tgt_id = node_to_dexpi_port.get((v_str, u_str, v_str)) or node_to_dexpi_port.get(
            v_str, v_str
        )

        line_tag = f"LINE-{edge_idx:03d}"
        if pts:
            mid_pt = pts[len(pts) // 2]
            found_tag = _nearest_tag(mid_pt[0], mid_pt[1], text_boxes, max_dist=80.0)
            if found_tag:
                line_tag = found_tag

        piping_systems.append(
            {
                "id": f"PNS_{edge_idx}",
                "type": "PipingNetworkSystem",
                "tagName": line_tag,
                "segments": [
                    {
                        "id": f"PNS_{edge_idx}_SEG1",
                        "type": "PipingNetworkSegment",
                        "fromId": src_id,
                        "toId": tgt_id,
                        "centerLine": [{"x": x, "y": y} for x, y in cad_polyline],
                    }
                ],
            }
        )

    # 3. Serialize to DEXPI 2.0.1 JSON or Proteus / DEXPI XML
    if output_path.suffix.lower() == ".json":
        _write_dexpi_json(
            output_path=output_path,
            drawing_name=drawing_name,
            extent=(img_width, img_height),
            equipment=equipment_items,
            piping_components=piping_components,
            instruments=instruments,
            piping_systems=piping_systems,
        )
    else:
        _write_proteus_xml(
            output_path=output_path,
            drawing_name=drawing_name,
            extent=(img_width, img_height),
            equipment=equipment_items,
            piping_components=piping_components,
            instruments=instruments,
            piping_systems=piping_systems,
        )


def _write_dexpi_json(
    output_path: Path,
    drawing_name: str,
    extent: tuple[int, int],
    equipment: list[dict[str, Any]],
    piping_components: list[dict[str, Any]],
    instruments: list[dict[str, Any]],
    piping_systems: list[dict[str, Any]],
) -> None:
    """Write a DEXPI 2.0.1 compliant JSON document for DEXPI Studio."""
    dexpi_doc = {
        "$schema": "https://schema.dexpi.org/2.0.1/dexpi-schema.json",
        "dexpiVersion": "2.0.1",
        "id": str(uuid.uuid4()),
        "name": drawing_name,
        "created": datetime.now(timezone.utc).isoformat(),
        "extent": {"minX": 0.0, "minY": 0.0, "maxX": float(extent[0]), "maxY": float(extent[1])},
        "plantModel": {
            "equipment": equipment,
            "pipingComponents": piping_components,
            "processInstrumentationFunctions": instruments,
            "pipingNetworkSystems": piping_systems,
        },
    }
    output_path.write_text(json.dumps(dexpi_doc, indent=2), encoding="utf-8")


def _write_proteus_xml(
    output_path: Path,
    drawing_name: str,
    extent: tuple[int, int],
    equipment: list[dict[str, Any]],
    piping_components: list[dict[str, Any]],
    instruments: list[dict[str, Any]],
    piping_systems: list[dict[str, Any]],
) -> None:
    """Write a Proteus / DEXPI XML file compatible with DEXPI Studio."""
    now = datetime.now(timezone.utc)
    root = ET.Element(
        "PlantModel",
        {
            "SchemaVersion": "4.1.1",
            "OriginatingSystem": "PIDTool",
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
        },
    )

    plant_info = ET.SubElement(
        root,
        "PlantInformation",
        {
            "SchemaVersion": "4.1.1",
            "OriginatingSystem": "PIDTool",
            "ProjectName": drawing_name,
            "Units": "mm",
        },
    )
    ext_el = ET.SubElement(plant_info, "Extent")
    ET.SubElement(ext_el, "Min", {"X": "0", "Y": "0"})
    ET.SubElement(ext_el, "Max", {"X": str(extent[0]), "Y": str(extent[1])})

    # Equipment & Nozzles
    for eq in equipment:
        eq_el = ET.SubElement(
            root,
            "Equipment",
            {
                "ID": eq["id"],
                "TagName": eq["tagName"],
                "ComponentClass": eq["type"],
            },
        )
        pos_el = ET.SubElement(eq_el, "Position")
        ET.SubElement(
            pos_el, "Location", {"X": str(eq["position"]["x"]), "Y": str(eq["position"]["y"])}
        )
        for noz in eq.get("nozzles", []):
            noz_el = ET.SubElement(
                eq_el,
                "Nozzle",
                {"ID": noz["id"], "ComponentClass": "Nozzle"},
            )
            npos = ET.SubElement(noz_el, "Position")
            ET.SubElement(
                npos, "Location", {"X": str(noz["position"]["x"]), "Y": str(noz["position"]["y"])}
            )

    # Inline Piping Components
    for comp in piping_components:
        comp_el = ET.SubElement(
            root,
            "PipingComponent",
            {
                "ID": comp["id"],
                "TagName": comp["tagName"],
                "ComponentClass": comp["type"],
            },
        )
        pos_el = ET.SubElement(comp_el, "Position")
        ET.SubElement(
            pos_el,
            "Location",
            {"X": str(comp["position"]["x"]), "Y": str(comp["position"]["y"])},
        )

    # Instrumentation
    for inst in instruments:
        inst_el = ET.SubElement(
            root,
            "ProcessInstrumentationFunction",
            {
                "ID": inst["id"],
                "TagName": inst["tagName"],
                "ComponentClass": inst["type"],
            },
        )
        pos_el = ET.SubElement(inst_el, "Position")
        ET.SubElement(
            pos_el,
            "Location",
            {"X": str(inst["position"]["x"]), "Y": str(inst["position"]["y"])},
        )

    # Piping Network Systems & Segments
    for pns in piping_systems:
        pns_el = ET.SubElement(
            root,
            "PipingNetworkSystem",
            {
                "ID": pns["id"],
                "TagName": pns["tagName"],
            },
        )
        for seg in pns.get("segments", []):
            seg_el = ET.SubElement(
                pns_el,
                "PipingNetworkSegment",
                {
                    "ID": seg["id"],
                },
            )
            ET.SubElement(
                seg_el,
                "Connection",
                {
                    "FromID": seg["fromId"],
                    "ToID": seg["toId"],
                },
            )
            if seg["centerLine"]:
                cl_el = ET.SubElement(seg_el, "CenterLine")
                for pt in seg["centerLine"]:
                    ET.SubElement(cl_el, "Coordinate", {"X": str(pt["x"]), "Y": str(pt["y"])})

    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)