from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from pid2graph.standards_parser import parse_dexpi_line_tag, parse_isa51_tag
from pid2graph.types import SymbolDetection, TextDetection

logger = logging.getLogger(__name__)

LABEL_TO_DEXPI: dict[str, tuple[str, str]] = {
    "pump": ("equipment", "CentrifugalPump"),
    "centrifugal_pump": ("equipment", "CentrifugalPump"),
    "vessel": ("equipment", "Vessel"),
    "tank": ("equipment", "StorageTank"),
    "heat_exchanger": ("equipment", "HeatExchanger"),
    "compressor": ("equipment", "Compressor"),
    "valve": ("piping_component", "Valve"),
    "check_valve": ("piping_component", "CheckValve"),
    "control_valve": ("piping_component", "ControlValve"),
    "reducer": ("piping_component", "PipeReducer"),
    "instrument": ("instrument", "ProcessInstrumentationFunction"),
}


def _to_cad_coords(x: float, y: float, img_height: int) -> tuple[float, float]:
    """Convert image top-left pixel coordinates to CAD bottom-left coordinates."""
    return round(float(x), 2), round(float(img_height - y), 2)


def _add_generic_attrs(parent: ET.Element, set_name: str, attrs: dict[str, str]) -> None:
    """Append a Proteus GenericAttributes block for non-empty values."""
    valid = {k: v for k, v in attrs.items() if v}
    if not valid:
        return
    ga_set = ET.SubElement(
        parent,
        "GenericAttributes",
        {"Number": str(len(valid)), "Set": set_name},
    )
    for k, v in valid.items():
        ET.SubElement(
            ga_set,
            "GenericAttribute",
            {"Name": k, "Value": str(v), "Format": "string"},
        )


def export_for_dexpi_studio(
    graph: nx.DiGraph,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    image_size: tuple[int, int],
    output_path: Path | str,
    drawing_name: str = "Extracted_PID",
) -> None:
    """Build and serialize a DEXPI model (JSON or Proteus XML) directly from the topology graph."""
    output_path = Path(output_path)
    img_width, img_height = image_size

    node_to_port: dict[Any, str] = {}
    equipment_items: list[dict[str, Any]] = []
    piping_components: list[dict[str, Any]] = []
    instruments: list[dict[str, Any]] = []
    piping_systems: list[dict[str, Any]] = []

    # 1. Read nodes already enriched by topology.py (no duplicate spatial search)
    for nid, data in graph.nodes(data=True):
        kind = str(data.get("kind", ""))
        if kind in {"junction", "dangling"}:
            node_to_port[str(nid)] = str(nid)
            continue

        nid_str = str(nid)
        raw_label = str(data.get("label", "equipment")).lower()
        raw_tag = str(data.get("tag", "")).strip() or nid_str
        bbox = data.get("bbox", [0.0, 0.0, 0.0, 0.0])
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        cad_pos = _to_cad_coords(cx, cy, img_height)

        category, dexpi_class = LABEL_TO_DEXPI.get(raw_label, ("equipment", "Equipment"))

        if category == "instrument" or kind == "instrument":
            parsed = parse_isa51_tag(raw_tag)
            instruments.append(
                {
                    "id": nid_str,
                    "type": "ProcessInstrumentationFunction",
                    "tagName": parsed.full_tag,
                    "functionCategory": parsed.function_category,
                    "functionNumber": parsed.function_number,
                    "measuredVariable": parsed.measured_variable,
                    "isa51Valid": parsed.is_valid_isa51,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                }
            )
            node_to_port[nid_str] = nid_str

        elif category == "piping_component":
            piping_components.append(
                {
                    "id": nid_str,
                    "type": dexpi_class,
                    "tagName": raw_tag,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                }
            )
            node_to_port[nid_str] = nid_str

        else:
            nozzles: list[dict[str, Any]] = []
            incident_edges = list(graph.in_edges(nid, data=True)) + list(
                graph.out_edges(nid, data=True)
            )
            for idx, (u, v, edata) in enumerate(incident_edges, start=1):
                noz_id = f"{nid_str}_N{idx}"
                pts = edata.get("points", [])
                snap_pt = pts[-1] if v == nid and pts else (pts[0] if pts else (cx, cy))
                nx_pos = _to_cad_coords(snap_pt[0], snap_pt[1], img_height)
                nozzles.append(
                    {
                        "id": noz_id,
                        "type": "Nozzle",
                        "subTagName": f"N{idx}",
                        "position": {"x": nx_pos[0], "y": nx_pos[1]},
                    }
                )
                node_to_port[(nid_str, str(u), str(v))] = noz_id

            equipment_items.append(
                {
                    "id": nid_str,
                    "type": dexpi_class,
                    "tagName": raw_tag,
                    "position": {"x": cad_pos[0], "y": cad_pos[1]},
                    "nozzles": nozzles,
                }
            )

    # 2. Convert graph edges into DEXPI PipingNetworkSystem & PipingNetworkSegment
    for edge_idx, (u, v, data) in enumerate(graph.edges(data=True), start=1):
        u_str, v_str = str(u), str(v)
        pts = data.get("points", [])
        cad_polyline = [_to_cad_coords(p[0], p[1], img_height) for p in pts]

        src_id = node_to_port.get((u_str, u_str, v_str)) or node_to_port.get(u_str, u_str)
        tgt_id = node_to_port.get((v_str, u_str, v_str)) or node_to_port.get(v_str, v_str)

        raw_line_tag = str(data.get("line_tag", "")).strip() or f"LINE-{edge_idx:03d}"
        parsed_line = parse_dexpi_line_tag(raw_line_tag)

        piping_systems.append(
            {
                "id": f"PNS_{edge_idx}",
                "type": "PipingNetworkSystem",
                "tagName": parsed_line.full_tag,
                "fluidCode": parsed_line.fluid_code,
                "lineNumber": parsed_line.line_number,
                "pipingClass": parsed_line.piping_class,
                "nominalDiameter": parsed_line.nominal_diameter,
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

    # 3. Serialize to JSON or Proteus XML
    if output_path.suffix.lower() == ".json":
        payload = {
            "dexpiVersion": "2.0.1",
            "drawingName": drawing_name,
            "extent": {"width": img_width, "height": img_height},
            "equipment": equipment_items,
            "pipingComponents": piping_components,
            "instruments": instruments,
            "pipingNetworkSystems": piping_systems,
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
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


def _write_proteus_xml(
    output_path: Path,
    drawing_name: str,
    extent: tuple[int, int],
    equipment: list[dict[str, Any]],
    piping_components: list[dict[str, Any]],
    instruments: list[dict[str, Any]],
    piping_systems: list[dict[str, Any]],
) -> None:
    """Serialize to DEXPI / Proteus XML (ISO 15926 / DEXPI P&ID Schema)."""
    now = datetime.now(timezone.utc)
    root = ET.Element(
        "PlantModel",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "SchemaVersion": "4.0.1",
            "OriginatingSystem": "pid2graph",
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
        },
    )

    ET.SubElement(
        root,
        "PlantInformation",
        {
            "SchemaVersion": "4.0.1",
            "OriginatingSystem": "pid2graph",
            "Units": "mm",
            "Is3D": "no",
        },
    )

    drawing = ET.SubElement(root, "Drawing", {"Name": drawing_name, "Type": "PID"})
    ext = ET.SubElement(drawing, "Extent")
    ET.SubElement(ext, "Min", {"X": "0", "Y": "0"})
    ET.SubElement(ext, "Max", {"X": str(extent[0]), "Y": str(extent[1])})

    # Equipment & Nozzles
    for eq in equipment:
        eq_el = ET.SubElement(
            root,
            "Equipment",
            {
                "ID": eq["id"],
                "ComponentClass": eq["type"],
                "TagName": eq["tagName"],
            },
        )
        pos_el = ET.SubElement(eq_el, "Position")
        ET.SubElement(
            pos_el,
            "Location",
            {"X": str(eq["position"]["x"]), "Y": str(eq["position"]["y"])},
        )
        for noz in eq.get("nozzles", []):
            noz_el = ET.SubElement(
                eq_el,
                "Nozzle",
                {
                    "ID": noz["id"],
                    "ComponentClass": "Nozzle",
                    "TagName": noz["subTagName"],
                },
            )
            npos = ET.SubElement(noz_el, "Position")
            ET.SubElement(
                npos,
                "Location",
                {"X": str(noz["position"]["x"]), "Y": str(noz["position"]["y"])},
            )

    # Inline Piping Components (Valves, Reducers)
    for comp in piping_components:
        comp_el = ET.SubElement(
            root,
            "PipingComponent",
            {
                "ID": comp["id"],
                "ComponentClass": comp["type"],
                "TagName": comp["tagName"],
            },
        )
        pos_el = ET.SubElement(comp_el, "Position")
        ET.SubElement(
            pos_el,
            "Location",
            {"X": str(comp["position"]["x"]), "Y": str(comp["position"]["y"])},
        )

    # ISA-5.1 Process Instrumentation Functions
    for inst in instruments:
        inst_el = ET.SubElement(
            root,
            "ProcessInstrumentationFunction",
            {
                "ID": inst["id"],
                "ComponentClass": "ProcessInstrumentationFunction",
                "TagName": inst["tagName"],
            },
        )
        _add_generic_attrs(
            inst_el,
            "DexpiAttributes",
            {
                "ProcessInstrumentationFunctionCategory": inst["functionCategory"],
                "ProcessInstrumentationFunctionNumber": inst["functionNumber"],
                "MeasuredVariable": inst["measuredVariable"],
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
                "ComponentClass": "PipingNetworkSystem",
                "TagName": pns["tagName"],
            },
        )
        _add_generic_attrs(
            pns_el,
            "DexpiAttributes",
            {
                "FluidCode": pns["fluidCode"],
                "LineNumber": pns["lineNumber"],
                "PipingClassCode": pns["pipingClass"],
                "NominalDiameterNumericalValueRepresentation": pns["nominalDiameter"],
            },
        )
        for seg in pns["segments"]:
            seg_el = ET.SubElement(
                pns_el,
                "PipingNetworkSegment",
                {
                    "ID": seg["id"],
                    "ComponentClass": "PipingNetworkSegment",
                    "FromID": seg["fromId"],
                    "ToID": seg["toId"],
                },
            )
            if seg["centerLine"]:
                cl_el = ET.SubElement(seg_el, "CenterLine")
                for pt in seg["centerLine"]:
                    ET.SubElement(cl_el, "Coordinate", {"X": str(pt["x"]), "Y": str(pt["y"])})

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(str(output_path), encoding="utf-8", xml_declaration=True)