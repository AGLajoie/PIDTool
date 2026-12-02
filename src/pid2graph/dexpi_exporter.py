from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
from pydexpi.dexpi_classes import (
    dexpiModel,
    equipment,
    graphics,
    instrumentation,
    piping,
)
from pydexpi.loaders.json_serializer import JsonSerializer

from pid2graph.standards_parser import parse_dexpi_line_tag, parse_isa51_tag
from pid2graph.types import SymbolDetection, TextDetection

logger = logging.getLogger(__name__)

LABEL_TO_DEXPI: dict[str, tuple[str, str]] = {
    "pump": ("equipment", "CentrifugalPump"),
    "centrifugal_pump": ("equipment", "CentrifugalPump"),
    "vessel": ("equipment", "Vessel"),
    "tank": ("equipment", "Tank"),
    "heat_exchanger": ("equipment", "HeatExchanger"),
    "compressor": ("equipment", "Compressor"),
    "valve": ("piping_component", "Valve"),
    "check_valve": ("piping_component", "CheckValve"),
    "control_valve": ("piping_component", "ControlValve"),
    "reducer": ("piping_component", "PipeReducer"),
    "instrument": ("instrument", "ProcessInstrumentationFunction"),
}

_DEFAULT_EQ_CLS = getattr(equipment, "TaggedPlantItem", equipment.Vessel)

EQUIPMENT_CLASS_MAP: dict[str, Any] = {
    "CentrifugalPump": getattr(equipment, "CentrifugalPump", _DEFAULT_EQ_CLS),
    "Vessel": getattr(equipment, "Vessel", _DEFAULT_EQ_CLS),
    "Tank": getattr(equipment, "Tank", _DEFAULT_EQ_CLS),
    "HeatExchanger": getattr(equipment, "HeatExchanger", _DEFAULT_EQ_CLS),
    "Compressor": getattr(equipment, "Compressor", _DEFAULT_EQ_CLS),
    "ProcessEquipment": _DEFAULT_EQ_CLS,
}


def _infer_dexpi_class(raw_label: str, raw_tag: str) -> tuple[str, str]:
    if raw_label in LABEL_TO_DEXPI:
        return LABEL_TO_DEXPI[raw_label]
    upper_tag = raw_tag.strip().upper()
    if re.match(r"^P\d{3,5}", upper_tag):
        return ("equipment", "CentrifugalPump")
    if re.match(r"^T\d{3,5}", upper_tag):
        return ("equipment", "Tank")
    if re.match(r"^H\d{3,5}", upper_tag):
        return ("equipment", "HeatExchanger")
    if re.match(r"^(?:PV|TV|FV|LV|HV|SV|V)\s*\d", upper_tag):
        return ("piping_component", "ControlValve")
    if raw_label == "instrument_bubble" or parse_isa51_tag(upper_tag).is_valid_isa51:
        return ("instrument", "ProcessInstrumentationFunction")
    return ("equipment", "ProcessEquipment")


def _to_cad_coords(x: float, y: float, img_height: int) -> tuple[float, float]:
    return round(float(x), 2), round(float(img_height - y), 2)


def export_for_dexpi_studio(
    graph: nx.DiGraph,
    symbols: list[SymbolDetection],
    text_boxes: list[TextDetection],
    image_size: tuple[int, int],
    output_path: Path | str,
    drawing_name: str = "Extracted_PID",
) -> None:
    output_path = Path(output_path)
    img_width, img_height = image_size

    node_to_port: dict[Any, str] = {}
    equipment_items: list[dict[str, Any]] = []
    piping_components: list[dict[str, Any]] = []
    instruments: list[dict[str, Any]] = []
    piping_systems: list[dict[str, Any]] = []

    junction_nodes: list[dict[str, Any]] = []
    dangling_nodes: list[dict[str, Any]] = []

    for nid, data in graph.nodes(data=True):
        kind = str(data.get("kind", ""))
        if kind in {"junction", "dangling"}:
            nid_str = str(nid)
            node_to_port[nid_str] = nid_str
            px, py = float(data.get("x", 0.0)), float(data.get("y", 0.0))
            cx_c, cy_c = _to_cad_coords(px, py, img_height)
            entry = {"id": nid_str, "x": cx_c, "y": cy_c}
            (junction_nodes if kind == "junction" else dangling_nodes).append(entry)
            continue

        nid_str = str(nid)
        raw_label = str(data.get("label", "equipment")).lower()
        raw_tag = str(data.get("tag", "")).strip() or nid_str
        bbox = data.get("bbox", [0.0, 0.0, 0.0, 0.0])
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        cad_pos = _to_cad_coords(cx, cy, img_height)

        category, dexpi_class = _infer_dexpi_class(raw_label, raw_tag)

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

    pns_counter = 0
    for u, v, data in graph.edges(data=True):
        u_str, v_str = str(u), str(v)
        pts = data.get("points", [])

        polyline_len = sum(
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        )
        if u_str.startswith("DANGLE_") and v_str.startswith("DANGLE_") and polyline_len < 30.0:
            continue

        pns_counter += 1
        cad_polyline = [_to_cad_coords(p[0], p[1], img_height) for p in pts]

        src_id = node_to_port.get((u_str, u_str, v_str)) or node_to_port.get(u_str, u_str)
        tgt_id = node_to_port.get((v_str, u_str, v_str)) or node_to_port.get(v_str, v_str)

        raw_line_tag = str(data.get("line_number", "")).strip() or f"LINE-{pns_counter:03d}"
        parsed_line = parse_dexpi_line_tag(raw_line_tag)

        piping_systems.append(
            {
                "id": f"PNS_{pns_counter}",
                "type": "PipingNetworkSystem",
                "tagName": parsed_line.full_tag,
                "fluidCode": parsed_line.fluid_code,
                "lineNumber": parsed_line.line_number,
                "pipingClass": parsed_line.piping_class,
                "nominalDiameter": parsed_line.nominal_diameter,
                "segments": [
                    {
                        "id": f"PNS_{pns_counter}_SEG1",
                        "type": "PipingNetworkSegment",
                        "fromId": src_id,
                        "toId": tgt_id,
                        "centerLine": [{"x": x, "y": y} for x, y in cad_polyline],
                    }
                ],
            }
        )

    if output_path.suffix.lower() == ".json":
        _write_pydexpi_json(
            output_path=output_path,
            drawing_name=drawing_name,
            extent=(img_width, img_height),
            equipment_items=equipment_items,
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
            junction_nodes=junction_nodes,
            dangling_nodes=dangling_nodes,
        )


def _write_pydexpi_json(
    output_path: Path,
    drawing_name: str,
    extent: tuple[int, int],
    equipment_items: list[dict[str, Any]],
    piping_components: list[dict[str, Any]],
    instruments: list[dict[str, Any]],
    piping_systems: list[dict[str, Any]],
) -> None:
    """Build a native pyDEXPI 2.0 DexpiModel and serialize via JsonSerializer."""
    black = graphics.Color(r=0, g=0, b=0)
    white = graphics.Color(r=255, g=255, b=255)
    pipe_stroke = graphics.Stroke(color=black, width=1.5, dashStyle=graphics.DashStyle.Solid)
    equip_stroke = graphics.Stroke(color=black, width=2.0, dashStyle=graphics.DashStyle.Solid)

    tagged_items: list[Any] = []
    pif_items: list[Any] = []
    pns_items: list[Any] = []
    node_positions: list[Any] = []
    id_lookup: dict[str, Any] = {}

    for eq in equipment_items:
        cls = EQUIPMENT_CLASS_MAP.get(eq["type"], _DEFAULT_EQ_CLS)
        nozzles_objs = [
            equipment.Nozzle(id=n["id"], tagName=n["subTagName"])
            for n in eq.get("nozzles", [])
        ]
        for n_obj in nozzles_objs:
            id_lookup[n_obj.id] = n_obj

        eq_obj = cls(id=eq["id"], tagName=eq["tagName"], nozzles=nozzles_objs)
        tagged_items.append(eq_obj)
        id_lookup[eq["id"]] = eq_obj

        x, y = float(eq["position"]["x"]), float(eq["position"]["y"])
        r = 25.0
        circ = graphics.Ellipse(
            id=f"SHP_{eq['id']}",
            center=graphics.Point(x=x, y=y),
            horizontalSemiAxis=r,
            verticalSemiAxis=r, rotation=0.0,
            stroke=equip_stroke,
            fillStyle=graphics.FillStyle.Solid,
        )
        lbl = graphics.Text(
            id=f"TXT_{eq['id']}",
            text=eq["tagName"],
            position=graphics.Point(x=x, y=y + r + 10.0),
            size=12.0,
            color=black, alignment=graphics.TextAlignment.CenterCenter, font="Arial", rotation=0.0)
        shape = graphics.TaggedPlantItemShape(id=f"TPIS_{eq['id']}", name=eq["tagName"],
            represents=eq_obj,
            primitives=[circ],
            labels=[lbl],
        )
        node_positions.append(
            graphics.NodePosition(
                id=f"NP_{eq['id']}",
                position=graphics.Point(x=x, y=y),
            )
        )

    for inst in instruments:
        pif_obj = instrumentation.ProcessInstrumentationFunction(
            id=inst["id"],
            processInstrumentationFunctionCategory=inst["functionCategory"] or None,
            processInstrumentationFunctionNumber=inst["functionNumber"] or None,
        )
        pif_items.append(pif_obj)
        id_lookup[inst["id"]] = pif_obj

        x, y = float(inst["position"]["x"]), float(inst["position"]["y"])
        r = 16.0
        circ = graphics.Ellipse(
            id=f"SHP_{inst['id']}",
            center=graphics.Point(x=x, y=y),
            horizontalSemiAxis=r,
            verticalSemiAxis=r, rotation=0.0,
            stroke=pipe_stroke, fillStyle=graphics.FillStyle.Solid)
        lbl = graphics.Text(
            id=f"TXT_{inst['id']}",
            text=inst["tagName"],
            position=graphics.Point(x=x, y=y),
            size=10.0,
            color=black, alignment=graphics.TextAlignment.CenterCenter, font="Arial", rotation=0.0)
        shape = graphics.ProcessInstrumentationFunctionShape(id=f"PIFS_{inst['id']}", name=inst["tagName"],
            represents=pif_obj,
            primitives=[circ],
            labels=[lbl],
        )
        node_positions.append(
            graphics.NodePosition(
                id=f"NP_{inst['id']}",
                position=graphics.Point(x=x, y=y),
            )
        )

    for pns in piping_systems:
        seg_objs: list[Any] = []
        for seg in pns["segments"]:
            src_obj = id_lookup.get(seg["fromId"])
            tgt_obj = id_lookup.get(seg["toId"])
            seg_kwargs: dict[str, Any] = {"id": seg["id"]}
            if src_obj is not None and not isinstance(src_obj, instrumentation.ProcessInstrumentationFunction): seg_kwargs["sourceItem"] = src_obj
            if tgt_obj is not None and not isinstance(tgt_obj, instrumentation.ProcessInstrumentationFunction): seg_kwargs["targetItem"] = tgt_obj

            seg_obj = piping.PipingNetworkSegment(**seg_kwargs)
            seg_objs.append(seg_obj)

            pts = [
                graphics.Point(x=float(pt["x"]), y=float(pt["y"]))
                for pt in seg["centerLine"]
            ]
            if len(pts) >= 2:
                pl = graphics.PolyLine(id=f"PL_{seg['id']}", points=pts, stroke=pipe_stroke)
                node_positions.append(
                    graphics.PipingNodePosition(
                        id=f"PNP_{seg['id']}",
                        position=pts[0],
                    )
                )

        pns_obj = piping.PipingNetworkSystem(
            id=pns["id"],
            lineNumber=pns["lineNumber"] or pns["tagName"],
            fluidCode=pns["fluidCode"] or None,
            pipingClassCode=pns["pipingClass"] or None,
            nominalDiameterNumericalValueRepresentation=pns["nominalDiameter"] or None,
            segments=seg_objs,
        )
        pns_items.append(pns_obj)

    conceptual = dexpiModel.ConceptualModel(
        id="CM_1",
        taggedPlantItems=tagged_items,
        processInstrumentationFunctions=pif_items,
        pipingNetworkSystems=pns_items,
    )

    diagram = graphics.Diagram(
        id="DIAG_1",
        name=drawing_name,
        represents=conceptual,
        backgroundColor=white,
        minX=0.0,
        minY=0.0,
        maxX=float(extent[0]),
        maxY=float(extent[1]),
        nodePositions=node_positions,
    )

    model = dexpiModel.DexpiModel(
        id="MODEL_1",
        conceptualModel=conceptual,
        diagram=diagram,
        exportDateTime=datetime.now(timezone.utc),
        originatingSystemName="pid2graph",
        originatingSystemVendorName="PIDTool",
        originatingSystemVersion="0.1.0",
    )

    JsonSerializer().save(model, output_path.parent, output_path.name)

    import json as _json
    import re as _re

    def _to_dexpi_2_0_uri(val: str) -> str:
        if not isinstance(val, str) or "/schemas/pydexpi_2_0/" in val:
            return val
        m = _re.search(r"/schemas/pydexpi_[^/]+/(.+?)\.py$", val)
        if not m:
            return _re.sub(r"/schemas/pydexpi_[^/]+/", "/schemas/pydexpi_2_0/", val)
        leaf = m.group(1).split("/")[-1]
        cls_name = leaf[0].upper() + leaf[1:]
        return f"https://pyDEXPI.org/schemas/pydexpi_2_0/{cls_name}"

    def _rewrite_uris(obj: object) -> None:
        if isinstance(obj, dict):
            if "uri" in obj and isinstance(obj["uri"], str):
                obj["uri"] = _to_dexpi_2_0_uri(obj["uri"])
            for v in obj.values():
                _rewrite_uris(v)
        elif isinstance(obj, list):
            for item in obj:
                _rewrite_uris(item)

    _raw_json = _json.loads(output_path.read_text(encoding="utf-8"))
    _rewrite_uris(_raw_json)
    output_path.write_text(_json.dumps(_raw_json, indent=2), encoding="utf-8")


def _add_generic_attrs(parent: ET.Element, set_name: str, attrs: dict[str, str]) -> None:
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


def _append_extent(parent: ET.Element, min_pt: tuple[float, float], max_pt: tuple[float, float]) -> None:
    ext = ET.SubElement(parent, "Extent")
    ET.SubElement(ext, "Min", {"X": str(round(min_pt[0], 2)), "Y": str(round(min_pt[1], 2))})
    ET.SubElement(ext, "Max", {"X": str(round(max_pt[0], 2)), "Y": str(round(max_pt[1], 2))})


def _append_presentation(
    parent: "ET.Element",
    color: str = "0",
    line_type: str = "Solid",
    line_weight: str = "0.5",
) -> None:
    """Attach a Proteus Presentation element for DEXPI Studio rendering."""
    if parent.find("Presentation") is None:
        ET.SubElement(
            parent,
            "Presentation",
            {"Color": color, "LineType": line_type, "LineWeight": line_weight},
        )


def _add_xml_presentation(
    parent: "ET.Element",
    color: str = "0",
    line_type: str = "Solid",
    line_weight: str = "0.5",
) -> None:
    """Attach a Proteus Presentation tag to an XML element."""
    if parent.find("Presentation") is None:
        ET.SubElement(
            parent,
            "Presentation",
            {"Color": color, "LineType": line_type, "LineWeight": line_weight},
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
    """Serialize to Proteus XML with Presentation, Extent, and Shape primitives."""
    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    root = ET.Element(
        "PlantModel",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "SchemaVersion": "4.0.1",
            "OriginatingSystem": "pid2graph",
            "Date": date_str,
            "Time": time_str,
        },
    )

    ET.SubElement(
        root,
        "PlantInformation",
        {
            "SchemaVersion": "4.0.1",
            "OriginatingSystem": "pid2graph",
            "OriginatingSystemVersion": "0.1.0",
            "OriginatingSystemVendor": "PIDTool",
            "CompanyName": "PIDTool",
            "Date": date_str,
            "Time": time_str,
            "Units": "mm",
            "Is3D": "no",
        },
    )

    drawing = ET.SubElement(
        root,
        "Drawing",
        {"ID": "DRW_1", "Name": drawing_name, "Title": drawing_name, "Type": "PID"},
    )
    _append_extent(drawing, (0.0, 0.0), (float(extent[0]), float(extent[1])))
    _add_xml_presentation(drawing, color="255", line_type="Solid", line_weight="0.25")

    for eq in equipment:
        x, y = float(eq["position"]["x"]), float(eq["position"]["y"])
        r = 25.0
        eq_el = ET.SubElement(
            root,
            "Equipment",
            {
                "ID": eq["id"],
                "ComponentClass": eq["type"],
                "TagName": eq["tagName"],
            },
        )
        _append_extent(eq_el, (x - r, y - r), (x + r, y + r))
        _add_xml_presentation(eq_el, color="0", line_type="Solid", line_weight="0.7")
        pos_el = ET.SubElement(eq_el, "Position")
        ET.SubElement(pos_el, "Location", {"X": str(x), "Y": str(y)})

        shp_el = ET.SubElement(eq_el, "Shape")
        _add_xml_presentation(shp_el, color="0", line_type="Solid", line_weight="0.7")
        circ_el = ET.SubElement(shp_el, "Circle", {"Radius": str(r)})
        _add_xml_presentation(circ_el, color="0", line_type="Solid", line_weight="0.7")
        cpos_el = ET.SubElement(circ_el, "Position")
        ET.SubElement(cpos_el, "Location", {"X": str(x), "Y": str(y)})
        txt_el = ET.SubElement(
            shp_el,
            "Text",
            {
                "String": eq["tagName"],
                "Font": "Arial",
                "Height": "10",
                "Justification": "CenterCenter",
            },
        )
        _add_xml_presentation(txt_el, color="0", line_type="Solid", line_weight="0.3")
        tpos_el = ET.SubElement(txt_el, "Position")
        ET.SubElement(tpos_el, "Location", {"X": str(x), "Y": str(y + r + 10.0)})

        for noz in eq.get("nozzles", []):
            nx_x, nx_y = float(noz["position"]["x"]), float(noz["position"]["y"])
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
            ET.SubElement(npos, "Location", {"X": str(nx_x), "Y": str(nx_y)})

    for comp in piping_components:
        x, y = float(comp["position"]["x"]), float(comp["position"]["y"])
        r = 12.0
        comp_el = ET.SubElement(
            root,
            "PipingComponent",
            {
                "ID": comp["id"],
                "ComponentClass": comp["type"],
                "TagName": comp["tagName"],
            },
        )
        _append_extent(comp_el, (x - r, y - r), (x + r, y + r))
        _add_xml_presentation(comp_el, color="0", line_type="Solid", line_weight="0.5")
        pos_el = ET.SubElement(comp_el, "Position")
        ET.SubElement(pos_el, "Location", {"X": str(x), "Y": str(y)})

        shp_el = ET.SubElement(comp_el, "Shape")
        circ_el = ET.SubElement(shp_el, "Circle", {"Radius": str(r)})
        _add_xml_presentation(circ_el, color="0", line_type="Solid", line_weight="0.5")
        cpos_el = ET.SubElement(circ_el, "Position")
        ET.SubElement(cpos_el, "Location", {"X": str(x), "Y": str(y)})

    for inst in instruments:
        x, y = float(inst["position"]["x"]), float(inst["position"]["y"])
        r = 15.0
        inst_el = ET.SubElement(
            root,
            "ProcessInstrumentationFunction",
            {
                "ID": inst["id"],
                "ComponentClass": "ProcessInstrumentationFunction",
                "TagName": inst["tagName"],
            },
        )
        _append_extent(inst_el, (x - r, y - r), (x + r, y + r))
        _add_xml_presentation(inst_el, color="0", line_type="Solid", line_weight="0.5")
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
        ET.SubElement(pos_el, "Location", {"X": str(x), "Y": str(y)})

        shp_el = ET.SubElement(inst_el, "Shape")
        circ_el = ET.SubElement(shp_el, "Circle", {"Radius": str(r)})
        _add_xml_presentation(circ_el, color="0", line_type="Solid", line_weight="0.5")
        cpos_el = ET.SubElement(circ_el, "Position")
        ET.SubElement(cpos_el, "Location", {"X": str(x), "Y": str(y)})
        txt_el = ET.SubElement(
            shp_el,
            "Text",
            {
                "String": inst["tagName"],
                "Font": "Arial",
                "Height": "8",
                "Justification": "CenterCenter",
            },
        )
        _add_xml_presentation(txt_el, color="0", line_type="Solid", line_weight="0.3")
        tpos_el = ET.SubElement(txt_el, "Position")
        ET.SubElement(tpos_el, "Location", {"X": str(x), "Y": str(y)})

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
            pts = seg["centerLine"]
            if pts:
                xs = [float(p["x"]) for p in pts]
                ys = [float(p["y"]) for p in pts]
                _append_extent(seg_el, (min(xs), min(ys)), (max(xs), max(ys)))
                _add_xml_presentation(seg_el, color="0", line_type="Solid", line_weight="0.5")

                shp_el = ET.SubElement(seg_el, "Shape")
                pl_el = ET.SubElement(shp_el, "PolyLine")
                _add_xml_presentation(pl_el, color="0", line_type="Solid", line_weight="0.5")
                for pt in pts:
                    ET.SubElement(pl_el, "Coordinate", {"X": str(pt["x"]), "Y": str(pt["y"])})

                cl_el = ET.SubElement(seg_el, "CenterLine")
                for pt in pts:
                    ET.SubElement(cl_el, "Coordinate", {"X": str(pt["x"]), "Y": str(pt["y"])})

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(str(output_path), encoding="utf-8", xml_declaration=True)
