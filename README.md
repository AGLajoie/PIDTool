# pid2graph

Convert raster P&ID diagrams (PNG) into structured process-topology graphs (`JSON`, `GraphML`, `CSV`) with visual QA overlays.

## Installation (Python 3.11)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

@startuml
title PIDTool (src/pid2graph) - Script & Function Blockflow

skinparam componentStyle rectangle
skinparam shadowing false

package "Entry & Orchestration" {
  [setup_and_run.bat] as BAT
  [cli.py\n- build_parser()\n- load_config()\n- run_convert()\n- run_train() / run_eval()] as CLI
}

package "Core Computer Vision & Graph Pipeline" {
  [preprocess.py\n- load_and_preprocess()\n- compute_iou()] as PREP
  [ocr.py\n- run_ocr_pipeline()] as OCR
  [detect.py\n- detect_symbols()] as DET
  [lines.py\n- extract_lines_and_arrows()\n- mask_detections()\n- _point_to_segment_dist()] as LINES
  [topology.py\n- build_process_graph()] as TOPO
  [validate.py\n- validate_topology()] as VAL
}

package "Serialization & DEXPI Export" {
  [export.py\n- export_all()\n- _render_qa_overlay()] as EXP
  [dexpi_exporter.py\n- export_for_dexpi_studio()\n- _nearest_tag()\n- _to_cad_coords()\n- _write_dexpi_json()\n- _write_proteus_xml()] as DEXPI
}

package "Offline Evaluation" {
  [eval.py\n- evaluate_prediction()\n- _compute_ap_11pt()] as EVAL
}

' Execution Flow
BAT --> CLI : python -m pid2graph.cli convert\n(loops data/*.png)
CLI --> PREP : gray, binary_fg
CLI --> OCR : text_boxes
CLI --> DET : symbols (SymbolDetection)
PREP --> OCR
PREP --> DET

PREP --> LINES : binary_fg
OCR --> LINES : text_boxes
DET --> LINES : symbols
LINES --> TOPO : polylines, junctions,\narrowheads

DET --> TOPO : symbols
OCR --> TOPO : text_boxes
TOPO --> VAL : graph (nx.DiGraph),\norphan_tags
VAL --> EXP : report (ValidationReport)

CLI --> EXP : gray, graph, symbols,\ntext_boxes, arrowheads
EXP --> DEXPI : export_for_dexpi_studio()\n(dexpi_model.json & .xml)
EXP --> EXP : graph.json, graph.graphml,\nedges.csv, overlay.png

CLI --> EVAL : run_eval() (standalone)

@enduml