from __future__ import annotations

try:
    import torch  # noqa: F401
except Exception:
    pass

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pid2graph.detect import detect_symbols
from pid2graph.eval import evaluate_prediction
from pid2graph.export import export_all
from pid2graph.lines import extract_lines_and_arrows
from pid2graph.ocr import run_ocr_pipeline
from pid2graph.preprocess import load_and_preprocess
from pid2graph.topology import build_process_graph
from pid2graph.train import prepare_unified_dataset_yaml, train_yolo_detector
from pid2graph.validate import validate_topology

logger = logging.getLogger("pid2graph")


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def run_convert(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    set_deterministic(int(cfg.get("seed", 42)))

    prep_cfg = cfg.get("preprocess", {})
    tile_size = int(prep_cfg.get("tile_size", 1024))
    tile_overlap = float(prep_cfg.get("tile_overlap", 0.20))

    # 1. Preprocess
    gray, binary_fg, _ = load_and_preprocess(
        image_path=args.input,
        deskew_max_angle=float(prep_cfg.get("deskew_max_angle", 5.0)),
        adaptive_block_size=int(prep_cfg.get("adaptive_block_size", 35)),
        adaptive_c=int(prep_cfg.get("adaptive_c", 15)),
    )

    # 2. OCR first
    text_boxes = run_ocr_pipeline(
        gray_image=gray,
        ocr_cfg=cfg.get("ocr", {}),
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )

    # 3. Symbol detection (skipped if --no-model)
    symbols = detect_symbols(
        gray_image=gray,
        det_cfg=cfg.get("detection", {}),
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        no_model=args.no_model,
        weights_override=args.weights,
    )

    # 4 & 5. Mask text/symbols & extract orthogonal lines, junctions, crossings, arrowheads
    polylines, junctions, arrowheads = extract_lines_and_arrows(
        binary_fg=binary_fg,
        text_boxes=text_boxes,
        symbols=symbols,
        lines_cfg=cfg.get("lines", {}),
    )

    # 6. Build NetworkX process topology
    graph, orphan_tags = build_process_graph(
        symbols=symbols,
        text_boxes=text_boxes,
        polylines=polylines,
        junctions=junctions,
        topo_cfg=cfg.get("topology", {}),
    )

    # 7. Validate topology
    report = validate_topology(graph=graph, orphan_tags=orphan_tags)

    # 8. Export outputs
    export_all(
        output_dir=args.output,
        gray_image=gray,
        graph=graph,
        symbols=symbols,
        text_boxes=text_boxes,
        arrowheads=arrowheads,
        report=report,
    )


def run_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    set_deterministic(int(cfg.get("seed", 42)))
    class_map = {int(k): str(v) for k, v in cfg["detection"]["class_map"].items()}
    data_yaml = prepare_unified_dataset_yaml(
        pid2graph_dir=args.pid2graph_dir,
        dataset_pid_dir=args.dataset_pid_dir,
        class_map=class_map,
        out_yaml=args.output / "unified_pid.yaml",
    )
    train_yolo_detector(
        data_yaml=data_yaml,
        base_weights=args.base_weights,
        epochs=args.epochs,
        imgsz=int(cfg["detection"].get("imgsz", 1024)),
        batch=args.batch,
        device=args.device,
        project_dir=args.output,
        seed=int(cfg.get("seed", 42)),
    )


def run_eval(args: argparse.Namespace) -> None:
    metrics = evaluate_prediction(
        pred_json_path=args.pred,
        gt_json_path=args.gt,
        iou_threshold=args.iou,
    )
    print(json.dumps(metrics, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pid2graph", description="Raster P&ID to Topology Graph CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # convert subcommand
    p_conv = sub.add_parser("convert", help="Convert a P&ID PNG into a topology graph")
    p_conv.add_argument("-i", "--input", type=Path, required=True, help="Input P&ID PNG path")
    p_conv.add_argument("-o", "--output", type=Path, required=True, help="Output directory")
    p_conv.add_argument("-c", "--config", type=Path, default=Path("config/config.yaml"), help="YAML config path")
    p_conv.add_argument("--no-model", action="store_true", help="Skip YOLO detector; use OCR tags as nodes")
    p_conv.add_argument("--weights", type=Path, default=None, help="Override YOLO weights path")
    p_conv.set_defaults(func=run_convert)

    # train subcommand
    p_train = sub.add_parser("train", help="Train YOLOv8 on PID2Graph + Dataset-P&ID")
    p_train.add_argument("--pid2graph-dir", type=Path, required=True)
    p_train.add_argument("--dataset-pid-dir", type=Path, required=True)
    p_train.add_argument("-o", "--output", type=Path, default=Path("runs/pid_detect"))
    p_train.add_argument("-c", "--config", type=Path, default=Path("config/config.yaml"))
    p_train.add_argument("--base-weights", type=str, default="yolov8m.pt")
    p_train.add_argument("--epochs", type=int, default=80)
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument("--device", type=str, default="cpu")
    p_train.set_defaults(func=run_train)

    # eval subcommand
    p_eval = sub.add_parser("eval", help="Evaluate predicted graph.json against PID2Graph ground truth")
    p_eval.add_argument("--pred", type=Path, required=True, help="Predicted graph.json")
    p_eval.add_argument("--gt", type=Path, required=True, help="Ground truth JSON")
    p_eval.add_argument("--iou", type=float, default=0.50, help="Node matching IoU threshold")
    p_eval.set_defaults(func=run_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()