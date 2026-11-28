from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def prepare_unified_dataset_yaml(
    pid2graph_dir: Path,
    dataset_pid_dir: Path,
    class_map: dict[int, str],
    out_yaml: Path,
) -> Path:
    """
    Create an Ultralytics dataset YAML combining PID2Graph and Dataset-P&ID
    image/label splits with a unified class taxonomy.
    """
    spec = {
        "path": str(out_yaml.parent.resolve()),
        "train": [
            str((pid2graph_dir / "images/train").resolve()),
            str((dataset_pid_dir / "images/train").resolve()),
        ],
        "val": [
            str((pid2graph_dir / "images/val").resolve()),
            str((dataset_pid_dir / "images/val").resolve()),
        ],
        "names": {int(k): str(v) for k, v in class_map.items()},
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return out_yaml


def train_yolo_detector(
    data_yaml: Path,
    base_weights: str = "yolov8m.pt",
    epochs: int = 80,
    imgsz: int = 1024,
    batch: int = 8,
    device: str = "cpu",
    project_dir: Path = Path("runs/pid_detect"),
    seed: int = 42,
) -> Path:
    """Train YOLOv8 on P&ID symbols deterministically (CPU or GPU)."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_dir),
        name="pid_yolo",
        seed=seed,
        deterministic=True,
        workers=2,
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    logger.info("Training finished. Best weights saved at: %s", best_weights)
    return best_weights