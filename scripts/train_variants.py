from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

MODELS = {"n": "yolov8n.pt", "s": "yolov8s.pt", "m": "yolov8m.pt"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one YOLOv8 scale on the VisDrone training split.")
    parser.add_argument("--variant", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Examples: 0, cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs/visdrone"))
    args = parser.parse_args()
    model = YOLO(MODELS[args.variant])
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        project=str(args.project),
        name=f"yolov8{args.variant}",
        deterministic=True,
        val=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
