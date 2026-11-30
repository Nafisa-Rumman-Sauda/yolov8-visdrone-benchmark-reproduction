from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained detector on the validation split only.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data), split="val", imgsz=args.imgsz, device=args.device, plots=True)
    print({"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)})


if __name__ == "__main__":
    main()
