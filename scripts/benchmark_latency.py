from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import time

from ultralytics import YOLO
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure end-to-end single-image prediction latency.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("latency.csv"))
    args = parser.parse_args()
    images = sorted(path for path in args.images.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise SystemExit(f"No images found under {args.images}")
    model = YOLO(str(args.weights))
    use_cuda = torch.cuda.is_available() and args.device != "cpu"

    def synchronize() -> None:
        if use_cuda:
            torch.cuda.synchronize()

    def predict(index: int) -> float:
        image = images[index % len(images)]
        synchronize()
        start = time.perf_counter()
        model.predict(source=str(image), imgsz=args.imgsz, device=args.device, verbose=False)
        synchronize()
        return (time.perf_counter() - start) * 1000

    for index in range(args.warmup):
        predict(index)
    timings = [predict(index) for index in range(args.iterations)]
    ordered = sorted(timings)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["weights", "device", "image_size", "iterations", "mean_ms", "p50_ms", "p95_ms", "images_per_second"])
        writer.writeheader()
        writer.writerow({
            "weights": args.weights,
            "device": args.device or "auto",
            "image_size": args.imgsz,
            "iterations": args.iterations,
            "mean_ms": statistics.mean(timings),
            "p50_ms": statistics.median(timings),
            "p95_ms": p95,
            "images_per_second": 1000 / statistics.mean(timings),
        })
    print(f"Saved measured end-to-end latency to {args.output}; record GPU, driver and package versions alongside it.")


if __name__ == "__main__":
    main()
