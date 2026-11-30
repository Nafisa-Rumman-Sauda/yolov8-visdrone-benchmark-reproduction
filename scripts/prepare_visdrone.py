from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil

from PIL import Image

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
]


def convert_annotation(line: str, width: int, height: int) -> str | None:
    fields = [int(value) for value in line.strip().split(",")]
    if len(fields) < 8:
        raise ValueError(f"Expected 8 VisDrone fields, received {len(fields)}: {line!r}")
    x, y, box_w, box_h, score, category = fields[:6]
    if score == 0 or category not in range(1, 11):
        return None
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + box_w), min(height, y + box_h)
    if x2 <= x1 or y2 <= y1:
        return None
    center_x = (x1 + x2) / (2 * width)
    center_y = (y1 + y2) / (2 * height)
    norm_w = (x2 - x1) / width
    norm_h = (y2 - y1) / height
    return f"{category - 1} {center_x:.8f} {center_y:.8f} {norm_w:.8f} {norm_h:.8f}"


def convert_split(images_dir: Path, annotations_dir: Path, output_dir: Path) -> dict[str, int]:
    output_images = output_dir / "images"
    output_labels = output_dir / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    for image_path in sorted(images_dir.glob("*.jpg")):
        annotation_path = annotations_dir / f"{image_path.stem}.txt"
        if not annotation_path.exists():
            raise FileNotFoundError(f"Missing annotation for {image_path.name}: {annotation_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        labels = []
        for line in annotation_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            converted = convert_annotation(line, width, height)
            if converted is not None:
                labels.append(converted)
                counts[converted.split()[0]] += 1
        shutil.copy2(image_path, output_images / image_path.name)
        (output_labels / f"{image_path.stem}.txt").write_text("\n".join(labels), encoding="utf-8")
    if not any(output_images.iterdir()):
        raise ValueError(f"No .jpg images found in {images_dir}")
    return dict(counts)


def main() -> None:
    import yaml
    parser = argparse.ArgumentParser(description="Convert official VisDrone train/val annotations to YOLO format.")
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--val-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train_counts = convert_split(args.train_images, args.train_annotations, args.output / "train")
    val_counts = convert_split(args.val_images, args.val_annotations, args.output / "val")
    config = {
        "path": str(args.output.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    (args.output / "visdrone.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print({"train_instances": train_counts, "val_instances": val_counts, "config": str(args.output / 'visdrone.yaml')})


if __name__ == "__main__":
    main()
