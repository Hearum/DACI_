from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vg_pipeline.coordinates import xywh_to_xyxy
from vg_pipeline.dataset_io import resolve_image_dir
from vg_pipeline.visualize import save_annotation_preview


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render visual grounding annotations for review.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/shm/document/exp/DCAI_2/dataset"))
    parser.add_argument("--annotations-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/shm/document/exp/DCAI_2/output_viz"))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    image_dir = resolve_image_dir(args.dataset_root)
    annotations_json = args.annotations_json or (args.dataset_root / "commands" / "augmented_commands.json")
    data = json.loads(annotations_json.read_text(encoding="utf-8"))
    count = 0
    for record in data.get("commands", []):
        image_name = record.get("t2c_img") or record.get("image_id")
        if not image_name:
            continue
        image_path = image_dir / image_name
        if not image_path.exists():
            continue
        bbox = record.get("bbox")
        if not bbox:
            bbox = xywh_to_xyxy(record["2d_box"])
        record_key = str(record.get("record_id", count))
        output_name = f"{image_path.stem}__{record_key[:8]}.jpg"
        save_annotation_preview(image_path, tuple(bbox), record["command"], args.output_dir / output_name)
        count += 1
    print(f"rendered: {count}")
    print(f"output_dir: {args.output_dir}")


if __name__ == "__main__":
    main()
