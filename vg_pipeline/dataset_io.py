from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable

from .coordinates import BBox, xyxy_to_xywh


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DATASET_LABEL_MAP = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction vehicle",
    "vehicle.emergency.police": "police car",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "child",
    "human.pedestrian.construction_worker": "construction worker",
    "human.pedestrian.personal_mobility": "person on mobility device",
    "human.pedestrian.police_officer": "police officer",
    "human.pedestrian.wheelchair": "wheelchair user",
    "human.pedestrian.stroller": "stroller",
    "movable_object.trafficcone": "traffic cone",
    "movable_object.pushable_pullable": "cart",
    "movable_object.barrier": "barrier",
    "movable_object.debris": "debris",
    "static_object.bicycle_rack": "bicycle rack",
    "animal": "animal",
}

FALLBACK_LABELS = [
    "car",
    "pedestrian",
    "truck",
    "bus",
    "traffic cone",
    "motorcycle",
    "bicycle",
    "barrier",
    "trailer",
    "construction vehicle",
    "cart",
    "bicycle rack",
    "police car",
    "animal",
]


def resolve_image_dir(dataset_root: Path) -> Path:
    for candidate in (dataset_root / "images", dataset_root / "image"):
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"could not find an image directory under {dataset_root}; expected dataset/images or dataset/image"
    )


def iter_image_paths(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())


def infer_image_split(image_path: Path | str) -> str:
    name = Path(image_path).stem.lower()
    if re.search(r"(^|[_-])train([_-]|$)", name):
        return "train"
    if re.search(r"(^|[_-])test([_-]|$)", name):
        return "test"
    if re.search(r"(^|[_-])val([_-]|$)", name) or re.search(r"(^|[_-])validation([_-]|$)", name):
        return "val"
    return "other"


def order_image_paths(
    image_paths: list[Path],
    *,
    order_mode: str = "split_ratio",
    train_per_cycle: int = 8,
    test_per_cycle: int = 1,
    val_per_cycle: int = 1,
) -> list[Path]:
    ordered = sorted(image_paths)
    if order_mode == "sorted":
        return ordered
    if order_mode != "split_ratio":
        raise ValueError(f"unsupported order_mode: {order_mode}")
    if train_per_cycle <= 0 or test_per_cycle <= 0 or val_per_cycle <= 0:
        raise ValueError("train_per_cycle, test_per_cycle, and val_per_cycle must be positive")

    groups = {
        "train": deque([path for path in ordered if infer_image_split(path) == "train"]),
        "test": deque([path for path in ordered if infer_image_split(path) == "test"]),
        "val": deque([path for path in ordered if infer_image_split(path) == "val"]),
    }
    used: set[Path] = set()
    mixed: list[Path] = []

    while (
        len(groups["train"]) >= train_per_cycle
        and len(groups["test"]) >= test_per_cycle
        and len(groups["val"]) >= val_per_cycle
    ):
        for _ in range(train_per_cycle):
            path = groups["train"].popleft()
            mixed.append(path)
            used.add(path)
        for _ in range(test_per_cycle):
            path = groups["test"].popleft()
            mixed.append(path)
            used.add(path)
        for _ in range(val_per_cycle):
            path = groups["val"].popleft()
            mixed.append(path)
            used.add(path)

    for path in ordered:
        if path not in used:
            mixed.append(path)
    return mixed


def _normalize_obj_name(raw_name: str) -> str:
    if not raw_name:
        return ""
    if raw_name in DATASET_LABEL_MAP:
        return DATASET_LABEL_MAP[raw_name]
    tokens = [token for token in raw_name.replace("_", " ").split(".") if token]
    if "pedestrian" in tokens:
        return "pedestrian"
    if not tokens:
        return raw_name.replace("_", " ").strip()
    return tokens[-1].strip()


def load_reference_commands(commands_dir: Path) -> Iterable[dict[str, Any]]:
    for json_path in sorted(commands_dir.glob("*_commands.json")):
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        for item in data.get("commands", []):
            yield item


def build_detector_labels(commands_dir: Path) -> list[str]:
    counts: Counter[str] = Counter()
    for command in load_reference_commands(commands_dir):
        label = _normalize_obj_name(str(command.get("obj_name", "")))
        if label:
            counts[label] += 1
    labels = [label for label, _ in counts.most_common()]
    for fallback in FALLBACK_LABELS:
        if fallback not in labels:
            labels.append(fallback)
    return labels


def make_stable_token(namespace: str, *parts: Any) -> str:
    payload = "::".join([namespace, *[json.dumps(part, sort_keys=True) for part in parts]])
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def build_augmented_command_record(
    *,
    image_name: str,
    prompt: str,
    bbox_xyxy: BBox,
    detector_label: str,
    detector_score: float,
    detector_backend: str,
    box_metadata: dict[str, Any],
) -> dict[str, Any]:
    scene_token = make_stable_token("scene", image_name)
    sample_token = make_stable_token("sample", image_name, bbox_xyxy)
    box_token = make_stable_token("box", image_name, bbox_xyxy)
    command_token = make_stable_token("command", image_name, bbox_xyxy, prompt)
    record_id = make_stable_token("record", image_name, bbox_xyxy)
    return {
        "record_id": record_id,
        "source": "synthetic_vg_pipeline",
        "scene_token": scene_token,
        "sample_token": sample_token,
        "box_token": box_token,
        "command_token": command_token,
        "image_id": image_name,
        "t2c_img": image_name,
        "obj_name": detector_label or "proposal",
        "command": prompt,
        "bbox": list(bbox_xyxy),
        "2d_box": xyxy_to_xywh(bbox_xyxy),
        "detector_label": detector_label or "proposal",
        "detector_score": round(float(detector_score), 6),
        "detector_backend": detector_backend,
        **box_metadata,
    }


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_existing_record_ids(path: Path) -> set[str]:
    return {item["record_id"] for item in load_jsonl(path) if "record_id" in item}


def load_cached_preview_annotations(path: Path) -> dict[str, list[tuple[BBox, str]]]:
    by_image: dict[str, list[tuple[BBox, str]]] = {}
    for item in load_jsonl(path):
        image_name = item.get("image_id") or item.get("t2c_img")
        bbox = item.get("bbox")
        command = item.get("command")
        if not image_name or not isinstance(bbox, list) or len(bbox) != 4 or not command:
            continue
        by_image.setdefault(str(image_name), []).append((tuple(int(value) for value in bbox), str(command)))
    return by_image


def load_finished_image_names(path: Path) -> set[str]:
    finished: set[str] = set()
    for item in load_jsonl(path):
        if item.get("status") in {"completed", "no_detections", "below_score_threshold"} and item.get("image_name"):
            finished.add(str(item["image_name"]))
    return finished


def split_output_paths_from_combined(output_json: Path) -> dict[str, Path]:
    stem = output_json.stem
    if stem.endswith("_commands"):
        prefix = stem[: -len("_commands")]
        return {
            split: output_json.with_name(f"{prefix}_{split}_commands.json" if prefix else f"{split}_commands.json")
            for split in ("train", "val", "test")
        }
    return {split: output_json.with_name(f"{stem}_{split}{output_json.suffix}") for split in ("train", "val", "test")}


def _build_dataset_payload(commands: list[dict[str, Any]]) -> dict[str, Any]:
    scene_tokens = list(dict.fromkeys(item["scene_token"] for item in commands if "scene_token" in item))
    return {
        "commands": commands,
        "scene_tokens": scene_tokens,
    }


def jsonl_output_path_from_json(output_json: Path) -> Path:
    return output_json.with_suffix(".jsonl")


def split_jsonl_output_paths_from_combined(output_json: Path) -> dict[str, Path]:
    return {split: jsonl_output_path_from_json(path) for split, path in split_output_paths_from_combined(output_json).items()}


def write_consolidated_dataset(cache_jsonl: Path, output_json: Path) -> dict[str, Any]:
    commands = load_jsonl(cache_jsonl)
    payload = _build_dataset_payload(commands)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    _write_jsonl_records(jsonl_output_path_from_json(output_json), commands)

    split_buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for item in commands:
        image_name = str(item.get("image_id") or item.get("t2c_img") or "")
        split = infer_image_split(image_name)
        if split in split_buckets:
            split_buckets[split].append(item)

    split_json_paths = split_output_paths_from_combined(output_json)
    split_jsonl_paths = split_jsonl_output_paths_from_combined(output_json)
    for split, split_path in split_json_paths.items():
        split_payload = _build_dataset_payload(split_buckets[split])
        split_path.parent.mkdir(parents=True, exist_ok=True)
        with split_path.open("w", encoding="utf-8") as handle:
            json.dump(split_payload, handle, ensure_ascii=False, indent=2)
        _write_jsonl_records(split_jsonl_paths[split], split_buckets[split])
    return payload


def _write_jsonl_records(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
