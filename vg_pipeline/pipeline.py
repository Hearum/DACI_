from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from .coordinates import (
    bbox_xyxy_to_qwen_xyxy_1000,
    bbox_xyxy_to_qwen_yxxy_1000,
    clip_bbox_xyxy,
)
from .dataset_io import (
    append_jsonl,
    build_augmented_command_record,
    build_detector_labels,
    iter_image_paths,
    load_cached_preview_annotations,
    load_existing_record_ids,
    load_finished_image_names,
    make_stable_token,
    order_image_paths,
    resolve_image_dir,
    write_consolidated_dataset,
)
from .detectors import DetectorError, build_detector
from .qwen_client import QwenClient, SKIP_NON_OBJECT_TOKEN, VLMClientError, VLMQuotaExceededError
from .schema import Detection
from .visualize import highlight_target_box, save_multi_annotation_preview


SUPPORTED_BOX_PROMPT_FORMATS = {
    "pixel_xyxy",
    "normalized_xyxy_1000",
    "normalized_yxxy_1000",
}


@dataclass(slots=True)
class PipelineConfig:
    dataset_root: Path
    images_dir: Path | None = None
    commands_dir: Path | None = None
    output_json: Path | None = None
    cache_jsonl: Path | None = None
    progress_jsonl: Path | None = None
    pause_state_json: Path | None = None
    viz_dir: Path | None = None
    detector_backend: str = "mmdet_nuimages"
    detector_model: str | None = None
    detector_checkpoint: str | None = None
    max_objects_per_image: int = 3
    image_order: str = "split_ratio"
    train_per_cycle: int = 8
    test_per_cycle: int = 1
    val_per_cycle: int = 1
    min_box_area_ratio: float = 0.002
    max_box_area_ratio: float = 0.6
    min_detection_score: float = 0.5
    qwen_box_prompt_format: str = "normalized_yxxy_1000"
    vlm_base_url: str = "http://127.0.0.1:3003/v1"
    vlm_model: str = "Qwen2.5-VL-32B-Instruct"
    vlm_api_key: str | None = None
    timeout: float = 60.0
    max_retries: int = 2
    seed: int = 7
    max_images: int | None = None
    resume: bool = True
    save_viz: bool = True
    viz_every_n_images: int = 1
    use_box_overlay: bool = True

    def __post_init__(self) -> None:
        self.dataset_root = Path(self.dataset_root)
        self.commands_dir = Path(self.commands_dir) if self.commands_dir else self.dataset_root / "commands"
        self.images_dir = Path(self.images_dir) if self.images_dir else resolve_image_dir(self.dataset_root)
        self.output_json = Path(self.output_json) if self.output_json else self.commands_dir / "augmented_commands.json"
        default_cache = self.output_json.with_suffix(".cache.jsonl")
        self.cache_jsonl = Path(self.cache_jsonl) if self.cache_jsonl else default_cache
        default_progress = self.output_json.with_suffix(".progress.jsonl")
        self.progress_jsonl = Path(self.progress_jsonl) if self.progress_jsonl else default_progress
        default_pause_state = self.output_json.with_suffix(".paused.json")
        self.pause_state_json = Path(self.pause_state_json) if self.pause_state_json else default_pause_state
        self.viz_dir = Path(self.viz_dir) if self.viz_dir else self.dataset_root.parent / "output_viz"
        if self.max_objects_per_image <= 0:
            raise ValueError("max_objects_per_image must be positive")
        if self.max_images is not None and self.max_images <= 0:
            raise ValueError("max_images must be positive when provided")
        if not 0.0 <= self.min_detection_score <= 1.0:
            raise ValueError("min_detection_score must be within [0.0, 1.0]")
        if self.viz_every_n_images <= 0:
            raise ValueError("viz_every_n_images must be positive")
        if self.qwen_box_prompt_format not in SUPPORTED_BOX_PROMPT_FORMATS:
            raise ValueError(
                f"unsupported qwen_box_prompt_format={self.qwen_box_prompt_format}; "
                f"expected one of {sorted(SUPPORTED_BOX_PROMPT_FORMATS)}"
            )


def _select_prompt_box(
    *,
    bbox_xyxy: list[int],
    qwen_box_xyxy_1000: list[int],
    qwen_box_yxxy_1000: list[int],
    preferred_format: str,
) -> list[int]:
    if preferred_format == "pixel_xyxy":
        return bbox_xyxy
    if preferred_format == "normalized_xyxy_1000":
        return qwen_box_xyxy_1000
    if preferred_format == "normalized_yxxy_1000":
        return qwen_box_yxxy_1000
    raise ValueError(f"unsupported preferred box format: {preferred_format}")


def _build_box_metadata(
    *,
    bbox_xyxy: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    preferred_format: str,
) -> dict[str, Any]:
    bbox_list = list(bbox_xyxy)
    qwen_box_xyxy_1000 = bbox_xyxy_to_qwen_xyxy_1000(bbox_xyxy, image_width, image_height)
    qwen_box_yxxy_1000 = bbox_xyxy_to_qwen_yxxy_1000(bbox_xyxy, image_width, image_height)
    preferred_box = _select_prompt_box(
        bbox_xyxy=bbox_list,
        qwen_box_xyxy_1000=qwen_box_xyxy_1000,
        qwen_box_yxxy_1000=qwen_box_yxxy_1000,
        preferred_format=preferred_format,
    )
    return {
        "qwen_box_prompt_format": preferred_format,
        "qwen_box_prompt_value": preferred_box,
        "qwen_box_xyxy_1000": qwen_box_xyxy_1000,
        "qwen_box_yxxy_1000": qwen_box_yxxy_1000,
    }


def _select_detections(detections: list[Detection], image_name: str, max_items: int, seed: int) -> list[Detection]:
    if not detections:
        return []
    ranked = sorted(detections, key=lambda det: det.score, reverse=True)
    upper = min(len(ranked), max_items)
    # Once an image has valid detections, always annotate at least one object.
    k = random.Random(f"{seed}:{image_name}:topk").randint(1, upper)
    return ranked[:k]


def run_pipeline(config: PipelineConfig) -> dict[str, int]:
    candidate_labels = build_detector_labels(config.commands_dir)
    detector = build_detector(
        backend=config.detector_backend,
        candidate_labels=candidate_labels,
        detector_model=config.detector_model,
        detector_checkpoint=config.detector_checkpoint,
        min_box_area_ratio=config.min_box_area_ratio,
        max_box_area_ratio=config.max_box_area_ratio,
    )
    qwen_client = QwenClient(
        base_url=config.vlm_base_url,
        model=config.vlm_model,
        api_key=config.vlm_api_key,
        timeout=config.timeout,
        max_retries=config.max_retries,
    )

    image_paths = order_image_paths(
        iter_image_paths(config.images_dir),
        order_mode=config.image_order,
        train_per_cycle=config.train_per_cycle,
        test_per_cycle=config.test_per_cycle,
        val_per_cycle=config.val_per_cycle,
    )
    if config.max_images is not None:
        image_paths = image_paths[: config.max_images]

    existing_record_ids = load_existing_record_ids(config.cache_jsonl) if config.resume else set()
    cached_preview_annotations = load_cached_preview_annotations(config.cache_jsonl) if config.resume else {}
    finished_images = load_finished_image_names(config.progress_jsonl) if config.resume else set()
    visualized_buckets: set[int] = set()
    pause_payload: dict[str, Any] | None = None
    if config.pause_state_json.exists():
        config.pause_state_json.unlink()
    stats = {
        "images_seen": 0,
        "images_with_results": 0,
        "images_no_detections": 0,
        "images_below_score_threshold": 0,
        "images_already_done": 0,
        "skipped_existing": 0,
        "detector_failures": 0,
        "vlm_failures": 0,
        "records_written": 0,
        "viz_images_written": 0,
        "paused_due_to_api_error": 0,
        "vlm_skipped_non_object": 0,
    }

    for image_index, image_path in enumerate(tqdm(image_paths, desc="Augmenting", unit="image"), start=1):
        if config.resume and image_path.name in finished_images:
            stats["images_already_done"] += 1
            continue
        stats["images_seen"] += 1
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image_width, image_height = image.size
                detections = detector.detect(image_path)
                if not detections:
                    stats["images_no_detections"] += 1
                    append_jsonl(
                        config.progress_jsonl,
                        {
                            "image_name": image_path.name,
                            "status": "no_detections",
                        },
                    )
                    finished_images.add(image_path.name)
                    continue
                detections = [detection for detection in detections if detection.score >= config.min_detection_score]
                if not detections:
                    stats["images_below_score_threshold"] += 1
                    append_jsonl(
                        config.progress_jsonl,
                        {
                            "image_name": image_path.name,
                            "status": "below_score_threshold",
                            "min_detection_score": config.min_detection_score,
                        },
                    )
                    finished_images.add(image_path.name)
                    continue

                selected = _select_detections(detections, image_path.name, config.max_objects_per_image, config.seed)
                preview_annotations = list(cached_preview_annotations.get(image_path.name, []))
                image_has_result = bool(preview_annotations)
                resolved_count = 0
                vlm_failed = False
                vlm_pause_error: VLMClientError | None = None
                for detection in selected:
                    bbox_xyxy = clip_bbox_xyxy(detection.bbox_xyxy, image_width, image_height)
                    record_id = make_stable_token("record", image_path.name, bbox_xyxy)
                    if config.resume and record_id in existing_record_ids:
                        stats["skipped_existing"] += 1
                        resolved_count += 1
                        continue

                    box_metadata = _build_box_metadata(
                        bbox_xyxy=bbox_xyxy,
                        image_width=image_width,
                        image_height=image_height,
                        preferred_format=config.qwen_box_prompt_format,
                    )
                    query_image = highlight_target_box(image, bbox_xyxy) if config.use_box_overlay else image.copy()
                    try:
                        prompt = qwen_client.generate_referring_expression(
                            image=query_image,
                            bbox_xyxy=list(bbox_xyxy),
                            qwen_box_xyxy_1000=box_metadata["qwen_box_xyxy_1000"],
                            qwen_box_yxxy_1000=box_metadata["qwen_box_yxxy_1000"],
                            preferred_box=box_metadata["qwen_box_prompt_value"],
                            preferred_box_name=config.qwen_box_prompt_format,
                            detector_label=detection.label,
                        )
                    except VLMClientError as exc:
                        vlm_pause_error = exc
                        vlm_failed = True
                        prefix = "VLM-Quota" if isinstance(exc, VLMQuotaExceededError) else "VLM-Pause"
                        tqdm.write(f"[{prefix}][{image_path.name}] {exc}")
                        break
                    normalized_prompt = prompt.strip().upper().rstrip(".! ")
                    if normalized_prompt == SKIP_NON_OBJECT_TOKEN:
                        stats["vlm_skipped_non_object"] += 1
                        continue

                    record = build_augmented_command_record(
                        image_name=image_path.name,
                        prompt=prompt,
                        bbox_xyxy=bbox_xyxy,
                        detector_label=detection.label,
                        detector_score=detection.score,
                        detector_backend=detection.source,
                        box_metadata=box_metadata,
                    )
                    append_jsonl(config.cache_jsonl, record)
                    existing_record_ids.add(record_id)
                    resolved_count += 1
                    preview_annotations.append((bbox_xyxy, prompt))
                    cached_preview_annotations.setdefault(image_path.name, []).append((bbox_xyxy, prompt))
                    stats["records_written"] += 1
                    image_has_result = True

                if config.save_viz and image_has_result:
                    latest_preview_path = config.viz_dir / "test_img.png"
                    save_multi_annotation_preview(image_path, preview_annotations, latest_preview_path)
                    stats["viz_images_written"] += 1

                viz_bucket = (image_index - 1) // config.viz_every_n_images
                should_save_preview = config.save_viz and image_has_result and viz_bucket not in visualized_buckets
                if should_save_preview:
                    viz_name = f"{image_path.stem}__preview.jpg"
                    save_multi_annotation_preview(image_path, preview_annotations, config.viz_dir / viz_name)
                    visualized_buckets.add(viz_bucket)
                    stats["viz_images_written"] += 1

                if image_has_result:
                    stats["images_with_results"] += 1
                status = "completed" if resolved_count == len(selected) and not vlm_failed else "partial"
                if vlm_pause_error is not None:
                    status = "paused_vlm_error"
                progress_payload = {
                    "image_name": image_path.name,
                    "status": status,
                    "selected_target_count": len(selected),
                    "resolved_target_count": resolved_count,
                    "vlm_failed": vlm_failed,
                }
                if vlm_pause_error is not None:
                    progress_payload["pause_reason"] = str(vlm_pause_error)
                    progress_payload["pause_type"] = (
                        "quota_exhausted" if isinstance(vlm_pause_error, VLMQuotaExceededError) else "vlm_error"
                    )
                append_jsonl(config.progress_jsonl, progress_payload)
                if progress_payload["status"] == "completed":
                    finished_images.add(image_path.name)
                if vlm_pause_error is not None:
                    stats["paused_due_to_api_error"] = 1
                    pause_payload = {
                        "status": "paused_vlm_error",
                        "image_name": image_path.name,
                        "selected_target_count": len(selected),
                        "resolved_target_count": resolved_count,
                        "pause_reason": str(vlm_pause_error),
                        "pause_type": "quota_exhausted" if isinstance(vlm_pause_error, VLMQuotaExceededError) else "vlm_error",
                        "progress_jsonl": str(config.progress_jsonl),
                        "cache_jsonl": str(config.cache_jsonl),
                    }
                    config.pause_state_json.parent.mkdir(parents=True, exist_ok=True)
                    with config.pause_state_json.open("w", encoding="utf-8") as handle:
                        json.dump(pause_payload, handle, ensure_ascii=False, indent=2)
                    break
        except DetectorError as exc:
            stats["detector_failures"] += 1
            tqdm.write(f"[Detector][{image_path.name}] {exc}")
        except OSError as exc:
            stats["detector_failures"] += 1
            tqdm.write(f"[Image][{image_path.name}] {exc}")
        except Exception as exc:
            stats["detector_failures"] += 1
            tqdm.write(f"[Unhandled][{image_path.name}] {exc}")
        if pause_payload is not None:
            break

    write_consolidated_dataset(config.cache_jsonl, config.output_json)
    return stats
