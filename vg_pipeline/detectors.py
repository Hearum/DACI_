from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from copy import deepcopy

import cv2
import numpy as np
from PIL import Image

from .coordinates import BBox, bbox_area, clip_bbox_xyxy, non_max_suppression_indices
from .schema import Detection


class DetectorError(RuntimeError):
    """Raised when a detector backend cannot run."""


DEFAULT_GROUNDING_DINO_REPO = "IDEA-Research/grounding-dino-base"
DEFAULT_GROUNDING_DINO_SNAPSHOT_ROOT = Path.home() / ".cache" / "huggingface" / "hub" / "models--IDEA-Research--grounding-dino-base" / "snapshots"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MMDET_NUIMAGES_CONFIG_CANDIDATES = (
    PROJECT_ROOT / "third_party" / "mmdetection3d" / "configs" / "nuimages" / "cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py",
    PROJECT_ROOT / "third_party" / "mmdetection3d" / "configs" / "nuimages" / "htc_r50_fpn_coco-20e-1x_nuim.py",
    Path.home() / "mmdetection3d" / "configs" / "nuimages" / "cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py",
    Path.home() / "mmdetection3d" / "configs" / "nuimages" / "htc_r50_fpn_coco-20e-1x_nuim.py",
    Path.home() / "mmdetection" / "configs" / "nuimages" / "cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py",
    Path.home() / "mmdetection" / "configs" / "nuimages" / "htc_r50_fpn_coco-20e-1x_nuim.py",
)
DEFAULT_TRAFFIC_OBJECT_LABELS = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic cone",
    "barrier",
    "animal",
    "police car",
)
LABEL_SYNONYMS = {
    "person": "pedestrian",
    "adult": "pedestrian",
    "people": "pedestrian",
    "traffic cone": "traffic cone",
    "traffic_cone": "traffic cone",
    "construction vehicle": "construction vehicle",
    "construction_vehicle": "construction vehicle",
    "motorbike": "motorcycle",
    "bike": "bicycle",
}
BACKGROUND_LABEL_TERMS = {
    "background",
    "road",
    "lane",
    "street",
    "sidewalk",
    "crosswalk",
    "curb",
    "pavement",
    "asphalt",
    "sky",
    "cloud",
    "tree",
    "grass",
    "building",
    "facade",
    "wall",
    "shadow",
    "reflection",
    "paint",
    "marking",
    "region",
    "area",
    "scene",
}


def normalize_label_text(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", label.lower())).strip()


def dedupe_candidate_labels(labels: Iterable[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for label in [*labels, *DEFAULT_TRAFFIC_OBJECT_LABELS]:
        cleaned = str(label).strip()
        normalized = normalize_label_text(cleaned)
        if not normalized or normalized in seen:
            continue
        deduped.append(cleaned)
        seen.add(normalized)
    return deduped


def build_candidate_label_aliases(candidate_labels: Iterable[str]) -> list[tuple[str, str]]:
    return [
        (normalize_label_text(label), label)
        for label in sorted(
            dedupe_candidate_labels(candidate_labels),
            key=lambda value: (-len(normalize_label_text(value).split()), -len(normalize_label_text(value))),
        )
    ]


def canonicalize_object_label(raw_label: str, candidate_label_aliases: list[tuple[str, str]]) -> str | None:
    normalized = normalize_label_text(raw_label)
    if not normalized:
        return None
    normalized = LABEL_SYNONYMS.get(normalized, normalized)
    normalized_tokens = set(normalized.split())
    if normalized_tokens.intersection(BACKGROUND_LABEL_TERMS):
        return None
    for alias, canonical in candidate_label_aliases:
        alias_tokens = set(alias.split())
        if normalized == alias or alias in normalized or alias_tokens.issubset(normalized_tokens):
            return canonical
    return None


def is_object_like_box(
    bbox: BBox,
    *,
    image_width: int,
    image_height: int,
    image_area: float,
    min_box_side: int,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    max_border_touch_area_ratio: float,
    max_top_border_height_ratio: float,
    max_top_border_area_ratio: float,
    max_side_border_height_ratio: float,
    max_side_border_area_ratio: float,
) -> bool:
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    area_ratio = (width * height) / image_area
    aspect_ratio = width / max(height, 1)
    height_ratio = height / max(image_height, 1)
    touches_left = x1 <= 1
    touches_top = y1 <= 1
    touches_right = x2 >= image_width - 1
    touches_bottom = y2 >= image_height - 1
    border_touch_count = sum((touches_left, touches_top, touches_right, touches_bottom))
    if width < min_box_side or height < min_box_side:
        return False
    if aspect_ratio < min_aspect_ratio or aspect_ratio > max_aspect_ratio:
        return False
    if border_touch_count >= 2 and area_ratio > max_border_touch_area_ratio:
        return False
    if touches_top and height_ratio > max_top_border_height_ratio:
        return False
    if touches_top and area_ratio > max_top_border_area_ratio:
        return False
    if (touches_left or touches_right) and height_ratio > max_side_border_height_ratio and area_ratio > max_side_border_area_ratio:
        return False
    return True


def resolve_grounding_dino_model_path(detector_model: str | None = None) -> str:
    if detector_model:
        return detector_model
    if DEFAULT_GROUNDING_DINO_SNAPSHOT_ROOT.exists():
        snapshots = sorted(path for path in DEFAULT_GROUNDING_DINO_SNAPSHOT_ROOT.iterdir() if path.is_dir())
        if snapshots:
            return str(snapshots[-1])
    return DEFAULT_GROUNDING_DINO_REPO


def resolve_mmdet_nuimages_config_path(detector_model: str | None = None) -> str:
    if detector_model:
        return detector_model
    for candidate in DEFAULT_MMDET_NUIMAGES_CONFIG_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    raise DetectorError(
        "mmdet_nuimages backend requires detector_model to point to a nuImages MMDetection/MMDetection3D config"
    )


@dataclass(slots=True)
class GroundingDinoDetector:
    model_name_or_path: str
    candidate_labels: list[str]
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    device: str | None = None
    min_box_area_ratio: float = 0.001
    max_box_area_ratio: float = 0.75
    min_box_side: int = 12
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 8.0
    max_border_touch_area_ratio: float = 0.18
    max_top_border_height_ratio: float = 0.72
    max_top_border_area_ratio: float = 0.14
    max_side_border_height_ratio: float = 0.65
    max_side_border_area_ratio: float = 0.2
    nms_iou_threshold: float = 0.6
    max_detections: int = 64
    _processor: object | None = field(init=False, default=None, repr=False)
    _model: object | None = field(init=False, default=None, repr=False)
    _candidate_label_aliases: list[tuple[str, str]] = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.candidate_labels = dedupe_candidate_labels(self.candidate_labels)
        self._candidate_label_aliases = build_candidate_label_aliases(self.candidate_labels)

    def _ensure_model(self) -> None:
        if self._processor is not None and self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise DetectorError("Grounding DINO backend requires torch and transformers") from exc

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(self.model_name_or_path)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name_or_path).to(self.device)
        self._model.eval()

    def _canonicalize_label(self, raw_label: str) -> str | None:
        return canonicalize_object_label(raw_label, self._candidate_label_aliases)

    def _is_object_like_box(self, bbox: BBox, image_width: int, image_height: int, image_area: float) -> bool:
        return is_object_like_box(
            bbox,
            image_width=image_width,
            image_height=image_height,
            image_area=image_area,
            min_box_side=self.min_box_side,
            min_aspect_ratio=self.min_aspect_ratio,
            max_aspect_ratio=self.max_aspect_ratio,
            max_border_touch_area_ratio=self.max_border_touch_area_ratio,
            max_top_border_height_ratio=self.max_top_border_height_ratio,
            max_top_border_area_ratio=self.max_top_border_area_ratio,
            max_side_border_height_ratio=self.max_side_border_height_ratio,
            max_side_border_area_ratio=self.max_side_border_area_ratio,
        )

    def detect(self, image_path: Path) -> list[Detection]:
        if not self.candidate_labels:
            raise DetectorError("candidate_labels cannot be empty for Grounding DINO")
        self._ensure_model()
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            prompt = ". ".join(self.candidate_labels).strip()
            if not prompt.endswith("."):
                prompt += "."
            inputs = self._processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            import torch

            with torch.no_grad():
                outputs = self._model(**inputs)
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(height, width)],
            )[0]

        boxes: list[BBox] = []
        scores: list[float] = []
        labels: list[str] = []
        image_area = float(width * height)
        raw_labels = results.get("text_labels", results["labels"])
        for box_tensor, score_tensor, raw_label in zip(results["boxes"], results["scores"], raw_labels):
            bbox = clip_bbox_xyxy(box_tensor.detach().cpu().tolist(), width, height)
            area_ratio = bbox_area(bbox) / image_area
            if area_ratio < self.min_box_area_ratio or area_ratio > self.max_box_area_ratio:
                continue
            if not self._is_object_like_box(bbox, width, height, image_area):
                continue
            canonical_label = self._canonicalize_label(str(raw_label))
            if canonical_label is None:
                continue
            boxes.append(bbox)
            scores.append(float(score_tensor.detach().cpu()))
            labels.append(canonical_label)

        if not boxes:
            return []

        keep_indices = non_max_suppression_indices(boxes, scores, self.nms_iou_threshold)[: self.max_detections]
        return [
            Detection(
                bbox_xyxy=boxes[idx],
                score=scores[idx],
                label=labels[idx],
                source="grounding_dino",
            )
            for idx in keep_indices
        ]


@dataclass(slots=True)
class MMDetNuImagesDetector:
    model_config: str
    checkpoint: str | None
    candidate_labels: list[str]
    device: str | None = None
    min_box_area_ratio: float = 0.001
    max_box_area_ratio: float = 0.75
    min_box_side: int = 12
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 8.0
    max_border_touch_area_ratio: float = 0.18
    max_top_border_height_ratio: float = 0.72
    max_top_border_area_ratio: float = 0.14
    max_side_border_height_ratio: float = 0.65
    max_side_border_area_ratio: float = 0.2
    nms_iou_threshold: float = 0.6
    max_detections: int = 64
    _model: object | None = field(init=False, default=None, repr=False)
    _inference_detector: object | None = field(init=False, default=None, repr=False)
    _candidate_label_aliases: list[tuple[str, str]] = field(init=False, default_factory=list, repr=False)
    _class_names: tuple[str, ...] = field(init=False, default=(), repr=False)

    def __post_init__(self) -> None:
        self.candidate_labels = dedupe_candidate_labels(self.candidate_labels)
        self._candidate_label_aliases = build_candidate_label_aliases(self.candidate_labels)

    def _ensure_model(self) -> None:
        if self._model is not None and self._inference_detector is not None:
            return
        try:
            import torch
            from mmengine import Config, ConfigDict
            from mmengine.model.utils import revert_sync_batchnorm
            from mmengine.registry import init_default_scope
            from mmengine.runner import load_checkpoint
            from mmdet.apis import inference_detector
            from mmdet.registry import MODELS
            from mmdet.utils import register_all_modules
        except ImportError as exc:
            raise DetectorError("mmdet_nuimages backend requires mmdet, mmengine, mmcv, and torch") from exc

        self.device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cfg = Config.fromfile(self.model_config)
        cfg, fallback_classes = self._build_compatible_config(cfg, ConfigDict)
        register_all_modules(init_default_scope=False)
        init_default_scope(cfg.get("default_scope", "mmdet"))
        model = MODELS.build(cfg.model)
        model = revert_sync_batchnorm(model)
        checkpoint_meta = load_checkpoint(model, self.checkpoint, map_location="cpu") if self.checkpoint else {}
        dataset_meta = self._extract_dataset_meta(checkpoint_meta, fallback_classes)
        if "palette" not in dataset_meta:
            dataset_meta["palette"] = "random"
        model.dataset_meta = dataset_meta
        model.cfg = cfg
        model.to(self.device)
        model.eval()
        self._model = model
        self._inference_detector = inference_detector
        dataset_meta = getattr(self._model, "dataset_meta", None) or getattr(self._model, "metainfo", None) or {}
        classes = dataset_meta.get("classes") if isinstance(dataset_meta, dict) else None
        if not classes:
            classes = getattr(self._model, "CLASSES", None)
        if classes:
            self._class_names = tuple(str(name) for name in classes)

    def _build_compatible_config(self, cfg: object, config_dict_type: type) -> tuple[object, tuple[str, ...]]:
        cfg.default_scope = "mmdet"
        if "pretrained" in cfg.model:
            cfg.model.pop("pretrained")
        if "backbone" in cfg.model and "init_cfg" in cfg.model.backbone:
            cfg.model.backbone.init_cfg = None
        if "data_preprocessor" not in cfg.model:
            cfg.model.data_preprocessor = dict(
                type="DetDataPreprocessor",
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
                pad_mask=True,
                pad_size_divisor=32,
            )

        fallback_classes: tuple[str, ...] = ()
        backend_args = None
        if "data" in cfg and "test" in cfg.data:
            test_dataset_cfg = deepcopy(cfg.data.test)
            if isinstance(test_dataset_cfg, dict):
                raw_classes = test_dataset_cfg.pop("classes", ())
                fallback_classes = tuple(str(name) for name in raw_classes)
                backend_args = test_dataset_cfg.get("backend_args", None)

        cfg.test_dataloader = config_dict_type(
            dataset=config_dict_type(
                pipeline=[
                    dict(type="LoadImageFromFile", backend_args=backend_args),
                    dict(type="Resize", scale=(1600, 900), keep_ratio=True),
                    dict(
                        type="PackDetInputs",
                        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
                    ),
                ]
            )
        )
        return cfg, fallback_classes

    def _extract_dataset_meta(self, checkpoint_payload: object, fallback_classes: tuple[str, ...]) -> dict[str, object]:
        checkpoint_meta = checkpoint_payload.get("meta", {}) if isinstance(checkpoint_payload, dict) else {}
        if "dataset_meta" in checkpoint_meta and isinstance(checkpoint_meta["dataset_meta"], dict):
            return {str(key).lower(): value for key, value in checkpoint_meta["dataset_meta"].items()}
        if "CLASSES" in checkpoint_meta:
            return {"classes": checkpoint_meta["CLASSES"]}
        return {"classes": fallback_classes}

    def _canonicalize_label(self, raw_label: str) -> str | None:
        return canonicalize_object_label(raw_label, self._candidate_label_aliases)

    def _is_object_like_box(self, bbox: BBox, image_width: int, image_height: int, image_area: float) -> bool:
        return is_object_like_box(
            bbox,
            image_width=image_width,
            image_height=image_height,
            image_area=image_area,
            min_box_side=self.min_box_side,
            min_aspect_ratio=self.min_aspect_ratio,
            max_aspect_ratio=self.max_aspect_ratio,
            max_border_touch_area_ratio=self.max_border_touch_area_ratio,
            max_top_border_height_ratio=self.max_top_border_height_ratio,
            max_top_border_area_ratio=self.max_top_border_area_ratio,
            max_side_border_height_ratio=self.max_side_border_height_ratio,
            max_side_border_area_ratio=self.max_side_border_area_ratio,
        )

    def detect(self, image_path: Path) -> list[Detection]:
        self._ensure_model()
        result = self._inference_detector(self._model, str(image_path))
        pred_instances = getattr(result, "pred_instances", None)
        if pred_instances is None or len(pred_instances) == 0:
            return []

        with Image.open(image_path) as image:
            width, height = image.size

        boxes: list[BBox] = []
        scores: list[float] = []
        labels: list[str] = []
        image_area = float(width * height)
        bbox_array = pred_instances.bboxes.detach().cpu().numpy()
        score_array = pred_instances.scores.detach().cpu().numpy()
        label_array = pred_instances.labels.detach().cpu().numpy()
        for raw_bbox, raw_score, label_idx in zip(bbox_array, score_array, label_array):
            bbox = clip_bbox_xyxy(raw_bbox.tolist(), width, height)
            area_ratio = bbox_area(bbox) / image_area
            if area_ratio < self.min_box_area_ratio or area_ratio > self.max_box_area_ratio:
                continue
            if not self._is_object_like_box(bbox, width, height, image_area):
                continue
            label_index = int(label_idx)
            raw_label = self._class_names[label_index] if 0 <= label_index < len(self._class_names) else str(label_index)
            canonical_label = self._canonicalize_label(raw_label)
            if canonical_label is None:
                continue
            boxes.append(bbox)
            scores.append(float(raw_score))
            labels.append(canonical_label)

        if not boxes:
            return []

        keep_indices = non_max_suppression_indices(boxes, scores, self.nms_iou_threshold)[: self.max_detections]
        return [
            Detection(
                bbox_xyxy=boxes[idx],
                score=scores[idx],
                label=labels[idx],
                source="mmdet_nuimages",
            )
            for idx in keep_indices
        ]


@dataclass(slots=True)
class HeuristicRegionDetector:
    min_box_area_ratio: float = 0.002
    max_box_area_ratio: float = 0.18
    min_box_side: int = 12
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 8.0
    nms_iou_threshold: float = 0.5
    max_detections: int = 64
    max_border_touch_area_ratio: float = 0.08
    max_upper_background_area_ratio: float = 0.1
    lower_paint_band_min_y_ratio: float = 0.55
    lower_paint_band_max_height_ratio: float = 0.12
    lower_paint_band_min_width_ratio: float = 0.08

    def _is_valid_box(self, bbox: BBox, image_width: int, image_height: int, image_area: float) -> bool:
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area_ratio = (width * height) / image_area
        aspect_ratio = width / max(height, 1)
        width_ratio = width / max(image_width, 1)
        height_ratio = height / max(image_height, 1)
        center_y_ratio = ((y1 + y2) / 2.0) / max(image_height, 1)
        touches_border = x1 <= 1 or y1 <= 1 or x2 >= image_width - 1 or y2 >= image_height - 1
        if width < self.min_box_side or height < self.min_box_side:
            return False
        if area_ratio < self.min_box_area_ratio or area_ratio > self.max_box_area_ratio:
            return False
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            return False
        # Large border-touching chunks are usually background regions such as building facades or sky.
        if touches_border and area_ratio > self.max_border_touch_area_ratio:
            return False
        # Large boxes in the upper field of view tend to be background instead of discrete objects.
        if center_y_ratio < 0.42 and area_ratio > self.max_upper_background_area_ratio:
            return False
        # Flat boxes near the road bottom are often painted patches / curb markings rather than object instances.
        if (
            y1 / max(image_height, 1) >= self.lower_paint_band_min_y_ratio
            and height_ratio <= self.lower_paint_band_max_height_ratio
            and width_ratio >= self.lower_paint_band_min_width_ratio
        ):
            return False
        return True

    def _collect_from_mask(
        self,
        mask: np.ndarray,
        image_width: int,
        image_height: int,
        image_area: float,
    ) -> tuple[list[BBox], list[float]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[BBox] = []
        scores: list[float] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            bbox = clip_bbox_xyxy((x, y, x + w, y + h), image_width, image_height)
            if not self._is_valid_box(bbox, image_width, image_height, image_area):
                continue
            contour_area = max(float(cv2.contourArea(contour)), 1.0)
            box_area = float(max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1))
            scores.append(contour_area / box_area)
            boxes.append(bbox)
        return boxes, scores

    def detect(self, image_path: Path) -> list[Detection]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise DetectorError(f"failed to read image for heuristic detection: {image_path}")
        image_height, image_width = image.shape[:2]
        image_area = float(image_width * image_height)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        kernel = np.ones((3, 3), np.uint8)

        all_boxes: list[BBox] = []
        all_scores: list[float] = []

        edge_mask = cv2.Canny(blurred, 60, 180)
        edge_mask = cv2.dilate(edge_mask, kernel, iterations=1)
        boxes, scores = self._collect_from_mask(edge_mask, image_width, image_height, image_area)
        all_boxes.extend(boxes)
        all_scores.extend(scores)

        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for mask in (otsu, cv2.bitwise_not(otsu)):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            boxes, scores = self._collect_from_mask(mask, image_width, image_height, image_area)
            all_boxes.extend(boxes)
            all_scores.extend(scores)

        if hasattr(cv2, "MSER_create"):
            mser = cv2.MSER_create()
            regions, _ = mser.detectRegions(gray)
            for region in regions:
                x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
                bbox = clip_bbox_xyxy((x, y, x + w, y + h), image_width, image_height)
                if not self._is_valid_box(bbox, image_width, image_height, image_area):
                    continue
                all_boxes.append(bbox)
                all_scores.append(0.5)

        if not all_boxes:
            return []

        keep_indices = non_max_suppression_indices(all_boxes, all_scores, self.nms_iou_threshold)
        keep_indices = keep_indices[: self.max_detections]
        return [
            Detection(
                bbox_xyxy=all_boxes[idx],
                score=float(all_scores[idx]),
                label="proposal",
                source="heuristic",
            )
            for idx in keep_indices
        ]


def build_detector(
    *,
    backend: str,
    candidate_labels: Iterable[str],
    detector_model: str | None = None,
    detector_checkpoint: str | None = None,
    min_box_area_ratio: float = 0.002,
    max_box_area_ratio: float = 0.6,
) -> GroundingDinoDetector | MMDetNuImagesDetector | HeuristicRegionDetector:
    normalized_backend = backend.strip().lower()
    if normalized_backend == "mmdet_nuimages":
        return MMDetNuImagesDetector(
            model_config=resolve_mmdet_nuimages_config_path(detector_model),
            checkpoint=detector_checkpoint,
            candidate_labels=[label for label in candidate_labels if label],
            min_box_area_ratio=min_box_area_ratio,
            max_box_area_ratio=max_box_area_ratio,
        )
    if normalized_backend == "grounding_dino":
        return GroundingDinoDetector(
            model_name_or_path=resolve_grounding_dino_model_path(detector_model),
            candidate_labels=[label for label in candidate_labels if label],
            min_box_area_ratio=min_box_area_ratio,
            max_box_area_ratio=max_box_area_ratio,
        )
    if normalized_backend == "heuristic":
        return HeuristicRegionDetector(
            min_box_area_ratio=min_box_area_ratio,
            max_box_area_ratio=max_box_area_ratio,
        )
    raise DetectorError(f"unsupported detector backend: {backend}")
