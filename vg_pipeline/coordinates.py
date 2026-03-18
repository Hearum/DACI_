from __future__ import annotations

from typing import Iterable


BBox = tuple[int, int, int, int]


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))


def clip_bbox_xyxy(bbox: Iterable[float | int], width: int, height: int) -> BBox:
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: width={width}, height={height}")
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = _clamp(x1, 0, width - 1)
    y1 = _clamp(y1, 0, height - 1)
    x2 = _clamp(x2, x1 + 1, width)
    y2 = _clamp(y2, y1 + 1, height)
    return x1, y1, x2, y2


def xyxy_to_xywh(bbox: BBox) -> list[int]:
    x1, y1, x2, y2 = bbox
    return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]


def xywh_to_xyxy(bbox: Iterable[float | int]) -> BBox:
    x, y, w, h = [int(round(v)) for v in bbox]
    return x, y, x + max(1, w), y + max(1, h)


def bbox_area(bbox: BBox) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def scale_coord_to_1000(value: int, size: int) -> int:
    if size <= 0:
        raise ValueError(f"invalid size for normalization: {size}")
    clipped = max(0.0, min(float(value), float(size)))
    return int(round((clipped / float(size)) * 1000.0))


def bbox_xyxy_to_qwen_xyxy_1000(bbox: BBox, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    return [
        scale_coord_to_1000(x1, width),
        scale_coord_to_1000(y1, height),
        scale_coord_to_1000(x2, width),
        scale_coord_to_1000(y2, height),
    ]


def bbox_xyxy_to_qwen_yxxy_1000(bbox: BBox, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox_xyxy_to_qwen_xyxy_1000(bbox, width, height)
    return [y1, x1, y2, x2]


def box_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    union = bbox_area(box_a) + bbox_area(box_b) - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def non_max_suppression_indices(
    boxes: list[BBox],
    scores: list[float],
    iou_threshold: float,
) -> list[int]:
    order = sorted(range(len(boxes)), key=lambda idx: scores[idx], reverse=True)
    keep: list[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        remaining: list[int] = []
        for candidate in order:
            if box_iou(boxes[current], boxes[candidate]) <= iou_threshold:
                remaining.append(candidate)
        order = remaining
    return keep
