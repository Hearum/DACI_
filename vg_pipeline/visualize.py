from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .coordinates import BBox, clip_bbox_xyxy


PREVIEW_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (0, 153, 255),
    (0, 180, 90),
    (255, 153, 0),
    (180, 0, 255),
)


def highlight_target_box(image: Image.Image, bbox_xyxy: BBox) -> Image.Image:
    canvas = image.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x1, y1, x2, y2 = bbox_xyxy
    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=4)
    draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, 36))
    return Image.alpha_composite(canvas, overlay).convert("RGB")


def render_annotation_preview(image: Image.Image, bbox_xyxy: BBox, text: str) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    _draw_labeled_box(draw, canvas, bbox_xyxy, text, color=(255, 0, 0), text_wrap_width=40, label_offset=0, font=font)
    return canvas


def save_annotation_preview(image_path: Path, bbox_xyxy: BBox, text: str, output_path: Path) -> None:
    with Image.open(image_path) as image:
        bbox_xyxy = clip_bbox_xyxy(bbox_xyxy, image.width, image.height)
        preview = render_annotation_preview(image, bbox_xyxy, text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)


def render_multi_annotation_preview(image: Image.Image, annotations: Sequence[tuple[BBox, str]]) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, (bbox_xyxy, text) in enumerate(annotations):
        color = PREVIEW_COLORS[index % len(PREVIEW_COLORS)]
        _draw_labeled_box(
            draw,
            canvas,
            bbox_xyxy,
            text,
            color=color,
            text_wrap_width=28,
            label_offset=index * 8,
            font=font,
        )
    return canvas


def save_multi_annotation_preview(
    image_path: Path,
    annotations: Sequence[tuple[BBox, str]],
    output_path: Path,
) -> None:
    with Image.open(image_path) as image:
        normalized = [(clip_bbox_xyxy(bbox_xyxy, image.width, image.height), text) for bbox_xyxy, text in annotations]
        preview = render_multi_annotation_preview(image, normalized)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)


def _draw_labeled_box(
    draw: ImageDraw.ImageDraw,
    canvas: Image.Image,
    bbox_xyxy: BBox,
    text: str,
    *,
    color: tuple[int, int, int],
    text_wrap_width: int,
    label_offset: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

    wrapped = "\n".join(textwrap.wrap(text, width=text_wrap_width)) or text
    text_bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=2)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    box_x = max(0, min(x1, canvas.width - text_w - 8))
    box_y = y1 - text_h - 8 - label_offset
    if box_y < 0:
        box_y = min(canvas.height - text_h - 4, y2 + 4 + label_offset)

    draw.rectangle([box_x, box_y, box_x + text_w + 8, box_y + text_h + 8], fill=color)
    draw.multiline_text((box_x + 4, box_y + 4), wrapped, font=font, fill=(255, 255, 255), spacing=2)
