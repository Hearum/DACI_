from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import requests
from PIL import Image


DEFAULT_SYSTEM_PROMPT = (
    "You are a professional visual grounding annotator writing data for a driving-scene dataset. "
    "The dataset style is usually a short spoken utterance from a passenger to a driver, "
    "or a casual in-car instruction, not a dry noun phrase. "
    "I will give you a target region in an image. "
    "Write one natural-sounding spoken English sentence that refers to the object inside that region "
    "so another annotator can identify it without seeing the box. "
    "The sentence must stay unique, spatially precise, and useful for visual grounding."
)
SKIP_NON_OBJECT_TOKEN = "SKIP_NON_OBJECT"


class VLMClientError(RuntimeError):
    """Raised when the VLM request fails or returns unusable content."""


class VLMQuotaExceededError(VLMClientError):
    """Raised when the remote API indicates quota or balance exhaustion."""


def pil_image_to_data_url(image: Image.Image, image_format: str = "JPEG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "jpeg" if image_format.upper() == "JPEG" else image_format.lower()
    return f"data:image/{mime};base64,{encoded}"


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return str(content)


def sanitize_generated_prompt(text: str) -> str:
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = cleaned.replace("```json", "").replace("```text", "").replace("```", "")
    cleaned = cleaned.replace("\n", " ").replace("\r", " ")
    cleaned = " ".join(cleaned.split())
    for prefix in ("Description:", "description:", "Prompt:", "prompt:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = cleaned.strip(" '\"`")
    return cleaned


def _extract_error_text(payload: Any) -> str:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            parts = [str(error.get(key, "")).strip() for key in ("message", "type", "code") if error.get(key)]
            if parts:
                return " | ".join(parts)
        parts = [str(payload.get(key, "")).strip() for key in ("message", "detail", "error") if payload.get(key)]
        if parts:
            return " | ".join(parts)
    if isinstance(payload, str):
        return payload.strip()
    return ""


def _looks_like_quota_exhausted(status_code: int, error_text: str) -> bool:
    lowered = error_text.lower()
    quota_markers = (
        "insufficient_quota",
        "quota exceeded",
        "quota",
        "out of credits",
        "credit balance",
        "insufficient balance",
        "balance",
        "billing",
        "exhausted",
        "额度",
        "余额",
        "用尽",
        "欠费",
    )
    return status_code >= 400 and any(marker in lowered for marker in quota_markers)


@dataclass(slots=True)
class QwenClient:
    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 60.0
    max_retries: int = 2
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.2
    max_tokens: int = 96

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("VLM_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_user_prompt(
        self,
        *,
        bbox_xyxy: list[int],
        qwen_box_xyxy_1000: list[int],
        qwen_box_yxxy_1000: list[int],
        preferred_box: list[int],
        preferred_box_name: str,
        detector_label: str,
    ) -> str:
        return (
            "The image already highlights the target region. "
            "Do not mention the rectangle, the box, any overlay color, or any coordinates.\n"
            f"Detector hint: {detector_label or 'unknown object'}.\n"
            f"Pixel box [xmin, ymin, xmax, ymax]: {bbox_xyxy}\n"
            f"Normalized box [x1, y1, x2, y2] on a 0-1000 scale: {qwen_box_xyxy_1000}\n"
            f"Normalized box [ymin, xmin, ymax, xmax] on a 0-1000 scale: {qwen_box_yxxy_1000}\n"
            f"Preferred box format for this run ({preferred_box_name}): {preferred_box}\n\n"
            f"If the highlighted region is not a single countable traffic-scene object or person "
            f"(for example it is mostly sky, road, lane paint, crosswalk paint, curb paint, sidewalk, building facade, trees, or a broad background area), "
            f"reply with exactly {SKIP_NON_OBJECT_TOKEN}.\n"
            "Write exactly one English sentence that uniquely refers to the highlighted object when it is a valid object.\n"
            "Requirements:\n"
            "- Match the source dataset style: a natural spoken driving instruction or a line of dialogue from a passenger to a driver.\n"
            "- Sound conversational and slightly colloquial when appropriate.\n"
            "- It is fine to use words like 'that', 'this', 'there', 'please', 'we', 'us', 'my', or similar in-car dialogue language.\n"
            "- Prefer command-like or situational utterances over a plain object caption.\n"
            "- Make the reference exclusive among similar objects.\n"
            "- Use spatial relations, appearance, motion, and nearby context when available.\n"
            "- Target 8 to 24 words.\n"
            "- No bullet list, no quotes, no prefatory text."
        )

    def generate_referring_expression(
        self,
        *,
        image: Image.Image,
        bbox_xyxy: list[int],
        qwen_box_xyxy_1000: list[int],
        qwen_box_yxxy_1000: list[int],
        preferred_box: list[int],
        preferred_box_name: str,
        detector_label: str,
    ) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": pil_image_to_data_url(image)}},
                        {
                            "type": "text",
                            "text": self._build_user_prompt(
                                bbox_xyxy=bbox_xyxy,
                                qwen_box_xyxy_1000=qwen_box_xyxy_1000,
                                qwen_box_yxxy_1000=qwen_box_yxxy_1000,
                                preferred_box=preferred_box,
                                preferred_box_name=preferred_box_name,
                                detector_label=detector_label,
                            ),
                        },
                    ],
                },
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(url, json=payload, headers=self._build_headers(), timeout=self.timeout)
                try:
                    data = response.json()
                except json.JSONDecodeError:
                    data = response.text
                error_text = _extract_error_text(data)
                if not response.ok:
                    if _looks_like_quota_exhausted(response.status_code, error_text):
                        raise VLMQuotaExceededError(
                            f"quota exhausted at {url}: {error_text or f'http {response.status_code}'}"
                        )
                    response.raise_for_status()
                message = data["choices"][0]["message"]["content"]
                text = sanitize_generated_prompt(_extract_message_text(message))
                if not text:
                    raise VLMClientError("empty prompt returned by VLM")
                return text
            except VLMQuotaExceededError:
                raise
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(1.5 * (attempt + 1))
        raise VLMClientError(f"failed to query VLM endpoint {url}: {last_error}") from last_error
