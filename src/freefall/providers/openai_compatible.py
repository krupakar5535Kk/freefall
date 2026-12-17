"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""

from __future__ import annotations

import base64
import io
from typing import AsyncIterator, Sequence
from urllib.parse import urlsplit

from ..commands import model_box_format, model_space
from ..config import _is_loopback
from ..redact import redact_provider_text
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

OLLAMA_PORT = 11434
OLLAMA_IMAGE_MAX_EDGE = 960
OLLAMA_IMAGE_QUALITY = 85
# Thinking off on Ollama. /v1/chat/completions reads `reasoning_effort`
# ("none" turns thinking off; GPT-OSS maps it to "low"); the native /api/chat
# reads `think`. Ollama ignores fields it does not know, so both are sent and
# whichever this Ollama version reads takes effect.
OLLAMA_THINK_OFF = {"reasoning_effort": "none", "think": False}


def _frame_data_url(frame: Frame, *, max_edge: int | None = None, jpeg_quality: int = 70) -> str:
    """Return a JPEG data URL, downscaling/re-encoding when configured (local Ollama)."""
    if max_edge is None or not frame.jpeg:
        return frame.data_url()
    try:
        from PIL import Image, UnidentifiedImageError

        from ..capture.gate import downscale, encode_jpeg

        with Image.open(io.BytesIO(frame.jpeg)) as img:
            img.load()
            resized = downscale(img, max_edge)
            jpeg = encode_jpeg(resized, quality=jpeg_quality)
        return f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"
    except (OSError, UnidentifiedImageError, ValueError):
        return frame.data_url()


def build_payload(
    model: str,
    messages: list[Message],
    images: Sequence[Frame],
    max_tokens: int,
    *,
    image_max_edge: int | None = None,
    image_jpeg_quality: int = 70,
) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [
            {
                "type": "image_url",
                "image_url": {
                    "url": _frame_data_url(f, max_edge=image_max_edge, jpeg_quality=image_jpeg_quality),
                },
            }
            for f in images
        ]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream_options": {"include_usage": True},
    }


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        vendor: str | None = None,
        think_off: bool = False,
        reasoning_effort: str = "",
        read_timeout: float | None = None,
        box_format: str = "xywh",
        compact_guide: bool = False,
        image_max_edge: int | None = None,
        image_jpeg_quality: int = 70,
    ):
        if vendor:
            self.vendor = vendor
        # Ollama thinking models spend seconds thinking before the first
        # command line; off unless config keeps it on (is_ollama, create).
        self.think_off = think_off
        # Config reasoning_effort, only from create() below: the OpenRouter,
        # DeepSeek and Vercel subclasses build their own and never send it.
        self.reasoning_effort = reasoning_effort.strip()
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.read_timeout = read_timeout
        self.timing = StreamTiming()
        self.coordinate_space = model_space(model)
        self.box_format = box_format
        self.compact_guide = compact_guide
        self.image_max_edge = image_max_edge
        self.image_jpeg_quality = image_jpeg_quality

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = build_payload(
            self.model,
            messages,
            images,
            max_tokens,
            image_max_edge=self.image_max_edge,
            image_jpeg_quality=self.image_jpeg_quality,
        )
        if self.think_off:
            p.update(OLLAMA_THINK_OFF)
        elif self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        self.timing = StreamTiming()
        async for ev in sse_json(
            f"{self.base_url}/chat/completions",
            headers=self.headers(),
            payload=self.payload(messages, images, max_tokens),
            timing=self.timing,
            base_url=self.base_url,
            timeout=self.read_timeout,
        ):
            if "error" in ev:
                err = ev["error"]
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
                raise ProviderError(f"{self.vendor} error: {redact_provider_text(msg)[:200]}")
            for choice in ev.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    self.timing.mark_token()
                    yield text
            usage = ev.get("usage")
            if usage:
                self.timing.input_tokens = usage.get("prompt_tokens")
                self.timing.output_tokens = usage.get("completion_tokens")
        self.timing.mark_done()


def is_ollama(vendor: str, base_url: str) -> bool:
    """The `ollama:` spec, or any compatible spec at Ollama's port on this Mac."""
    if vendor == "ollama":
        return True
    try:
        parts = urlsplit(base_url)
        return parts.port == OLLAMA_PORT and _is_loopback(parts.hostname)
    except ValueError:
        return False


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    base_url = config.base_url(vendor)
    ollama = is_ollama(vendor, base_url)
    try:
        loopback_compat = vendor in ("lmstudio", "vllm") and _is_loopback(urlsplit(base_url).hostname)
    except ValueError:
        loopback_compat = False
    is_local = ollama or loopback_compat
    think_off = ollama and not config.ollama_think(model)
    read_timeout = None
    if is_local:
        deadline = config.deadline_for(f"{vendor}:{model}")
        read_timeout = min(float(config.local_timeout_s), float(deadline)) if deadline > 0 else float(config.local_timeout_s)
    return OpenAICompatibleProvider(
        model,
        config.api_key(key_vendor),
        base_url,
        vendor=vendor,
        think_off=think_off,
        reasoning_effort=config.reasoning_effort,
        read_timeout=read_timeout,
        box_format=model_box_format(model) if is_local else "xywh",
        compact_guide=is_local,
        image_max_edge=OLLAMA_IMAGE_MAX_EDGE if ollama else None,
        image_jpeg_quality=OLLAMA_IMAGE_QUALITY if ollama else 70,
    )
