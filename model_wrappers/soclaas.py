"""Stateless OpenAI-compatible SoCLaaS requests for the Section 5 sweep."""
import base64
from contextlib import contextmanager
from fractions import Fraction
import io
from math import isqrt
import os
import random
import re

import av
from openai import OpenAI
from PIL import Image

from .qwen_vl import QwenVL

BASE_URL = "https://soclaas-api.comp.nus.edu.sg/v1"
FRAME_COUNT = 64
IMAGE_COUNTS = (1, 4, 16, 64)
CONTEXT_SECONDS = 60
MAX_EDGE = 512
JPEG_QUALITY = 85
REASONING_MODELS = {"deepseek-v4.1-flash", "glm-5.3-flash"}


def token_counts(response):
    """Keep absent provider metrics distinct from zero, including cache misses."""
    usage = response.usage
    prompt = getattr(usage, "prompt_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "cached_tokens": getattr(prompt, "cached_tokens", getattr(usage, "prompt_cache_hit_tokens", None)),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(completion, "reasoning_tokens", getattr(usage, "reasoning_tokens", None)),
    }


class OutputLengthError(RuntimeError):
    """A truncated response is never a valid benchmark answer."""

    def __init__(self, response, max_tokens):
        self.counts = {"max_tokens": max_tokens, **token_counts(response)}
        info = ", ".join(f"{k}={v}" for k, v in self.counts.items() if v is not None)
        super().__init__(f"Incomplete model output (length). {info}.")


def detection_prompt(task, question):
    # Only annotation text is visible to the model. A dual-boundary ABD
    # question must have the same prompt for both of its response slots.
    clean = QwenVL._strip_trailing_respond_sentence(question)
    if task == "ABD":
        return QwenVL._abd_prompt([question], clean)
    return QwenVL.PNR_PROMPT.format(question=clean)


def sample_times(second):
    start = max(0, second - CONTEXT_SECONDS)
    return [start + Fraction(i * (second - start), FRAME_COUNT - 1)
            for i in range(FRAME_COUNT)]


def jpeg_url(image, max_edge=MAX_EDGE):
    image.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def video_duration(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is None:
            raise ValueError(f"Missing MP4 video duration: {path}")
        return stream.duration * stream.time_base


def frame_windows(path, ticks):
    """Decode the union of nearby windows once, using presentation timestamps.

    At each target use the latest frame at or before it, even for variable FPS.
    Only return the 64 images for a given tick to its request.
    """
    windows = {tick: sample_times(tick) for tick in ticks}
    targets = sorted({t for times in windows.values() for t in times}, reverse=True)
    images = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        container.seek(origin + int(targets[-1] / stream.time_base), stream=stream)
        previous = None
        for frame in container.decode(stream):
            at = (frame.pts - origin) * stream.time_base
            if targets[-1] < at:
                if previous is None:
                    raise ValueError(f"No causal frame for {path} at {targets[-1]}s")
                url = jpeg_url(previous.to_image())
                while targets and targets[-1] < at:
                    images[targets.pop()] = url
                if not targets:
                    break
            previous = frame
        if targets:
            if previous is None:
                raise ValueError(f"No video frames decoded from {path}")
            # A tick at the exact clip end uses the last displayed frame.
            url = jpeg_url(previous.to_image())
            images.update(dict.fromkeys(targets, url))
    return {tick: [images[t] for t in times] for tick, times in windows.items()}


@contextmanager
def connect(model=None, *, timeout=330):
    key = os.environ.get("SOCLAAS_API_KEY", "").strip()
    if not key:
        raise ValueError("Set SOCLAAS_API_KEY in the job environment")
    url = os.environ.get("SOCLAAS_BASE_URL", BASE_URL).rstrip("/")
    if url != BASE_URL:
        raise ValueError(f"Expected SOCLAAS_BASE_URL={BASE_URL}")
    with OpenAI(api_key=key, base_url=url, max_retries=0, timeout=timeout) as client:
        if model:
            available = catalogue(client)
            if model not in available:
                raise ValueError(f"{model} unavailable to this key. Check --list-models.")
            if available[model] and "chat" not in available[model]:
                raise ValueError(f"{model} does not advertise chat support")
        yield client


def catalogue(client):
    return {item.id: (getattr(item, "soclaas", None) or {}).get("capabilities") or []
            for item in client.models.list()}


def error_detail(exc, *, synthetic=False):
    """Show diagnostic fields, never dump a request, response body or headers."""
    status = getattr(exc, "status_code", None)
    status_text = f"HTTP {status}" if status is not None else "no HTTP response"
    parts = [f"SoCLaaS {type(exc).__name__} ({status_text})"]
    body = exc.body
    if isinstance(body, dict):
        body = body.get("error", body)
    if isinstance(body, dict):
        for field in ("code", "type", "param"):
            value = body.get(field)
            if value is not None and re.fullmatch(r"[\w.\[\]-]{1,80}", str(value)):
                parts.append(f"{field}={value}")
        body = body.get("message") or body.get("detail")
    if synthetic:
        if isinstance(body, list):
            body = " ".join(str(item.get("msg", "")) for item in body[:3] if isinstance(item, dict))
        if isinstance(body, str) and body.strip():
            parts.append(" ".join(body.split()))
    request_id = getattr(exc, "request_id", None)
    if request_id:
        parts.append(f"request_id={request_id}")
    text = " | ".join(parts)
    key = os.environ.get("SOCLAAS_API_KEY", "").strip()
    if key:
        text = text.replace(key, "[key]")
    text = re.sub(r"(?i)(bearer\s+|clsk_|sk-)[^\s,\x22']+", "[key]", text)
    text = re.sub(r"(?i)data:image/[^\s\x22']*|[A-Za-z0-9+/=]{80,}", "[image]", text)
    return text[:800]


def _chat(client, model, prompt, images, generation):
    content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    content.append({"type": "text", "text": prompt})
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content if images else prompt}],
        **generation,
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        reason = response.choices[0].finish_reason if response.choices else "no choices"
        if reason == "length":
            raise OutputLengthError(response, generation["max_tokens"])
        raise RuntimeError(f"Incomplete model output ({reason}). Check model limits.")
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Empty model output. Check image support and reasoning limits.")
    return response


def _grids(images, count):
    """Group consecutive JPEGs into square grids with a 1024 px long edge cap."""
    side = isqrt(FRAME_COUNT // count)
    cells = side ** 2
    for start in range(0, FRAME_COUNT, cells):
        for i, url in enumerate(images[start:start + cells]):
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as tile:
                tile.thumbnail((1024 // side, 1024 // side))
                if i == 0:
                    w, h = tile.size
                    sheet = Image.new("RGB", (w * side, h * side))
                sheet.paste(tile, ((i % side) * w, (i // side) * h))
        yield jpeg_url(sheet, max_edge=1024)


def complete(client, model, prompt, images, image_count, generation, *, save_reasoning=False):
    if len(images) != FRAME_COUNT or image_count not in IMAGE_COUNTS:
        raise ValueError(f"Expected {FRAME_COUNT} frames and a supported image count")
    if image_count != FRAME_COUNT:
        side = isqrt(FRAME_COUNT // image_count)
        images = list(_grids(images, image_count))
        prompt = (f"The 64 frames are in {image_count} chronological image grid(s). "
                  f"Read each {side} by {side} grid left to right, top to bottom. "
                  "The latest frame is at bottom right of the final grid.\n" + prompt)
    response = _chat(client, model, prompt, images, generation)
    message = response.choices[0].message
    result = {"answer": message.content.strip(), **token_counts(response),
              "request_id": getattr(response, "_request_id", None)}
    # Only the optional text field explicitly returned by the provider.
    # Unlike the final answer, this field is never used for scoring.
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str):
        result["reasoning_chars"] = len(reasoning)
        if save_reasoning:
            result["reasoning_content"] = reasoning
    return result


def check_vision(client, model, image_count, generation, *, diagnose=False):
    """Exercise a full-size image list without sending any benchmark data."""
    colors = ["red", "green", "blue", "yellow", "black", "white"]
    if diagnose:
        print("Testing text-only chat...", flush=True)
        _chat(client, model, "Reply with the word OK.", [], generation)
        print("Text accepted. Testing a single image...", flush=True)
        color = random.choice(colors)
        url = jpeg_url(Image.new("RGB", (MAX_EDGE, 384), color))
        response = _chat(client, model, "Name the solid color in one word.", [url], generation)
        answer = response.choices[0].message.content.strip()
        if answer.lower().strip(".") != color:
            raise RuntimeError(f"Single-image check inconclusive. Expected {color}, got {answer[:80]!r}.")
        print(f"Single image passed. Testing 64 frames in {image_count} image(s)...", flush=True)
    first, last = random.sample(colors, 2)
    images = [jpeg_url(Image.new("RGB", (MAX_EDGE, 384), color))
              for color in [first] + ["gray"] * (FRAME_COUNT - 2) + [last]]
    prompt = ("Name the colors of the FIRST and LAST frames in order. "
              "Return only two space-separated words from: " + ", ".join(colors))
    result = complete(client, model, prompt, images, image_count, generation)
    print("Reported tokens:", {k: v for k, v in result.items() if k.endswith("_tokens")})
    answer = result["answer"]
    if answer.lower().strip(".").replace(",", " ").split() != [first, last]:
        raise RuntimeError(f"Image check inconclusive for {model}. Expected "
                           f"'{first} {last}', received {answer[:80]!r}.")
