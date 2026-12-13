"""Stateless OpenAI-compatible SoCLaaS requests for the Section 5 sweep."""
import base64
from contextlib import contextmanager
from fractions import Fraction
import io
import os
import random

import av
from openai import OpenAI
from PIL import Image

from .qwen_vl import QwenVL

BASE_URL = "https://soclaas-api.comp.nus.edu.sg/v1"
MODELS = ("qwen4:35b", "deepseek-v4.1-flash")
FRAME_COUNT = 64
CONTEXT_SECONDS = 60
MAX_EDGE = 512
JPEG_QUALITY = 85
GENERATION = {"temperature": 0, "max_tokens": 2048}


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


def jpeg_url(image):
    image.thumbnail((MAX_EDGE, MAX_EDGE))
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
def connect(model):
    key = os.environ.get("SOCLAAS_API_KEY", "").strip()
    if not key:
        raise ValueError("Set SOCLAAS_API_KEY in the job environment")
    url = os.environ.get("SOCLAAS_BASE_URL", BASE_URL).rstrip("/")
    if url != BASE_URL:
        raise ValueError(f"Expected SOCLAAS_BASE_URL={BASE_URL}")
    with OpenAI(api_key=key, base_url=url, max_retries=0, timeout=300) as client:
        available = {item.id: item for item in client.models.list()}
        if model not in available:
            raise ValueError(f"{model} unavailable to this key. Check GET /v1/models.")
        metadata = getattr(available[model], "soclaas", None) or {}
        capabilities = metadata.get("capabilities", [])
        if capabilities and "chat" not in capabilities:
            raise ValueError(f"{model} does not advertise chat support")
        yield client


def complete(client, model, prompt, images):
    if len(images) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} images")
    content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    content.append({"type": "text", "text": prompt})
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}],
        **GENERATION,
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        reason = response.choices[0].finish_reason if response.choices else "no choices"
        raise RuntimeError(f"Incomplete model output ({reason}). Check model limits.")
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Empty model output. Check image support and reasoning limits.")
    return answer.strip()


def check_vision(client, model):
    """Exercise a full-size image list without sending any benchmark data."""
    colors = ["red", "green", "blue", "yellow", "black", "white"]
    first, last = random.sample(colors, 2)
    images = [jpeg_url(Image.new("RGB", (MAX_EDGE, 384), color))
              for color in [first] + ["gray"] * (FRAME_COUNT - 2) + [last]]
    prompt = ("Name the colors of the FIRST and LAST images in order. "
              "Return only two space-separated words from: " + ", ".join(colors))
    answer = complete(client, model, prompt, images)
    if answer.lower().strip(".").replace(",", " ").split() != [first, last]:
        raise RuntimeError(f"Image check inconclusive for {model}. Expected "
                           f"'{first} {last}', received {answer[:80]!r}.")
