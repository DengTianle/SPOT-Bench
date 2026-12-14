"""Causal frame sampling and Qwen detection prompts from the SoCLaaS Section 5 run."""
from fractions import Fraction
import io
import random

from PIL import Image

from .qwen_vl import QwenVL

FRAME_COUNT = 64
CONTEXT_SECONDS = 60
MAX_EDGE = 512
GRID_EDGE = 1024
JPEG_QUALITY = 85
# Images per request -> (rows, columns). Every layout contains all 64 frames.
GRID_SHAPES = {1: (8, 8), 2: (4, 8), 4: (4, 4), 8: (2, 4),
               16: (2, 2), 32: (1, 2), 64: (1, 1)}


def detection_prompt(task, question):
    # Both boundaries of a dual-response ABD turn must get the same prompt.
    clean = QwenVL._strip_trailing_respond_sentence(question)
    if task == "ABD":
        return QwenVL._abd_prompt([question], clean)
    return QwenVL.PNR_PROMPT.format(question=clean)


def sample_times(second):
    start = max(0, second - CONTEXT_SECONDS)
    return [start + Fraction(i * (second - start), FRAME_COUNT - 1)
            for i in range(FRAME_COUNT)]


def jpeg(image, max_edge=MAX_EDGE):
    image.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def video_duration(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is None:
            raise ValueError(f"Missing MP4 video duration: {path}")
        return stream.duration * stream.time_base


def frame_windows(path, ticks):
    """Decode overlapping windows once, taking the latest frame at or before each target."""
    import av

    windows = {tick: sample_times(tick) for tick in ticks}
    targets = sorted({t for times in windows.values() for t in times}, reverse=True)
    if not targets:
        return {}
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
                image = jpeg(previous.to_image())
                while targets and targets[-1] < at:
                    images[targets.pop()] = image
                if not targets:
                    break
            previous = frame
        if targets:
            if previous is None:
                raise ValueError(f"No video frames decoded from {path}")
            # At the exact clip end, use the last displayed frame.
            images.update(dict.fromkeys(targets, jpeg(previous.to_image())))
    return {tick: [images[t] for t in times] for tick, times in windows.items()}


def pack_images(prompt, frames, count):
    """Keep the reference JPEG pipeline, including its second encode for grids."""
    if len(frames) != FRAME_COUNT or count not in GRID_SHAPES:
        raise ValueError(f"Expected {FRAME_COUNT} frames and a supported image count")
    if count == FRAME_COUNT:
        return prompt, frames
    rows, cols = GRID_SHAPES[count]
    cells = rows * cols
    images = []
    for start in range(0, FRAME_COUNT, cells):
        for i, frame in enumerate(frames[start:start + cells]):
            with Image.open(io.BytesIO(frame)) as tile:
                tile.thumbnail((GRID_EDGE // cols, GRID_EDGE // rows))
                if i == 0:
                    w, h = tile.size
                    sheet = Image.new("RGB", (w * cols, h * rows))
                sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
        images.append(jpeg(sheet, max_edge=GRID_EDGE))
    shape = f"{rows} by {cols}" if rows == cols else f"{rows}-row by {cols}-column"
    prompt = (f"The 64 frames are in {count} chronological image grid(s). "
              f"Read each {shape} grid left to right, top to bottom. "
              "The latest frame is at bottom right of the final grid.\n" + prompt)
    return prompt, images


def check_vision(cli, count):
    """Exercise the selected packing and image order without any benchmark data."""
    colors = ["red", "green", "blue", "yellow", "black", "white"]
    first, last = random.sample(colors, 2)
    frames = [jpeg(Image.new("RGB", (MAX_EDGE, 384), color))
              for color in [first] + ["gray"] * (FRAME_COUNT - 2) + [last]]
    prompt = ("Name the colors of the FIRST and LAST frames in order. "
              "Return only two space-separated words from: " + ", ".join(colors))
    answer, usage = cli.complete(*pack_images(prompt, frames, count))
    if answer.lower().strip(".").replace(",", " ").split() != [first, last]:
        raise RuntimeError(f"Image check inconclusive. Expected '{first} {last}', got {answer[:80]!r}.")
    print(f"64-frame check passed ({count} images). Usage: {usage}")
