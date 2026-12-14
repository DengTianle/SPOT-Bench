"""Section 5 detection protocol. Each response slot gets an independent sweep."""
from dataclasses import dataclass
import math

from .config import TASK_TIME_CONFIG
from .judge import semantic_ok_detection
from .metrics import ensure_list, norm_text, timeliness_score_scalar
from .scorer import _gold_responses_for_detection


@dataclass(frozen=True)
class Slot:
    video: str
    turn: int
    response: int
    question: str
    gold: str
    center: float
    ticks: tuple[int, ...]


def timeliness(task, center, second):
    cfg = TASK_TIME_CONFIG[task]
    return timeliness_score_scalar(
        second, center - cfg["offset"], center + cfg["offset"],
        cfg["sigma_early"], cfg["sigma_late"],
    )


def detection_slots(task, video, turns, duration):
    """Use the released scorer's cutoff for the paper's nonzero support."""
    threshold = TASK_TIME_CONFIG[task]["timeliness_threshold"]
    for i, turn in enumerate(turns):
        centers = ensure_list(turn.get("response_time"))
        labels = _gold_responses_for_detection(
            task, turn, centers, ensure_list(turn.get("response"))
        )
        first = max(0, math.ceil(float(turn.get("ask_time") or 0)))
        for j, (time, gold) in enumerate(zip(centers, labels)):
            center = float(time)
            if not math.isfinite(center) or center < 0:
                raise ValueError(f"Invalid response time for {video} turn {i}")
            ticks = tuple(
                s for s in range(first, math.floor(duration) + 1)
                if timeliness(task, center, s) >= threshold
            )
            yield Slot(video, i, j, turn["question"], str(gold), center, ticks)


def first_match(task, slot, attempts):
    """Replay a possibly partial sweep. Never match another turn's prediction."""
    if len(attempts) > len(slot.ticks):
        raise ValueError("Too many attempts in checkpoint")
    for i, attempt in enumerate(attempts):
        if attempt["second"] != slot.ticks[i]:
            raise ValueError("Unexpected tick in checkpoint")
        word = norm_text(attempt["answer"])
        if word.isalpha() and semantic_ok_detection(task, word, slot.gold):
            return timeliness(task, slot.center, slot.ticks[i])
    return 0.0
