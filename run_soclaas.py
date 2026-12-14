"""Run one SPOT-Bench Section 5 detection experiment. Offline by default."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

from openai import APIConnectionError, APIError

from evals.config import TASK_TIME_CONFIG
from evals.first_match import detection_slots, first_match
from model_wrappers.soclaas import (
    BASE_URL, CONTEXT_SECONDS, FRAME_COUNT, IMAGE_COUNTS, JPEG_QUALITY, MAX_EDGE,
    OutputLengthError, REASONING_MODELS,
    catalogue, check_vision, complete, connect, detection_prompt, error_detail, frame_windows,
    video_duration,
)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def video_path(data, video):
    return data / "videos" / (video.removesuffix(".mp4") + ".mp4")


def generation_options(args):
    options = {"temperature": 0, "max_tokens": args.max_tokens}
    if args.reasoning_effort:
        options["reasoning_effort"] = args.reasoning_effort
    return options


def plan(args):
    data = json.loads((args.data / f"{args.task.lower()}.json").read_text())
    ids = sorted(data)
    if not args.all:
        if not 1 <= args.n <= len(ids):
            raise ValueError(f"--n must be between 1 and {len(ids)}")
        random.Random(args.seed).shuffle(ids)
        ids = ids[:args.n]

    slots = []
    for video in ids:
        path = video_path(args.data, video)
        duration = video_duration(path)
        slots.extend(detection_slots(args.task, video, data[video]["turns"], duration))
    if not slots:
        raise ValueError("No response slots found in the selected annotations")
    digest = hashlib.sha256(json.dumps([asdict(s) for s in slots], sort_keys=True).encode())
    settings = {
        "protocol": "section5-first-match-v1", "task": args.task, "model": args.model,
        "base_url": BASE_URL, "videos": ids, "seed": args.seed, "slots_sha256": digest.hexdigest(),
        "timing": TASK_TIME_CONFIG[args.task], "context_seconds": CONTEXT_SECONDS,
        "frames": FRAME_COUNT, "max_edge": MAX_EDGE, "occupancy_k": 1,
        "jpeg_quality": JPEG_QUALITY, "generation": generation_options(args),
    }
    if args.images_per_request != FRAME_COUNT:
        settings.update(protocol="section5-grid-v1", images_per_request=args.images_per_request)
    decisions = sum(len(s.ticks) for s in slots)
    print(f"{args.model} {args.task}: {len(ids)} videos, {len(slots)} slots, "
          f"at most {decisions} decisions, "
          f"{decisions * (1 + bool(args.retry_max_tokens) + args.transient_retries)} chat calls including retries",
          flush=True)
    if len(ids) <= 10:
        print("Videos:", *ids)
    empty = sum(not s.ticks for s in slots)
    if empty:
        print(f"Warning: {empty} slots without eligible ticks count as misses.")
    return slots, settings


def request_answer(client, args, prompt, images, remaining, record, checkpoint, second):
    """Every attempt consumes one call. Only a complete answer advances the sweep."""
    limit = args.max_tokens
    transient_retries = 0
    started = time.monotonic()
    for used in range(1, remaining + 1):
        generation = dict(generation_options(args), max_tokens=limit)
        before = time.monotonic()
        event = {"second": second, "max_tokens": limit,
                 "started_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        try:
            result = complete(client, args.model, prompt, images, args.images_per_request,
                              generation, save_reasoning=args.save_reasoning)
        except OutputLengthError as exc:
            event.update(exc.counts, request_s=round(time.monotonic() - before, 4))
            record.setdefault("truncations", []).append(event)
            write_json(checkpoint, record)
            if limit >= args.retry_max_tokens or used == remaining:
                hint = ("Reached --max-calls." if used == remaining
                        else "Check the context limit or increase --max-tokens.")
                raise RuntimeError(f"{exc} {hint} Continue with --live --resume.") from None
            limit = args.retry_max_tokens
            print(f"{exc} Retrying {second}s with max_tokens={limit}.", file=sys.stderr, flush=True)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            event.update(error=type(exc).__name__, http_status=status,
                         request_id=getattr(exc, "request_id", None),
                         request_s=round(time.monotonic() - before, 4))
            record.setdefault("api_errors", []).append(event)
            write_json(checkpoint, record)
            transient = isinstance(exc, APIConnectionError) or status in (408, 500, 502, 503, 504)
            if not transient or transient_retries >= args.transient_retries or used == remaining:
                raise
            delay = min(60, 5 * 2 ** transient_retries)
            transient_retries += 1
            print(f"{error_detail(exc)}. Retrying {second}s after {delay}s.", file=sys.stderr, flush=True)
            time.sleep(delay)
        else:
            end = time.monotonic()
            event.update(result, request_s=round(end - before, 4), latency_s=round(end - started, 4))
            return event, used


def run(args):
    if args.list_models:
        with connect() as client:
            for name, capabilities in sorted(catalogue(client).items()):
                print(name, ", ".join(capabilities) or "unspecified", sep="\t")
        return
    print(f"{FRAME_COUNT} frames in {args.images_per_request} images, "
          f"max_tokens={args.max_tokens}, reasoning_effort={args.reasoning_effort or 'provider default'}, "
          f"timeout={args.timeout}s", flush=True)
    if args.check or args.diagnose:
        with connect(args.model, timeout=args.timeout) as client:
            check_vision(client, args.model, args.images_per_request, generation_options(args),
                         diagnose=args.diagnose)
        print(f"{args.model}: 64-frame check passed ({args.images_per_request} images)")
        return
    slots, settings = plan(args)
    if not args.live:
        return

    config = args.out / "settings.json"
    initial_limit = args.max_tokens
    if args.resume:
        original = json.loads(config.read_text())
        initial_limit = original["generation"]["max_tokens"]
        # Preserve the original settings file. Older attempts inherit its token cap.
        original["generation"]["max_tokens"] = args.max_tokens
        if original != settings:
            raise ValueError("Run settings or annotations changed. Use a new --out.")
        if initial_limit != args.max_tokens:
            print(f"Resume: initial max_tokens={initial_limit}, new requests use {args.max_tokens}.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(config, settings)

    calls = 0
    scores = []
    total_attempts = 0
    total_truncations = 0
    total_api_errors = 0
    token_limits = set()
    with connect(args.model, timeout=args.timeout) as client:
        for index, slot in enumerate(slots):
            checkpoint = args.out / f"slot_{index:06d}.json"
            record = (json.loads(checkpoint.read_text()) if checkpoint.exists()
                      else {**asdict(slot), "attempts": [], "score": 0.0})
            attempts = record["attempts"]
            score = first_match(args.task, slot, attempts)
            pending = () if score else slot.ticks[len(attempts):]
            budgeted = pending[:args.max_calls - calls]
            if budgeted:
                path = video_path(args.data, slot.video)
                windows = frame_windows(path, budgeted)
                prompt = detection_prompt(args.task, slot.question)
                for second in budgeted:
                    if calls >= args.max_calls:
                        break

                    attempt, used = request_answer(
                        client, args, prompt, windows[second], args.max_calls - calls,
                        record, checkpoint, second,
                    )
                    calls += used
                    attempts.append(attempt)
                    score = first_match(args.task, slot, attempts)
                    record["score"] = score
                    write_json(checkpoint, record)
                    if score:
                        break
                print(f"Slot {index + 1}/{len(slots)}  T@1={score:.3f}  "
                      f"calls this job={calls}", flush=True)
            elif not slot.ticks:
                write_json(checkpoint, record)
            if not score and len(attempts) < len(slot.ticks):
                raise RuntimeError("Reached --max-calls. Continue with --live --resume.")
            scores.append(score)
            total_attempts += len(attempts)
            total_api_errors += len(record.get("api_errors", []))
            total_truncations += len(record.get("truncations", []))
            token_limits.update(a.get("max_tokens", initial_limit) for a in attempts)

    result = {
        "task": args.task, "model": args.model, "videos": len(settings["videos"]),
        "protocol": settings["protocol"], "images_per_request": args.images_per_request,
        "slots": len(scores), "matched": sum(s > 0 for s in scores),
        "api_errors": total_api_errors, "reasoning_effort": args.reasoning_effort,
        "truncated_calls": total_truncations, "answer_token_limits": sorted(token_limits),
        "completed_calls": total_attempts, "t_score_at_1_pct": 100 * sum(scores) / len(scores),
    }
    write_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("SOCLAAS_MODEL"),
                        help="exact SoCLaaS model ID (defaults to SOCLAAS_MODEL)")
    parser.add_argument("--images-per-request", type=int, choices=IMAGE_COUNTS,
                        help="default 4 grids for qwen4:35b, otherwise 64 separate images")
    parser.add_argument("--max-tokens", type=int, help="output token cap, including reasoning")
    parser.add_argument("--retry-max-tokens", type=int, help="one larger live length retry, 0 disables")
    parser.add_argument("--reasoning-effort", choices=["none", "low", "high", "max"],
                        help="optional provider setting, must match when resuming")
    parser.add_argument("--timeout", type=int, default=330, help="SDK timeout in seconds (default 330)")
    parser.add_argument("--transient-retries", type=int, default=0,
                        help="extra live retries per tick on connection errors and temporary 5xx (default 0)")
    parser.add_argument("--save-reasoning", action="store_true",
                        help="save provider-returned reasoning_content with successful answers")
    parser.add_argument("--task", type=str.upper, choices=["ABD", "PNR"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--n", type=int, default=1, help="number of videos (default 1)")
    subset.add_argument("--all", action="store_true", help="use the entire task split")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true", help="show available IDs and capabilities")
    mode.add_argument("--diagnose", action="store_true", help="test text, one image, then 64 frames")
    mode.add_argument("--check", action="store_true", help="send one synthetic 64-image test")
    mode.add_argument("--live", action="store_true", help="send benchmark frames to SoCLaaS")
    parser.add_argument("--max-calls", type=int, default=50, help="chat call cap per job (default 50)")
    parser.add_argument("--out", type=Path, help="dedicated result directory for --live")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.list_models and (not args.model or not args.model.strip()):
        parser.error("Choose --model or set SOCLAAS_MODEL. See --list-models.")
    if args.timeout < 1 or args.transient_retries < 0:
        parser.error("--timeout must be positive and --transient-retries nonnegative")
    if args.model == "glm-5.3-flash" and args.reasoning_effort == "none":
        parser.error("GLM-5.3-Flash requires thinking. Use --reasoning-effort low.")
    if args.images_per_request is None:
        args.images_per_request = 4 if args.model == "qwen4:35b" else FRAME_COUNT
    if args.max_tokens is None:
        args.max_tokens = 8192 if args.model in REASONING_MODELS else 2048
    if args.retry_max_tokens is None:
        args.retry_max_tokens = (16384 if args.model in REASONING_MODELS
                                 and args.max_tokens < 16384 else 0)
    if args.max_tokens < 1 or (args.retry_max_tokens and args.retry_max_tokens <= args.max_tokens):
        parser.error("--max-tokens must be positive. --retry-max-tokens must be larger or zero.")
    if not (args.check or args.diagnose or args.list_models) and not args.task:
        parser.error("--task is required for benchmark runs")
    if args.live and (not args.out or args.max_calls < 1):
        parser.error("--live requires --out and a positive call budget")
    if args.resume and not args.live:
        parser.error("--resume requires --live")
    try:
        run(args)
    except APIError as exc:
        detail = error_detail(exc, synthetic=args.check or args.diagnose)
        if args.live:
            detail += ". Use --resume to continue from the first unanswered tick."
        parser.exit(1, detail + "\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
