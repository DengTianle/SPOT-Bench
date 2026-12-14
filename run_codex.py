"""SPOT-Bench detection with Codex CLI. Preview Section 5 offline by default."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from evals.config import TASK_TIME_CONFIG
from evals.first_match import detection_slots, first_match
from model_wrappers.codex_plan import Codex, CodexCLI
from model_wrappers.section5 import (
    CONTEXT_SECONDS, FRAME_COUNT, GRID_EDGE, GRID_SHAPES, JPEG_QUALITY, MAX_EDGE,
    check_vision, detection_prompt, frame_windows, pack_images, video_duration,
)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def video_path(data, video):
    return data / "videos" / (video.removesuffix(".mp4") + ".mp4")


def select_subset(args):
    data = json.loads((args.data / f"{args.task.lower()}.json").read_text())
    ids = sorted(data)
    if not args.all:
        if not 1 <= args.n <= len(ids):
            raise ValueError(f"--n must be between 1 and {len(ids)}")
        random.Random(args.seed).shuffle(ids)
        ids = ids[:args.n]
    if len(ids) <= 10:
        print("Videos:", *ids, flush=True)
    return {key: data[key] for key in ids}


def plan(args, subset):
    slots = []
    for video, entry in subset.items():
        duration = video_duration(video_path(args.data, video))
        slots.extend(detection_slots(args.task, video, entry["turns"], duration))
    if not slots:
        raise ValueError("No response slots found in the selected annotations")
    digest = hashlib.sha256(json.dumps([asdict(s) for s in slots], sort_keys=True).encode())
    settings = {
        "protocol": "section5-first-match-v1" if args.images_per_request == FRAME_COUNT else "section5-grid-v1",
        "backend": "codex-cli", "task": args.task, "model": args.model,
        "videos": list(subset), "seed": args.seed, "slots_sha256": digest.hexdigest(),
        "timing": TASK_TIME_CONFIG[args.task], "context_seconds": CONTEXT_SECONDS,
        "frames": FRAME_COUNT, "max_edge": MAX_EDGE, "occupancy_k": 1,
        "jpeg_quality": JPEG_QUALITY, "images_per_request": args.images_per_request,
        "grid_shape": list(GRID_SHAPES[args.images_per_request]), "grid_max_edge": GRID_EDGE,
        "generation": {"reasoning_effort": args.reasoning_effort},
    }
    decisions = sum(len(s.ticks) for s in slots)
    print(f"{args.model} {args.task}: {len(subset)} videos, {len(slots)} slots, "
          f"at most {decisions} codex exec calls", flush=True)
    empty = sum(not s.ticks for s in slots)
    if empty:
        print(f"Warning: {empty} slots without eligible ticks count as misses.")
    return slots, settings


def sweep_slot(args, cli, slot, checkpoint):
    annotation = {**asdict(slot), "ticks": list(slot.ticks)}
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if any(record.get(k) != v for k, v in annotation.items()):
            raise ValueError(f"Slot does not match checkpoint {checkpoint}")
    else:
        record = {**annotation, "attempts": [], "score": 0.0}
    attempts = record["attempts"]
    record["score"] = first_match(args.task, slot, attempts)
    if not slot.ticks:
        write_json(checkpoint, record)
    if record["score"] or len(attempts) == len(slot.ticks):
        return record

    remaining = args.max_calls - cli.calls
    pending = slot.ticks[len(attempts):len(attempts) + remaining]
    windows = frame_windows(video_path(args.data, slot.video), pending)
    prompt = detection_prompt(args.task, slot.question)
    for second in pending:
        question, images = pack_images(prompt, windows[second], args.images_per_request)
        event = {"second": second, "started_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        start = time.monotonic()
        try:
            answer, usage = cli.complete(question, images)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            event.update(error=type(exc).__name__, request_s=round(time.monotonic() - start, 4))
            record.setdefault("cli_errors", []).append(event)
            write_json(checkpoint, record)
            raise RuntimeError(f"{exc}. Continue with --live --resume at {second}s.") from exc
        elapsed = round(time.monotonic() - start, 4)
        usage = usage or {}
        event.update(answer=answer, request_s=elapsed, latency_s=elapsed,
                     prompt_tokens=usage.get("input_tokens"),
                     cached_tokens=usage.get("cached_input_tokens"),
                     completion_tokens=usage.get("output_tokens"),
                     reasoning_tokens=usage.get("reasoning_output_tokens"))
        attempts.append(event)
        record["score"] = first_match(args.task, slot, attempts)
        write_json(checkpoint, record)
        if record["score"]:
            break
    if not record["score"] and len(attempts) < len(slot.ticks):
        raise RuntimeError("Reached --max-calls. Continue with --live --resume.")
    return record


def run_section5(args, subset):
    print(f"{FRAME_COUNT} frames in {args.images_per_request} images, "
          f"reasoning_effort={args.reasoning_effort}, timeout={args.timeout}s", flush=True)
    slots, settings = plan(args, subset)
    if not args.live:
        return
    config = args.out / "settings.json"
    if args.resume:
        if json.loads(config.read_text()) != settings:
            raise ValueError("Run settings or annotations changed. Use a new --out.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(config, settings)

    cli = CodexCLI(args)
    scores = []
    completed = errors = 0
    for index, slot in enumerate(slots):
        record = sweep_slot(args, cli, slot, args.out / f"slot_{index:06d}.json")
        scores.append(record["score"])
        completed += len(record["attempts"])
        errors += len(record.get("cli_errors", []))
        print(f"Slot {index + 1}/{len(slots)}  T@1={record['score']:.3f}  "
              f"calls this job={cli.calls}", flush=True)

    result = {
        "task": args.task, "model": args.model, "videos": len(subset),
        "protocol": settings["protocol"], "images_per_request": args.images_per_request,
        "slots": len(scores), "matched": sum(s > 0 for s in scores),
        "cli_errors": errors, "reasoning_effort": args.reasoning_effort,
        "completed_calls": completed, "t_score_at_1_pct": 100 * sum(scores) / len(scores),
    }
    write_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2))


def run_streaming(args, subset):
    """Keep the original full-stream preflight and T-F1@5 scoring path."""
    args.task = args.task.lower()
    live = args.live
    args.live = False
    dry = Codex(args)
    dry._active_task = args.task
    root = args.data / "videos"
    for vid, entry in subset.items():
        before = dry.calls
        dry.inference(str(video_path(args.data, vid)), entry["turns"])
        print(vid, dry.calls - before, "calls")
        if dry.calls == before:
            raise ValueError("No decisions for this video")
    print("Total codex exec calls:", dry.calls, flush=True)
    if not live:
        return
    args.live = True
    if dry.calls > args.max_calls:
        raise ValueError("Above --max-calls, no requests sent")
    args.out.mkdir(parents=True, exist_ok=False)
    anno = args.out / "subset.json"
    anno.write_text(json.dumps(subset))
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    model = Codex(args)
    model.eval(task=args.task, annotations=subset, video_root=str(root),
               model_name="Codex", result_path=str(args.out))
    subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")),
                    "--model", "Codex", "--tasks", args.task.upper(), "--annotation_path", str(anno),
                    "--result_dir", str(args.out), "--occupancy_k", "5", "--dump_matches"], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=["section5", "streaming"], default="section5",
                   help="first-match T-score@1 (default) or original sliding-window evaluation")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--task", type=str.upper, choices=["PNR", "ABD"], default="PNR")
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh"],
                   default="low", help="Codex model reasoning effort (default low)")
    p.add_argument("--timeout", type=int, default=300, help="seconds per codex exec (default 300)")
    p.add_argument("--images-per-request", type=int, choices=tuple(GRID_SHAPES),
                   help="pack 64 Section 5 frames into this many images (default 4)")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--n", type=int, default=1, help="number of videos (default 1)")
    subset.add_argument("--all", action="store_true", help="use the entire task split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, help="dedicated result directory for --live")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="send benchmark images to Codex")
    mode.add_argument("--check", action="store_true", help="send one synthetic 64-frame check to Codex")
    p.add_argument("--max-calls", type=int, help="codex exec limit per invocation, required for --live")
    p.add_argument("--resume", action="store_true", help="continue a Section 5 run from --out")
    args = p.parse_args(argv)
    if args.timeout < 1 or (args.max_calls is not None and args.max_calls < 1):
        p.error("--timeout and --max-calls must be positive")
    if args.live and (not args.out or not args.max_calls):
        p.error("--live requires --out and --max-calls")
    if args.resume and not args.live:
        p.error("--resume requires --live")
    if args.protocol == "streaming":
        if args.images_per_request or args.resume or args.check:
            p.error("--images-per-request, --resume and --check require the section5 protocol")
    else:
        args.images_per_request = args.images_per_request or 4
    try:
        if args.check:
            args.max_calls = 1
            check_vision(CodexCLI(args), args.images_per_request)
        elif args.protocol == "streaming":
            run_streaming(args, select_subset(args))
        else:
            run_section5(args, select_subset(args))
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
