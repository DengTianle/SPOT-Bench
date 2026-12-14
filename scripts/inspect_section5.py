"""Inspect Section 5 answers and failures, including partial runs."""
import argparse
import json
from pathlib import Path
import sys


def events(directory, slot):
    paths = sorted(directory.glob("slot_*.json")) if slot is None else [
        directory / f"slot_{slot - 1:06d}.json"
    ]
    for path in paths:
        record = json.loads(path.read_text())
        for key, kind in (("attempts", "answer"), ("truncations", "length"),
                          ("api_errors", "error"), ("cli_errors", "error")):
            for item in record.get(key, []):
                yield {
                    "slot": int(path.stem.split("_")[-1]) + 1, "video": record["video"],
                    "kind": kind, "elapsed": item.get("request_s", item.get("latency_s")),
                    **item,
                }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="result directory for one task and model")
    p.add_argument("--slot", type=int, help="1-based slot number from the progress log")
    p.add_argument("--sort", choices=["latency", "tokens", "chars"], default="latency")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--full", action="store_true", help="show full saved events as JSON")
    args = p.parse_args(argv)
    if args.top < 1 or (args.slot is not None and args.slot < 1):
        p.error("--slot and --top must be positive")
    if not args.directory.is_dir():
        p.error(f"Missing directory {args.directory}")
    try:
        rows = list(events(args.directory, args.slot))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if not rows:
        print("No saved requests yet.")
        return
    if args.sort == "tokens" and all(r.get("completion_tokens") is None for r in rows):
        print("No output counts saved. Showing slowest requests instead.", file=sys.stderr)
        args.sort = "latency"

    def order(row):
        if args.sort == "chars":
            return len(row.get("answer", ""))
        value = row.get("elapsed" if args.sort == "latency" else "completion_tokens")
        return -1 if value is None else value

    rows = sorted(rows, key=order, reverse=True)[:args.top]
    if args.full:
        print(json.dumps(rows, indent=2))
        return
    print("slot  tick   sec    input  cached  output  reasoning  chars  answer or event")
    for row in rows:
        wall = "-" if row["elapsed"] is None else f"{row['elapsed']:.1f}"
        counts = [v if v is not None else "-" for v in
                  (row.get(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"))]
        answer = row.get("answer", "")
        event = json.dumps(answer[:80]) if answer else row.get("error", row["kind"])
        if row.get("http_status"):
            event += f" HTTP {row['http_status']}"
        print(f"{row['slot']:4} {row['second']:5} {wall:6} {counts[0]:7} {counts[1]:7} "
              f"{counts[2]:7} {counts[3]:10} {len(answer):6}  {event}")


if __name__ == "__main__":
    main()
