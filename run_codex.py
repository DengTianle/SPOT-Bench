"""Offline preflight by default. Live mode runs only a complete budgeted subset."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

from model_wrappers.codex_plan import Codex

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--task", choices=["pnr","abd"], default="pnr")
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    args = p.parse_args()
    data = json.loads((args.data / (args.task+".json")).read_text())
    if not 1 <= args.n <= len(data):
        p.error("Choose a valid positive subset size")
    ids = sorted(data)
    random.Random(args.seed).shuffle(ids)
    subset = {key:data[key] for key in ids[:args.n]}
    print("Videos:", list(subset), flush=True)
    live = args.live
    args.live = False
    dry = Codex(args)
    dry._active_task = args.task
    root = args.data / "videos"
    for vid, entry in subset.items():
        before = dry.calls
        dry.inference(str(root/(vid.removesuffix(".mp4")+".mp4")), entry["turns"])
        print(vid, dry.calls-before, "calls")
        if dry.calls == before:
            p.error("No decisions for this video")
    print("Total codex exec calls:", dry.calls, flush=True)
    if not live:
        return
    args.live = True
    if dry.calls > args.max_calls:
        p.error("Above --max-calls, no requests sent")
    args.out.mkdir(parents=True, exist_ok=False)
    anno = args.out/"subset.json"
    anno.write_text(json.dumps(subset))
    (args.out/"settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    model = Codex(args)
    model.eval(task=args.task, annotations=subset, video_root=str(root),
               model_name="Codex", result_path=str(args.out))
    subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")),
                    "--model","Codex","--tasks",args.task.upper(),"--annotation_path",str(anno),
                    "--result_dir",str(args.out),"--occupancy_k","5","--dump_matches"],check=True)

if __name__ == "__main__":
    main()
