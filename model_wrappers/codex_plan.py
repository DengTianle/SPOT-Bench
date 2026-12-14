"""Plan-authenticated Codex CLI transport and the QwenVL streaming adapter."""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from .qwen_vl import QwenVL
from .utils import GenerationTimer


def _parse_codex_response(proc: subprocess.CompletedProcess):
    """Read a single exec turn, allowing diagnostics before a successful answer."""
    answer = None
    completed = False
    usage = None
    diagnostics = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid Codex JSON: {line[:300]} {proc.stderr[-500:]}") from exc
        kind = event["type"]
        item = event.get("item") or {}
        item_type = item.get("type")
        if item and item_type not in ("agent_message", "reasoning", "error"):
            raise RuntimeError(f"Unexpected tool/item: {item_type}")
        if kind in ("error", "turn.failed") or item_type == "error":
            source = item if item_type == "error" else event
            detail = source.get("error") or source
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("text") or json.dumps(detail)
            diagnostics.append(str(detail)[:1000])
            if kind == "turn.failed":
                raise RuntimeError(f"Codex turn failed: {' | '.join(diagnostics[-3:])}")
            # Never reuse an earlier message if the CLI did not recover.
            answer = None
            continue
        if kind == "item.completed" and item_type == "agent_message":
            answer = item["text"].strip()
        if kind == "turn.completed":
            completed = True
            usage = event.get("usage")

    if proc.returncode or not completed or not answer:
        reason = "No complete Codex response"
        if proc.returncode:
            reason = f"Codex exited with status {proc.returncode}"
        if proc.stderr.strip():
            diagnostics.append(proc.stderr.strip()[-800:])
        raise RuntimeError(" | ".join([reason, *diagnostics[-3:]]))
    for message in diagnostics:
        print(f"[Codex] CLI diagnostic: {message}", file=sys.stderr)
    return answer, usage


class FFmpegReader:
    """Sequential equivalent of the subset of VideoReader used by QwenVL."""
    def __init__(self, path):
        info = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", path,
        ])
        meta = json.loads(info)["streams"][0]
        self.shape = (meta["height"], meta["width"], 3)
        self.count = int(meta["nb_frames"])
        self.fps = float(Fraction(meta["avg_frame_rate"]))
        if self.count <= 0 or self.fps <= 0:
            raise ValueError("Invalid MP4 frame metadata")
        self.idx = -1
        self.proc = subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-i", path,
            "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
        ], stdout=subprocess.PIPE)

    def __len__(self):
        return self.count

    def get_avg_fps(self):
        return self.fps

    def __getitem__(self, idx):
        if idx < self.idx or idx >= self.count:
            raise IndexError(idx)
        size = int(np.prod(self.shape))
        while self.idx < idx:
            self.raw = self.proc.stdout.read(size)
            if len(self.raw) != size:
                raise EOFError("FFmpeg stopped before requested frame")
            self.idx += 1
        return self

    def asnumpy(self):
        return np.frombuffer(self.raw, dtype=np.uint8).reshape(self.shape)

    def close(self):
        self.proc.terminate()
        self.proc.communicate()


class CodexCLI:
    """Run a fresh, tool-free turn for each ordered set of images."""

    def __init__(self, args):
        self.args = args
        self.calls = 0
        self.env = os.environ.copy()
        for key in list(self.env):
            if (key.startswith(("OPENAI_", "AZURE_OPENAI_", "HF_TOKEN"))
                    or key in ("CODEX_API_KEY", "SOCLAAS_API_KEY")):
                self.env.pop(key)
        with tempfile.TemporaryDirectory() as wd:
            status = subprocess.run(["codex", "login", "status"], cwd=wd,
                                    env=self.env, text=True, capture_output=True)
            if status.returncode or "logged in using chatgpt" not in (status.stdout + status.stderr).lower():
                raise RuntimeError("ChatGPT login required. Check codex login status.")
            print(subprocess.check_output(["codex", "--version"], cwd=wd, env=self.env, text=True))

    def complete(self, prompt, images, *, streaming=False):
        if self.calls >= self.args.max_calls:
            raise RuntimeError("Reached --max-calls")
        with tempfile.TemporaryDirectory(prefix="spot-") as wd:
            cmd = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--json",
                   "--sandbox", "read-only", "--skip-git-repo-check", "-m", self.args.model,
                   "-c", f'model_reasoning_effort="{self.args.reasoning_effort}"',
                   "-c", 'web_search="disabled"']
            for i, image in enumerate(images):
                if streaming:
                    path = Path(wd) / f"{i:02d}.png"
                    Image.fromarray(image).save(path)
                else:
                    # Section 5 JPEGs are already encoded at the benchmark quality.
                    path = Path(wd) / f"{i:02d}.jpg"
                    path.write_bytes(image)
                cmd.extend(["-i", str(path)])
            spacing = ", 0.5 seconds apart" if streaming else ""
            instruction = (f"Use only these chronological images{spacing}. "
                           "Never call tools or access files. Return only the requested answer.\n")
            self.calls += 1
            proc = subprocess.run(cmd + ["--", "-"], input=instruction + prompt, cwd=wd,
                                  env=self.env, text=True, capture_output=True, timeout=self.args.timeout)
            return _parse_codex_response(proc)


class Codex(QwenVL):
    GENERATION_FAILURE_HINT = "Re-run run_codex.py with a new --out directory."

    def _model_init(self):
        self.calls = 0
        self.reader = None
        if self.args.live:
            self.cli = CodexCLI(self.args)

    def _open_video(self, path):
        self.reader = FFmpegReader(path)
        return self.reader

    def inference(self, video_path, turns):
        try:
            return super().inference(video_path, turns)
        finally:
            if self.reader is not None:
                self.reader.close()
                self.reader = None

    def _timer(self):
        return GenerationTimer()

    def _generate_response(self, prompt, frames):
        self.calls += 1
        if not self.args.live:
            return "no"
        answer, usage = self.cli.complete(prompt, frames, streaming=True)
        print(self.calls, self.args.model, len(frames), usage, flush=True)
        return answer
