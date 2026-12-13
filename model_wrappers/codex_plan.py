"""Independent, plan-authenticated Codex calls for the QwenVL sliding window."""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from .qwen_vl import QwenVL
from .utils import GenerationTimer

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


class Codex(QwenVL):
    def _model_init(self):
        self.calls = 0
        self.reader = None
        self.env = os.environ.copy()
        for key in list(self.env):
            if key.startswith(("OPENAI_", "AZURE_OPENAI_", "HF_TOKEN")) or key == "CODEX_API_KEY":
                self.env.pop(key)
        if self.args.live:
            with tempfile.TemporaryDirectory() as wd:
                status = subprocess.run(["codex", "login", "status"], cwd=wd,
                                        env=self.env, text=True, capture_output=True)
                if status.returncode or "logged in using chatgpt" not in (status.stdout+status.stderr).lower():
                    raise RuntimeError("ChatGPT login required. Check codex login status.")
                print(subprocess.check_output(["codex","--version"], cwd=wd, env=self.env, text=True))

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
        if self.calls > self.args.max_calls:
            raise RuntimeError("Call budget reached")
        with tempfile.TemporaryDirectory(prefix="spot-") as wd:
            cmd = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--json",
                   "--sandbox", "read-only", "--skip-git-repo-check", "-m", self.args.model,
                   "-c", 'model_reasoning_effort="low"', "-c", 'web_search="disabled"']
            for i, frame in enumerate(frames):
                path = Path(wd) / f"{i:02d}.png"
                Image.fromarray(frame).save(path)
                cmd.extend(["-i", str(path)])
            instruction = ("Use only these chronological images, 0.5 seconds apart. "
                           "Never call tools or access files. Return only the requested answer.\n")
            p = subprocess.run(cmd + ["--", "-"], input=instruction+prompt, cwd=wd,
                               env=self.env, text=True, capture_output=True, timeout=300)
            if p.returncode:
                raise RuntimeError((p.stderr + p.stdout)[-1400:])
            answer = None
            completed = False
            for line in p.stdout.splitlines():
                event = json.loads(line)
                item = event.get("item", {})
                if item and item.get("type") not in ("agent_message", "reasoning"):
                    raise RuntimeError(f"Unexpected tool/item: {item.get('type')}")
                if event["type"] == "item.completed" and item.get("type") == "agent_message":
                    answer = item["text"].strip()
                if event["type"] == "turn.completed":
                    completed = True
                    print(self.calls, self.args.model, len(frames), event.get("usage"), flush=True)
            if not completed or not answer:
                raise RuntimeError("No complete Codex response")
            return answer
