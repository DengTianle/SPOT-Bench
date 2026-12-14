import io
import json
import os
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
from PIL import Image

from evals.first_match import detection_slots, first_match
from model_wrappers import section5
import run_codex
from scripts import inspect_section5


class FirstMatchTests(unittest.TestCase):
    def test_abd_sweeps_each_boundary_independently(self):
        turn = dict(question="When does it begin and end?", response_time=[10, 12],
                    type="start|end", ask_time=6.2)
        start, end = detection_slots("ABD", "v", [turn], 20)
        self.assertEqual(start.ticks, (7, 8, 9, 10, 11, 12))
        self.assertEqual(end.ticks, (8, 9, 10, 11, 12, 13, 14))
        self.assertEqual(start.question, end.question)
        attempts = [{"second": 7, "answer": "end"}, {"second": 8, "answer": "start"},
                    {"second": 9, "answer": "start"}]
        self.assertAlmostEqual(first_match("ABD", start, attempts), 0.795915, places=4)
        self.assertEqual(first_match("ABD", end, attempts[1:]), 0)

    def test_pnr_clip_and_multiple_events(self):
        turn = dict(question="When?", response_time=[0.1, 9.9])
        a, b = detection_slots("PNR", "v", [turn], 10)
        self.assertEqual(a.ticks, (0, 1))
        self.assertEqual(b.ticks, (8, 9, 10))
        self.assertEqual(first_match("PNR", a, [{"second": 0, "answer": "not now"}]), 0)
        self.assertEqual(first_match("PNR", a, [{"second": 0, "answer": "Now."}]), 1)

    def test_sampling(self):
        self.assertEqual(section5.sample_times(0), [0] * 64)
        for second in [1, 60, 173]:
            times = section5.sample_times(second)
            self.assertEqual(len(times), 64)
            self.assertEqual(times[0], max(0, second - 60))
            self.assertEqual(times[-1], second)
            self.assertEqual(len(set(b - a for a, b in zip(times, times[1:]))), 1)


def make_video(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.codec_context.width = stream.codec_context.height = 64
        stream.codec_context.pix_fmt = "yuv420p"
        for value in range(0, 240, 20):
            image = Image.new("RGB", (64, 64), (value,) * 3)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class CodexSection5Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "videos").mkdir()
        self.video = self.root / "videos/test.mp4"
        make_video(self.video)
        self.out = self.root / "results"
        turn = {"question": "When does it change?", "response_time": 3}
        (self.root / "pnr.json").write_text(json.dumps({"test": {"turns": [turn]}}))
        self.args = ["--data", str(self.root), "--out", str(self.out)]
        self.requests = []
        self.answers = iter([])
        self.log = io.StringIO()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, OPENAI_API_KEY="fake", CODEX_API_KEY="fake"))
        stack.enter_context(patch("subprocess.run", side_effect=self.codex))
        stack.enter_context(redirect_stdout(self.log))
        stack.enter_context(redirect_stderr(self.log))

    def codex(self, cmd, **kwargs):
        self.assertEqual(cmd[0], "codex")
        self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
        self.assertNotIn("CODEX_API_KEY", kwargs["env"])
        if cmd[1] == "login":
            return subprocess.CompletedProcess(cmd, 0, "", "Logged in using ChatGPT")
        if cmd[1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, "test", "")
        self.assertEqual(cmd[1], "exec")
        self.assertEqual(cmd[-2:], ["--", "-"])
        for flag in ("--ignore-user-config", "--ephemeral", "--json", "read-only", 'web_search="disabled"'):
            self.assertIn(flag, cmd)
        self.assertNotIn("max_tokens", " ".join(cmd))
        files = [Path(cmd[i + 1]) for i, arg in enumerate(cmd) if arg == "-i"]
        self.assertEqual(files, sorted(Path(kwargs["cwd"]).iterdir()))
        self.requests.append((cmd, kwargs["input"], [f.read_bytes() for f in files], kwargs["timeout"]))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        events = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": answer}},
            {"type": "turn.completed", "usage": {"input_tokens": 42, "cached_input_tokens": 0, "output_tokens": 1}},
        ]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)), "")

    def read(self, file):
        return json.loads((self.out / file).read_text())

    def test_decode_is_causal(self):
        self.assertEqual(section5.video_duration(self.video), 6)
        windows = section5.frame_windows(self.video, [0, 1, 6])
        for second, frames in windows.items():
            self.assertEqual(len(frames), 64)
            for t, jpeg in zip(section5.sample_times(second), frames):
                with Image.open(io.BytesIO(jpeg)) as image:
                    self.assertAlmostEqual(image.getpixel((0, 0))[0], min(11, int(t * 2)) * 20, delta=5)

    def test_all_layouts_preserve_frame_order(self):
        frames = [section5.jpeg(Image.new("RGB", (32, 32), (i * 4,) * 3)) for i in range(64)]
        for count in (1, 2, 4, 8, 16, 32, 64):
            with self.subTest(count=count):
                prompt, images = section5.pack_images("question", frames, count)
                self.assertEqual(len(images), count)
                if count == 64:
                    self.assertEqual(prompt, "question")
                    self.assertEqual(images, frames)
                levels = []
                for jpeg in images:
                    with Image.open(io.BytesIO(jpeg)) as grid:
                        for y in range(16, grid.height, 32):
                            for x in range(16, grid.width, 32):
                                levels.append(grid.getpixel((x, y))[0])
                self.assertEqual(levels, list(range(0, 256, 4)))

    def test_offline_and_invalid_arguments_never_call_codex(self):
        with patch("subprocess.run", side_effect=AssertionError):
            run_codex.main(["--data", str(self.root), "--all"])
            self.assertIn("at most 4 codex exec calls", self.log.getvalue())
            self.assertIn("64 frames in 4 images", self.log.getvalue())
            for flags in (["--live"], ["--resume"], ["--images-per-request", "3"],
                          ["--protocol", "streaming", "--images-per-request", "8"]):
                with self.assertRaises(SystemExit):
                    run_codex.main(self.args + flags)
        self.assertFalse(self.out.exists())

    def test_budget_resume_and_first_match(self):
        self.answers = iter(["no", "Now."])
        args = self.args + ["--live", "--max-calls", "1"]
        with self.assertRaises(SystemExit):
            run_codex.main(args)
        self.assertIn("Reached --max-calls", self.log.getvalue())
        self.assertFalse((self.out / "summary.json").exists())
        self.assertEqual(self.read("settings.json")["images_per_request"], 4)
        cmd, prompt, images, timeout = self.requests[0]
        self.assertEqual(timeout, 300)
        self.assertIn('model_reasoning_effort="low"', cmd)
        self.assertEqual(len(images), 4)
        self.assertIn("4 by 4", prompt)
        self.assertIn("When does it change?", prompt)
        for hidden in ("0.5 seconds apart", "response_time", "test.mp4"):
            self.assertNotIn(hidden, prompt)
        args.append("--resume")
        for flag in (["--images-per-request", "8"], ["--model", "other"], ["--reasoning-effort", "high"]):
            with self.assertRaises(SystemExit):
                run_codex.main(args + flag)
        run_codex.main(args)
        run_codex.main(args)
        self.assertEqual(len(self.requests), 2)
        summary = self.read("summary.json")
        self.assertEqual(summary["matched"], 1)
        self.assertEqual(summary["completed_calls"], 2)
        self.assertAlmostEqual(summary["t_score_at_1_pct"], 79.5915, places=2)
        attempts = self.read("slot_000000.json")["attempts"]
        self.assertEqual([a["second"] for a in attempts], [1, 2])
        self.assertEqual(attempts[0]["cached_tokens"], 0)
        self.assertEqual(attempts[0]["prompt_tokens"], 42)

    def test_abd_independent_sweeps_and_misses(self):
        turns = [dict(question="When does it begin and end?", type="start|end",
                      response_time=[2, 4], ask_time=2),
                 dict(question="When does it end?", type="end", response_time=2, ask_time=6)]
        (self.root / "abd.json").write_text(json.dumps({"test.mp4": {"turns": turns}}))
        self.answers = iter(["start"] * 6)
        run_codex.main(self.args + ["--task", "abd", "--live", "--max-calls", "6", "--images-per-request", "8"])
        summary = self.read("summary.json")
        self.assertAlmostEqual(summary["t_score_at_1_pct"], 100 / 3)
        self.assertEqual(summary["completed_calls"], 6)
        self.assertEqual(summary["images_per_request"], 8)
        self.assertEqual(self.requests[0][1:], self.requests[1][1:])
        self.assertEqual(len(self.requests[0][2]), 8)
        self.assertIn("2-row by 4-column", self.requests[0][1])
        self.assertEqual(self.read("slot_000002.json")["attempts"], [])

    def test_failure_leaves_tick_unanswered(self):
        args = self.args + ["--live", "--max-calls", "4", "--timeout", "20"]
        self.answers = iter([subprocess.TimeoutExpired("codex", 20), "", "now"])
        for _ in range(2):
            with self.assertRaises(SystemExit):
                run_codex.main(args)
            self.assertFalse((self.out / "summary.json").exists())
            self.assertEqual(self.read("slot_000000.json")["attempts"], [])
            if "--resume" not in args:
                args.append("--resume")
        run_codex.main(args)
        self.assertEqual(self.requests[0][1:], self.requests[2][1:])
        self.assertEqual(self.requests[0][-1], 20)
        self.assertEqual(self.read("summary.json")["cli_errors"], 2)
        rows = list(inspect_section5.events(self.out, 1))
        self.assertEqual([r["second"] for r in rows], [1, 1, 1])

    def test_check_without_dataset(self):
        self.answers = iter(["red blue"])
        with patch.object(section5.random, "sample", return_value=["red", "blue"]):
            run_codex.main(["--check", "--images-per-request", "8", "--data", "missing"])
        self.assertEqual(len(self.requests), 1)
        images = self.requests[0][2]
        self.assertEqual(len(images), 8)
        with Image.open(io.BytesIO(images[-1])) as grid:
            self.assertEqual(grid.size, (1024, 384))
            self.assertGreater(grid.getpixel((1023, 383))[2], 240)
