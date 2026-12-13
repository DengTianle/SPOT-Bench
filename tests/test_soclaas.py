import base64
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import httpx
from openai import OpenAI
from PIL import Image

from evals.first_match import detection_slots, first_match
from model_wrappers import soclaas
import run_soclaas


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
        self.assertEqual(soclaas.sample_times(0), [0] * 64)
        for second in [1, 60, 173]:
            times = soclaas.sample_times(second)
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


class SoCLaaSTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "videos").mkdir()
        self.video = root / "videos/test.mp4"
        make_video(self.video)
        self.args = SimpleNamespace(
            check=False, data=root, out=root / "results", task="PNR", n=1, seed=42,
            model=soclaas.MODELS[0], all=False, live=True, max_calls=1, resume=False,
        )
        turn = {"question": "When does it change?", "response_time": 3}
        (root / "pnr.json").write_text(json.dumps({"test": {"turns": [turn]}}))
        self.requests = []
        self.answers = iter(["no", "now"])
        self.finish = "stop"
        env = patch.dict(os.environ, SOCLAAS_API_KEY="fake-credential",
                         SOCLAAS_BASE_URL=soclaas.BASE_URL)
        env.start()
        self.addCleanup(env.stop)
        sdk = patch.object(soclaas, "OpenAI", side_effect=self.client)
        sdk.start()
        self.addCleanup(sdk.stop)

    def client(self, **kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(self.gateway)))

    def gateway(self, req):
        self.assertEqual(req.headers["authorization"], "Bearer fake-credential")
        if req.method == "GET":
            self.assertEqual(str(req.url), soclaas.BASE_URL + "/models")
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": name, "soclaas": {"capabilities": ["chat"]}} for name in soclaas.MODELS
            ]})
        self.assertEqual(str(req.url), soclaas.BASE_URL + "/chat/completions")
        self.requests.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{
            "index": 0, "finish_reason": self.finish,
            "message": {"role": "assistant", "content": next(self.answers)},
        }]})

    def test_decode_is_causal(self):
        self.assertEqual(soclaas.video_duration(self.video), 6)
        windows = soclaas.frame_windows(self.video, [0, 1, 6])
        for second, urls in windows.items():
            self.assertEqual(len(urls), 64)
            for t, url in zip(soclaas.sample_times(second), urls):
                jpeg = base64.b64decode(url.split(",")[1])
                with Image.open(io.BytesIO(jpeg)) as image:
                    self.assertAlmostEqual(image.getpixel((0, 0))[0], min(11, int(t * 2)) * 20, delta=5)

    def test_dry_run(self):
        self.args.live = False
        with patch.object(run_soclaas, "connect", side_effect=AssertionError):
            run_soclaas.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_budget_resume_and_first_match(self):
        with self.assertRaisesRegex(RuntimeError, "max-calls"):
            run_soclaas.run(self.args)
        self.assertFalse((self.args.out / "summary.json").exists())
        self.args.resume = True
        run_soclaas.run(self.args)
        run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0]["model"], soclaas.MODELS[0])
        self.assertEqual(len(self.requests[0]["messages"]), 1)
        content = self.requests[0]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in content], ["image_url"] * 64 + ["text"])
        self.assertIn("When does it change?", content[-1]["text"])
        self.assertNotIn("response_time", content[-1]["text"])
        summary = json.loads((self.args.out / "summary.json").read_text())
        self.assertEqual(summary["matched"], 1)
        self.assertAlmostEqual(summary["t_score_at_1_pct"], 79.5915, places=2)
        for path in self.args.out.glob("*.json"):
            self.assertNotIn("fake-credential", path.read_text())
            self.assertNotIn("base64", path.read_text())
        self.args.model = soclaas.MODELS[1]
        with self.assertRaisesRegex(ValueError, "settings"):
            run_soclaas.run(self.args)

    def test_abd_end_to_end_includes_miss(self):
        turn = dict(question="When does it begin and end?", type="start|end",
                    response_time=[2, 4], ask_time=2)
        (self.args.data / "abd.json").write_text(json.dumps({"test.mp4": {"turns": [turn]}}))
        self.args.task = "ABD"
        self.args.model = soclaas.MODELS[1]
        self.args.max_calls = 10
        self.answers = iter(["start"] * 10)
        run_soclaas.run(self.args)
        summary = json.loads((self.args.out / "summary.json").read_text())
        self.assertEqual(summary["t_score_at_1_pct"], 50)
        self.assertEqual(summary["completed_calls"], 6)
        self.assertEqual(self.requests[0]["model"], soclaas.MODELS[1])
        self.assertEqual(self.requests[0]["messages"], self.requests[1]["messages"])

    def test_truncation_is_not_a_miss(self):
        self.finish = "length"
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            run_soclaas.run(self.args)
        self.assertFalse(list(self.args.out.glob("slot_*.json")))

    def test_check_does_not_read_annotations(self):
        self.args.check = True
        self.args.data = None
        self.answers = iter(["red blue"])
        with patch.object(soclaas.random, "sample", return_value=["red", "blue"]):
            run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(self.args.out.exists())
