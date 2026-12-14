import base64
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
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
from scripts import inspect_soclaas

CHAT_IDS = ('qwen4:35b', 'deepseek-v4.1-flash', 'glm-5.3-flash')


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
            check=False, diagnose=False, list_models=False, images_per_request=64,
            max_tokens=2048, retry_max_tokens=0, reasoning_effort=None,
            transient_retries=0, timeout=330, save_reasoning=False,
            data=root, out=root / "results", task="PNR", n=1, seed=42,
            model=CHAT_IDS[0], all=False, live=True, max_calls=1, resume=False,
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
                {"id": name, "soclaas": {"capabilities": ["chat"]}} for name in CHAT_IDS
            ] + [{"id": "emb", "soclaas": {"capabilities": ["embeddings"]}}]})
        self.assertEqual(str(req.url), soclaas.BASE_URL + "/chat/completions")
        self.requests.append(json.loads(req.content))
        if len(self.requests) == getattr(self, "fail_at", None):
            if getattr(self, "timeout", False):
                raise httpx.ReadTimeout("timeout", request=req)
            return httpx.Response(getattr(self, "failure_code", 400), headers={"x-request-id": "request-123"}, json={"error": {
                "message": "Too many images. Bearer fake-credential data:image/jpeg;base64,PRIVATE",
                "code": "limit", "param": "messages[0].content",
            }})
        reason = next(self.finishes) if hasattr(self, "finishes") else self.finish
        return httpx.Response(200, json={"usage": getattr(self, "usage", None), "choices": [{
            "index": 0, "finish_reason": reason,
            "message": {"role": "assistant", "content": next(self.answers),
                        "reasoning_content": "extra provider field"},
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
        self.assertEqual(self.requests[0]["model"], CHAT_IDS[0])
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
        self.args.model = CHAT_IDS[1]
        with self.assertRaisesRegex(ValueError, "settings"):
            run_soclaas.run(self.args)

    def test_abd_end_to_end_includes_miss(self):
        turn = dict(question="When does it begin and end?", type="start|end",
                    response_time=[2, 4], ask_time=2)
        (self.args.data / "abd.json").write_text(json.dumps({"test.mp4": {"turns": [turn]}}))
        self.args.task = "ABD"
        self.args.model = CHAT_IDS[1]
        self.args.max_calls = 10
        self.answers = iter(["start"] * 10)
        run_soclaas.run(self.args)
        summary = json.loads((self.args.out / "summary.json").read_text())
        self.assertEqual(summary["t_score_at_1_pct"], 50)
        self.assertEqual(summary["completed_calls"], 6)
        self.assertEqual(self.requests[0]["model"], CHAT_IDS[1])
        self.assertEqual(self.requests[0]["messages"], self.requests[1]["messages"])

    def test_truncation_is_not_a_miss(self):
        self.finish = "length"
        self.args.retry_max_tokens = 8192
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 1)
        slot = json.loads((self.args.out / "slot_000000.json").read_text())
        self.assertEqual(slot["attempts"], [])
        self.assertEqual(slot["truncations"][0]["second"], 1)
        self.assertFalse((self.args.out / "summary.json").exists())

    def test_resume_old_checkpoint_then_length_retry(self):
        self.args.model = CHAT_IDS[1]
        with self.assertRaisesRegex(RuntimeError, "max-calls"):
            run_soclaas.run(self.args)
        path = self.args.out / "slot_000000.json"
        legacy = json.loads(path.read_text())
        del legacy["attempts"][0]["max_tokens"]
        path.write_text(json.dumps(legacy))
        original = (self.args.out / "settings.json").read_bytes()
        self.finishes = iter(["length", "stop"])
        self.answers = iter(["partial", "now"])
        self.usage = {"prompt_tokens": 12345, "completion_tokens": 8192,
                      "completion_tokens_details": {"reasoning_tokens": 8191}}
        with redirect_stderr(io.StringIO()) as err:
            run_soclaas.main(["--model", CHAT_IDS[1], "--task", "PNR", "--live", "--resume",
                              "--data", str(self.args.data), "--out", str(self.args.out), "--max-calls", "2"])
        self.assertIn("reasoning_tokens=8191", err.getvalue())
        self.assertEqual([r["max_tokens"] for r in self.requests], [2048, 8192, 16384])
        self.assertEqual(self.requests[1]["messages"], self.requests[2]["messages"])
        self.assertEqual(original, (self.args.out / "settings.json").read_bytes())
        slot = json.loads(path.read_text())
        self.assertEqual([a["second"] for a in slot["attempts"]], [1, 2])
        self.assertEqual(slot["truncations"][0]["second"], 2)
        self.assertNotIn("partial", path.read_text())
        summary = json.loads((self.args.out / "summary.json").read_text())
        self.assertEqual(summary["answer_token_limits"], [2048, 16384])
        self.assertEqual(summary["truncated_calls"], 1)
        self.assertEqual(summary["completed_calls"], 2)

    def test_glm_retry_exhausted_then_resume(self):
        self.finish = "length"
        cmd = ["--model", CHAT_IDS[2], "--task", "PNR", "--live", "--data", str(self.args.data),
               "--out", str(self.args.out)]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_soclaas.main(cmd)
        self.assertEqual([r["max_tokens"] for r in self.requests], [8192, 16384])
        self.assertFalse((self.args.out / "summary.json").exists())
        self.finish = "stop"
        self.answers = iter(["now"])
        run_soclaas.main(cmd + ["--resume", "--max-tokens", "32768"])
        self.assertEqual(self.requests[-1]["max_tokens"], 32768)
        self.assertEqual(self.requests[0]["messages"], self.requests[-1]["messages"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_soclaas.main(cmd + ["--resume", "--reasoning-effort", "low"])
        self.assertEqual(len(self.requests), 3)

    def test_retry_counts_towards_call_cap(self):
        self.finishes = iter(["length", "stop"])
        self.answers = iter(["now", "no"])
        self.args.max_calls = 2
        self.args.retry_max_tokens = 4096
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(RuntimeError, "max-calls"):
            run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 2)
        self.assertFalse((self.args.out / "summary.json").exists())

    def test_check_does_not_read_annotations(self):
        self.args.check = True
        self.args.data = None
        self.answers = iter(["red blue"])
        with patch.object(soclaas.random, "sample", return_value=["red", "blue"]):
            run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(self.args.out.exists())

    def test_catalogue_and_new_model(self):
        with redirect_stdout(io.StringIO()) as out:
            run_soclaas.main(["--list-models"])
        self.assertIn("glm-5.3-flash\tchat", out.getvalue())
        self.assertFalse(self.requests)
        for name in ("emb", "unlisted"):
            with self.assertRaises(ValueError), soclaas.connect(name):
                self.fail("Invalid model accepted")
        self.answers = iter(["red blue"])
        with patch.object(soclaas.random, "sample", return_value=["red", "blue"]):
            run_soclaas.main(["--model", "glm-5.3-flash", "--check"])
        self.assertEqual(self.requests[0]["model"], "glm-5.3-flash")

    def test_diagnosis_400_and_redaction(self):
        self.fail_at = 3
        self.answers = iter(["OK", "green"])
        with patch.object(soclaas.random, "choice", return_value="green"), \
                redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            run_soclaas.main(["--diagnose", "--model", "qwen4:35b"])
        contents = [r["messages"][0]["content"] for r in self.requests]
        self.assertIsInstance(contents[0], str)
        self.assertEqual([len(c) - 1 for c in contents[1:]], [1, 4])
        self.assertIn("Too many images", err.getvalue())
        self.assertIn("request-123", err.getvalue())
        self.assertIn("messages[0].content", err.getvalue())
        self.assertNotIn("fake-credential", err.getvalue())
        self.assertNotIn("PRIVATE", err.getvalue())

    def test_grid_layout_and_resume(self):
        self.args.images_per_request = 4
        self.answers = iter(["now"])
        run_soclaas.run(self.args)
        content = self.requests[0]["messages"][0]["content"]
        self.assertEqual(len(content), 5)
        self.assertIn("4 by 4", content[-1]["text"])
        self.assertEqual(json.loads((self.args.out / "summary.json").read_text())["images_per_request"], 4)
        self.args.resume = True
        self.args.images_per_request = 64
        with self.assertRaisesRegex(ValueError, "settings"):
            run_soclaas.run(self.args)
        frames = [soclaas.jpeg_url(Image.new("RGB", (32, 32), (i * 4,) * 3)) for i in range(64)]
        for count in [1, 4, 16]:
            levels = []
            for url in soclaas._grids(frames, count):
                with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as grid:
                    for y in range(16, grid.height, 32):
                        for x in range(16, grid.width, 32):
                            levels.append(grid.getpixel((x, y))[0])
            self.assertEqual(levels, list(range(0, 256, 4)))

    def test_account_usage_and_opt_in_provider_output(self):
        self.usage = {"prompt_tokens": 12678, "completion_tokens": 12089,
                      "prompt_tokens_details": {"cached_tokens": 0},
                      "completion_tokens_details": {"reasoning_tokens": 12088}}
        self.args.max_calls = 2
        self.args.reasoning_effort = "low"
        run_soclaas.run(self.args)
        path = self.args.out / "slot_000000.json"
        item = json.loads(path.read_text())["attempts"][0]
        self.assertEqual(self.requests[0]["reasoning_effort"], "low")
        self.assertEqual(item["answer"], "no")
        self.assertEqual(item["reasoning_tokens"], 12088)
        self.assertEqual(item["completion_tokens"], 12089)
        self.assertEqual(item["cached_tokens"], 0)
        self.assertNotIn("extra provider field", path.read_text())
        self.args.out = self.args.data / "saved"
        self.args.model = CHAT_IDS[1]
        self.args.save_reasoning = True
        self.args.reasoning_effort = "none"
        self.answers = iter(["now"])
        run_soclaas.run(self.args)
        self.assertEqual(self.requests[-1]["reasoning_effort"], "none")
        with redirect_stdout(io.StringIO()) as out:
            inspect_soclaas.main([str(self.args.out), "--sort", "tokens", "--full"])
        self.assertEqual(json.loads(out.getvalue())[0]["reasoning_content"], "extra provider field")

    def test_temporary_gateway_error_then_same_tick(self):
        self.args.transient_retries = 1
        self.args.max_calls = 2
        self.fail_at = 1
        self.failure_code = 502
        self.answers = iter(["now"])
        with patch("run_soclaas.time.sleep") as delay, redirect_stderr(io.StringIO()):
            run_soclaas.run(self.args)
        delay.assert_called_once_with(5)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0], self.requests[1])
        row = json.loads((self.args.out / "slot_000000.json").read_text())
        self.assertEqual(row["api_errors"][0]["http_status"], 502)
        self.assertEqual(row["api_errors"][0]["second"], row["attempts"][0]["second"])
        self.assertNotIn("fake-credential", str(row))
        self.assertEqual(len(row["attempts"]), 1)

    def test_timeout_exhausts_budget_and_resumes(self):
        self.args.transient_retries = 1
        self.fail_at = 1
        self.timeout = True
        with self.assertRaises(run_soclaas.APIConnectionError):
            run_soclaas.run(self.args)
        self.assertFalse((self.args.out / "summary.json").exists())
        self.assertEqual(len(self.requests), 1)
        self.args.resume = True
        self.answers = iter(["now"])
        run_soclaas.run(self.args)
        self.assertEqual(self.requests[0], self.requests[1])
        summary = json.loads((self.args.out / "summary.json").read_text())
        self.assertEqual(summary["api_errors"], 1)
        self.assertEqual(summary["completed_calls"], 1)

    def test_no_retry_for_bad_request(self):
        self.fail_at = 1
        self.args.max_calls = 4
        self.args.transient_retries = 2
        with self.assertRaises(run_soclaas.APIError):
            run_soclaas.run(self.args)
        self.assertEqual(len(self.requests), 1)

    def test_inspect_legacy_latency(self):
        self.args.out.mkdir()
        (self.args.out / "slot_000002.json").write_text(json.dumps({
            "video": "demo", "attempts": [
                {"second": 20, "answer": "no", "latency_s": 3},
                {"second": 21, "answer": "now", "latency_s": 89.88},
            ]}))
        with redirect_stdout(io.StringIO()) as out:
            inspect_soclaas.main([str(self.args.out), "--slot", "3", "--top", "1", "--full"])
        row, = json.loads(out.getvalue())
        self.assertEqual(row["slot"], 3)
        self.assertEqual(row["answer"], "now")
        self.assertEqual(row["elapsed"], 89.88)
