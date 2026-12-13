import io
import json
import subprocess
import unittest
from contextlib import redirect_stderr

from model_wrappers.codex_plan import _parse_codex_response


def parse(*events, status=0, stderr=""):
    stdout = "\n".join(json.dumps(event) for event in events)
    return _parse_codex_response(subprocess.CompletedProcess(["codex"], status, stdout, stderr))


ANSWER = {"type": "item.completed", "item": {"type": "agent_message", "text": " now\n"}}
DONE = {"type": "turn.completed", "usage": {"input_tokens": 42}}
ERROR = {"type": "item.completed", "item": {"type": "error", "message": "stream disconnected"}}


class CodexResponseTests(unittest.TestCase):
    def test_recovered_diagnostics(self):
        with redirect_stderr(io.StringIO()) as log:
            result = parse(ERROR, {"type": "error", "message": "reconnecting"}, ANSWER, DONE)
        self.assertEqual(result, ("now", DONE["usage"]))
        self.assertIn("stream disconnected", log.getvalue())
        self.assertIn("reconnecting", log.getvalue())

    def test_unrecovered_error_reports_message(self):
        for events in [(ERROR,), (ERROR, DONE), (ANSWER, ERROR, DONE)]:
            with self.subTest(events=events), self.assertRaisesRegex(RuntimeError, "stream disconnected"):
                parse(*events)

    def test_failed_turn_is_terminal(self):
        failure = {"type": "turn.failed", "error": {"message": "invalid model"}}
        with self.assertRaisesRegex(RuntimeError, "invalid model"):
            parse(ERROR, failure, ANSWER, DONE)

    def test_tool_use_still_rejected(self):
        tool = {"type": "item.started", "item": {"type": "command_execution"}}
        with self.assertRaisesRegex(RuntimeError, "Unexpected tool/item: command_execution"):
            parse(ERROR, tool, ANSWER, DONE)

    def test_incomplete_turn(self):
        with self.assertRaisesRegex(RuntimeError, "No complete Codex response"):
            parse(ANSWER)

    def test_nonzero_exit_overrides_answer(self):
        with self.assertRaisesRegex(RuntimeError, "status 1.*login required"):
            parse(ANSWER, DONE, status=1, stderr="login required")
