"""CPU-only checks for the benchmark's user-visible token counter."""
import io
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

SPEED = runpy.run_path(str(Path(__file__).resolve().parents[1] / "glimmer-speed.py"))


def event(**fields):
    return b"data: " + json.dumps(fields).encode() + b"\n"


class DisplayTest(unittest.TestCase):
    def test_retokenizes_only_visible_text_after_timing_stops(self):
        stream = (
            event(choices=[dict(delta=dict(reasoning_content="fixture"))])
            + event(choices=[dict(delta=dict(content="visible"))])
            + event(choices=[dict(delta=dict(content=" π"), finish_reason="stop")])
            + event(choices=[], timings=dict(predicted_n=9, predicted_ms=100))
            + b"data: [DONE]\n"
        )

        def reply(request, timeout):
            if request.full_url.endswith("/tokenize"):
                self.assertEqual(json.loads(request.data), dict(content="visible π", add_special=False,
                                                               parse_special=False))
                return io.BytesIO(b'{"tokens":[1,2]}')
            return io.BytesIO(stream)

        with patch("urllib.request.urlopen", side_effect=reply), patch("time.monotonic", side_effect=[1, 1.75, 3]):
            text, stats = SPEED["query"](8090, "test", 10, stream=True, visible_rate=True)
        self.assertEqual(text, "visible π")
        self.assertEqual(stats["first_visible_s"], 0.75)
        self.assertEqual(stats["visible_per_second"], 1)
        self.assertEqual(stats["visible_tokens"], 2)
        self.assertEqual(stats["predicted_n"], 9)

    def test_empty_answer(self):
        with patch("urllib.request.urlopen") as request:
            self.assertEqual(SPEED["count_visible"](8090, ""), 0)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
