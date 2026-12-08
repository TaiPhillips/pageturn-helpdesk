"""Step 1 tests that need no GPU and no Modal account.  Run:  .venv/bin/python -m unittest -v tests.test_step1

The log lines below are copied from spike run 1 (a real vLLM 0.33.0 start on a T4).
"""

import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("A5_SERVER_SECRET", "test-secret")

import modal  # noqa: E402

from backend import modal_engine as me  # noqa: E402
from backend.redact import RedactFilter, redact  # noqa: E402
from engine.specs import VLLM  # noqa: E402

REAL_LINES = {
    "engine": "[watchdog 03:05:15] starting engine: vllm serve ... (idle stop after 3 min)",
    "weights": "(EngineCore pid=96) INFO 12-08 03:07:22 [model_runner.py:428] Model loading took 3.04 GiB memory and 30.419194 seconds",
    "compile": "(EngineCore pid=96) INFO 12-08 03:07:59 [backends.py:417] [backbone] Compiling a graph for compile range (1, 2048) takes 13.98 s",
    "memory": "(EngineCore pid=96) INFO 12-08 03:09:18 [kv_cache_utils.py:1147] GPU KV cache size: 172,528 tokens, Maximum concurrency for 4,096 tokens per request: 42.12x",
    "graphs": "Capturing CUDA graphs (PIECEWISE):   0%|          | 0/22 [00:00<?, ?it/s]",
    "adapters": "(APIServer pid=4) INFO 12-08 03:09:51 [serving.py:229] Loaded new LoRA adapter: name 'intent', path 'mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned'",
    "api": "(APIServer pid=4) INFO:     Application startup complete.",
}
HARMLESS = [
    "(EngineCore pid=96) ERROR 12-08 03:06:52 [fa_utils.py:212] Cannot use FA version 2 is not supported due to FA2 is only supported on devices with compute capability >= 8",
    "(APIServer pid=4) WARNING 12-08 03:06:20 [model.py:2516] Casting torch.bfloat16 to torch.float16.",
    "(EngineCore pid=96) WARNING 12-08 03:07:17 [utils.py:333] Attempted to load weight embed_tokens.weight with dtype torch.bfloat16 into parameter with dtype torch.float16",
    "Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.",
]


class TestProgressParser(unittest.TestCase):
    def test_each_phase_matches_its_real_line(self):
        for key, line in REAL_LINES.items():
            hits = [p.key for p in VLLM.phases if p.match(line) is not None]
            self.assertEqual(hits, [key], f"{key}: {line}")

    def test_details(self):
        get = {p.key: p for p in VLLM.phases}
        self.assertEqual(get["weights"].match(REAL_LINES["weights"]), "3.04 GiB")
        self.assertEqual(get["memory"].match(REAL_LINES["memory"]), "KV cache 172,528 tokens")
        self.assertEqual(get["adapters"].match(REAL_LINES["adapters"]), "intent")

    def test_harmless_lines_are_recognised(self):
        for line in HARMLESS:
            self.assertTrue(VLLM.is_harmless(line), line)
        for line in REAL_LINES.values():
            self.assertFalse(VLLM.is_harmless(line), line)


class TestCommandAndKey(unittest.TestCase):
    def test_command_runs_watchdog_and_ends_with_key(self):
        cmd = VLLM.command("KEY123", 15)
        self.assertEqual(cmd[:2], ["python", "/app/watchdog.py"])
        self.assertIn("--", cmd)
        self.assertEqual(cmd[-1], "--api-key=KEY123")
        # A urlsafe-base64 key starts with "-" about 1 time in 64: it must stay the flag's value, not look like a flag.
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--api-key")
        self.assertEqual(p.parse_known_args(VLLM.command("-Ab_c", 15)[7:])[0].api_key, "-Ab_c")
        self.assertIn("--max-loras", cmd)

    def test_key_is_derived_and_depends_on_secret(self):
        a = me.api_key_for("nonce-1")
        self.assertEqual(a, me.api_key_for("nonce-1"))          # recomputable after a restart
        self.assertNotEqual(a, me.api_key_for("nonce-2"))
        old = os.environ["A5_SERVER_SECRET"]
        os.environ["A5_SERVER_SECRET"] = "another-secret"
        try:
            self.assertNotEqual(a, me.api_key_for("nonce-1"))   # secret changed → key changes → engine replaced
        finally:
            os.environ["A5_SERVER_SECRET"] = old

    def test_handle_repr_hides_key(self):
        h = me.EngineHandle(VLLM, "sb-x", "https://x", api_key="SUPER-SECRET-KEY")
        self.assertNotIn("SUPER-SECRET-KEY", repr(h))


class TestErrors(unittest.TestCase):
    def test_malformed_token_rejected_without_network(self):
        with self.assertRaises(me.EngineError) as cm:
            me.connect("not-a-token", "nope")
        self.assertEqual(cm.exception.kind, "auth")

    def test_classify(self):
        self.assertEqual(me._classify(modal.exception.AuthError("Token not found")).kind, "auth")
        self.assertEqual(me._classify(Exception("Workspace needs a payment method")).kind, "billing")
        self.assertEqual(me._classify(Exception("something else")).kind, "modal")


class TestRedaction(unittest.TestCase):
    def test_redact(self):
        s = redact("id ak-AbCdEf123456 secret as-ZyXw987654_ab end")
        self.assertNotIn("AbCdEf123456", s)
        self.assertNotIn("ZyXw987654", s)
        self.assertIn("ak-<redacted>", s)

    def test_filter_on_logger(self):
        rec = logging.LogRecord("x", logging.INFO, __file__, 1, "token %s", ("as-SECRETSECRET1",), None)
        RedactFilter().filter(rec)
        self.assertNotIn("SECRETSECRET1", rec.getMessage())


class TestWatchdog(unittest.TestCase):
    """Layer 2 locally: a fake /metrics whose counters never change → the watchdog stops the 'engine'."""

    def test_idle_stop(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "metrics").write_text('vllm:request_success_total{a="b"} 3.0\nvllm:num_requests_running 0.0\n')
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            t = time.monotonic()
            p = subprocess.run([sys.executable, str(ROOT / "engine" / "watchdog.py"), "--idle-minutes", "0.05",
                                "--check-seconds", "0.5", "--port", str(port), "--",
                                sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                                "--directory", d],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0)
            self.assertIn("stopping engine: idle", p.stdout)
            self.assertLess(time.monotonic() - t, 30)


if __name__ == "__main__":
    unittest.main()
