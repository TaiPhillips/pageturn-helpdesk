"""End-to-end check of backend/modal_engine.py on a real T4 (costs GPU time: ~3 min warm ≈ $0.06).

    .venv/bin/python scripts/engine_smoke.py

1. connect() with your token (env MODAL_TOKEN_ID/SECRET, else the active ~/.modal.toml profile)
2. ensure_running(): starts the engine, printing each progress event as the website will receive it
3. find() again: must reattach to the same sandbox, with a working derived API key
4. list_running(), then stop(); then list_running() must be empty

A5_SERVER_SECRET is set to a fixed test value here so step 3 can recompute the key.
"""

import os
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("A5_SERVER_SECRET", "smoke-test-secret")

from backend import modal_engine as me  # noqa: E402
from backend.redact import install  # noqa: E402
from engine.specs import VLLM  # noqa: E402

install()
T0 = time.monotonic()


def token() -> tuple[str, str]:
    tid, sec = os.environ.get("MODAL_TOKEN_ID"), os.environ.get("MODAL_TOKEN_SECRET")
    if tid and sec:
        return tid, sec
    cfg = tomllib.loads((Path.home() / ".modal.toml").read_text())
    p = next(v for v in cfg.values() if isinstance(v, dict) and v.get("active"))
    return p["token_id"], p["token_secret"]


def show(ev: dict) -> None:
    if ev["type"] == "log":
        return   # the website shows these in the debug panel; too noisy here
    print(f"  +{time.monotonic() - T0:6.1f}s  {ev}", flush=True)


client = app = None
try:
    client, app = me.connect(*token())
    print("1. connected:", app.app_id)

    h = me.ensure_running(client, app, VLLM, idle_minutes=5, on_event=show)
    print("2. ready:", h, "\n   url:", h.url)

    h2 = me.find(client, app, VLLM)
    assert h2 and h2.sandbox_id == h.sandbox_id, "reattach did not find the same sandbox"
    assert me._models_ready(h2), "derived API key was rejected after reattach"
    print("3. reattached:", h2.sandbox_id, "(derived key accepted)")

    print("4. running:", me.list_running(client, app))
finally:
    if client:
        print("   stopped:", me.stop(client, app))
        print("   running after stop:", me.list_running(client, app))
