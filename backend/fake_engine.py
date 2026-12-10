"""A stand-in for backend/modal_engine.py that needs no GPU and no Modal account (A5_FAKE=1, and the tests).

It has the same functions, emits the same start-up events (quickly), and serves a tiny OpenAI-compatible server on
127.0.0.1 that streams like vLLM does: text pieces, tool calls (when the request forces one or names an order),
the usage chunk, /tokenize and /detokenize. Its answers are canned: it exists to test the website's plumbing
(sessions, timers, SSE, the tool loop, metrics), never the model.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from backend.modal_engine import EngineError, EngineHandle, _classify  # noqa: F401 — same API as modal_engine

SPEED = float(os.environ.get("A5_FAKE_SPEED", "1"))   # 0 = instant start-up (tests)
_server_url: str | None = None
_running: dict[str, "FakeSandbox"] = {}               # token id → its one engine
_lock = threading.Lock()


class FakeClient:
    def __init__(self, token_id: str):
        self.token_id = token_id


class FakeApp:
    def __init__(self, token_id: str):
        self.app_id = "ap-fake-" + token_id[-4:]
        self.token_id = token_id


class FakeSandbox:
    _n = 0

    def __init__(self):
        FakeSandbox._n += 1
        self.object_id = f"sb-fake{FakeSandbox._n:04d}"
        self.exit_code: int | None = None

    def poll(self):
        return self.exit_code

    def terminate(self, wait: bool = False):
        self.exit_code = 0


# ---------------------------------------------------------------------------------------------- engine API
def connect(token_id: str, token_secret: str):
    if not (token_id.startswith("ak-") and token_secret.startswith("as-")):
        raise EngineError("auth", "A Modal token id starts with ak- and its secret with as-.")
    if "bad" in token_id:
        raise EngineError("auth", "Modal rejected this token (fake engine: ids containing 'bad' are rejected).")
    return FakeClient(token_id), FakeApp(token_id)


def _handle(sb: FakeSandbox, spec, reattached=False) -> EngineHandle:
    return EngineHandle(spec, sb.object_id, _ensure_server(), api_key="fake-key", reattached=reattached, sandbox=sb)


def find(client, app, spec):
    sb = _running.get(client.token_id)
    return _handle(sb, spec, reattached=True) if sb and sb.poll() is None else None


def _models_ready(handle) -> bool:
    return handle.sandbox.poll() is None


def wait_ready(handle, t0, on_event=None):
    if on_event:
        on_event({"type": "ready", "sandbox_id": handle.sandbox_id, "elapsed": round(time.monotonic() - t0, 1)})
    return handle


def start(client, app, spec, idle_minutes=15, on_event=None):
    t0 = time.monotonic()
    emit = on_event or (lambda e: None)
    sb = FakeSandbox()
    with _lock:
        _running[client.token_id] = sb
    steps = [("image", "Preparing the engine image", "", 0.3), ("container", "GPU container started", sb.object_id, 0.5),
             ("engine", "Starting vLLM", "", 0.5), ("weights", "Model weights loaded", "3.04 GiB", 1.0),
             ("graphs", "Capturing CUDA graphs", "", 0.6), ("memory", "Memory plan", "KV cache 179,392 tokens", 0.3),
             ("adapters", "Loading LoRA adapters", "intent", 0.3), ("adapters", "Loading LoRA adapters", "triage", 0.2),
             ("api", "API server up", "", 0.2)]
    for key, label, detail, wait in steps:
        time.sleep(wait * SPEED)
        if sb.poll() is not None:
            raise EngineError("exited", "The engine stopped during start-up (fake).")
        emit({"type": "log", "line": f"(fake) {label} {detail}".strip(), "harmless": False})
        if key == "engine":
            emit({"type": "log", "line": "(EngineCore) ERROR Cannot use FA version 2 is not supported", "harmless": True})
        emit({"type": "phase", "key": key, "label": label, "detail": detail, "elapsed": round(time.monotonic() - t0, 1)})
    return wait_ready(_handle(sb, spec), t0, on_event)


def ensure_running(client, app, spec, idle_minutes=15, on_event=None):
    h = find(client, app, spec)
    return h if h else start(client, app, spec, idle_minutes, on_event)


def list_running(client, app):
    sb = _running.get(client.token_id)
    return [{"id": sb.object_id, "engine": "vllm", "started": 0.0}] if sb and sb.poll() is None else []


def stop(client, app, sandbox_id=None):
    sb = _running.get(client.token_id)
    if sb and sb.poll() is None and (sandbox_id is None or sandbox_id == sb.object_id):
        sb.terminate()
        return [sb.object_id]
    return []


# ---------------------------------------------------------------------------------------------- fake vLLM server
def _reply_for(body: dict) -> dict:
    """Decide what the fake model says: {'text': ...} or {'tool': (name, args)}."""
    model, msgs = body.get("model"), body.get("messages") or []
    last = msgs[-1] if msgs else {}
    user = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")
    if model == "intent":
        return {"text": "track_order" if re.search(r"order|where|track", user, re.I) else "general_question"}
    if model == "triage":   # like the real adapter: its JSON only when its training system prompt switches it on
        if not any(m.get("role") == "system" and "SupportLM" in (m.get("content") or "") for m in msgs):
            return {"text": "I understand your concern. According to our policy, we will look into it."}
        return {"text": json.dumps({"emotion": "Frustrated" if "!" in user else "Neutral", "urgency": "Medium",
                                    "summary": user[:60], "next_action": "TRACK_ORDER",
                                    "suggested_reply": "Let me check that for you."})}
    tools, choice = body.get("tools"), body.get("tool_choice", "auto")
    if last.get("role") == "tool":
        r = json.loads(last.get("content") or "{}")
        if "error" in r:
            return {"text": f"Sorry, {r['error']}."}
        return {"text": f"Order {r.get('order_id')} is {r.get('status')}, going to {r.get('destination_region')} "
                        f"with {r.get('carrier')} ({r.get('as_of')})."}
    num = re.search(r"\b\d{3,6}\b", user)
    if tools and choice != "none" and (choice == "required" or num):
        return {"tool": ("lookup_order", {"order_id": int(num.group(0)) if num else 0})}
    earlier = [m.get("content") for m in msgs if m.get("role") == "user"]
    return {"text": f"(fake {model}) You said: {user[:80]}. I can see {len(earlier)} user message(s) so far."}


def _chunk(model, delta=None, finish=None, usage=None):
    ch = [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    return {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": ch, "usage": usage}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):   # quiet
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json({"data": [{"id": i} for i in ("qwen25", "intent", "triage")]})
        if self.path in ("/health", "/metrics"):
            return self._json({})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/tokenize":
            text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in body["messages"])
            return self._json({"tokens": [ord(c) for c in text + "<|im_start|>assistant\n"]})
        if self.path == "/detokenize":
            return self._json({"prompt": "".join(chr(t) for t in body["tokens"])})
        if self.path == "/v1/completions":
            return self._json({"choices": [{"text": "k"}]})
        if self.path != "/v1/chat/completions":
            return self._json({"error": "not found"}, 404)
        model, r = body.get("model"), _reply_for(body)
        if not body.get("stream"):
            return self._json({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": r.get("text", "")}}],
                               "usage": {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        time.sleep(0.05 * SPEED)                     # "TTFT"
        if "tool" in r:
            name, args = r["tool"]
            send(_chunk(model, {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call_fake1", "type": "function", "function": {"name": name, "arguments": ""}}]}))
            for piece in (json.dumps(args)[:8], json.dumps(args)[8:]):
                time.sleep(0.01 * SPEED)
                send(_chunk(model, {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}))
            n, finish = 12, "tool_calls"
        else:
            words = re.findall(r"\S+\s*", r["text"])[: body.get("max_tokens") or 300]
            for w in words:
                time.sleep(0.01 * SPEED)
                send(_chunk(model, {"content": w}))
            n, finish = max(len(words), 1), "stop"
        send(_chunk(model, {}, finish))
        send(_chunk(model, usage={"prompt_tokens": 120, "completion_tokens": n, "total_tokens": 120 + n,
                                  "prompt_tokens_details": {"cached_tokens": 96}}))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def _ensure_server() -> str:
    global _server_url
    with _lock:
        if _server_url is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True, name="fake-vllm").start()
            _server_url = f"http://127.0.0.1:{port}"
    return _server_url
