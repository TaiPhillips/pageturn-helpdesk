"""The website's backend: FastAPI, one process, host-agnostic (Render, Railway, … : `uvicorn backend.app:app`).

    POST /api/connect     token → session id (the token stays in this process's memory, inside a Modal client)
    POST /api/events      live stream of the session: status, start-up phases, engine log, idle warnings
    POST /api/start       start the GPU now (otherwise the first chat message starts it: lazy start)
    POST /api/chat        one help-desk turn, streamed (specialists, tool calls, answer, metrics)
    POST /api/arena       the same prompt on base + adapters, streamed side by side
    POST /api/prompt      the exact prompt the model reads after the chat template
    POST /api/keepalive   "Keep it running" (resets the idle timer)
    POST /api/settings    idle / tab-away minutes
    POST /api/gpus        engines running on the visitor's account;  POST /api/stop  stop one or all
    POST /api/disconnect  forget the session (and with it the token)

Every endpoint is POST with the session id in the `X-Session` header, so neither the token nor the session id
ever appears in a URL (URLs end up in access logs, browser history and Referer headers).
Streams are Server-Sent Events read with fetch(), not EventSource, for the same reason.

Run locally:  .venv/bin/uvicorn backend.app:app --reload          (real Modal: pastes your token in the page)
              A5_FAKE=1 .venv/bin/uvicorn backend.app:app --reload (no GPU: a fake engine, canned answers)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import chat as chatmod
from backend.redact import install as install_redaction
from backend.sessions import IDLE_CHOICES, TAB_AWAY_CHOICES, Registry, Subscriber
from backend.tools import DEFAULT_ORDERS
from engine.specs import VLLM

install_redaction()
log = logging.getLogger("a5.app")

FAKE = bool(os.environ.get("A5_FAKE"))
if FAKE:
    from backend import fake_engine as engine
else:
    from backend import modal_engine as engine

WEB = Path(__file__).resolve().parent.parent / "web"
SPEC = VLLM
MAX_TEXT = 4000
MAX_HISTORY_CHARS = 9000          # ≈ 2,500 tokens of history; --max-model-len is 4096
START_WAIT_S = 17 * 60          # longer than the engine's own 15-min deadline, so its error message wins

registry = Registry(engine)


@asynccontextmanager
async def lifespan(_app):
    registry.start_reaper()
    log.info("backend up (%s engine)", "FAKE" if FAKE else "Modal")
    yield
    registry.shutdown()


app = FastAPI(title="A5 help desk", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                               "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
                                               "base-uri 'none'; form-action 'none'")
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------------------------------------- helpers
async def _body(request: Request) -> dict:
    """Parse JSON by hand: FastAPI's automatic 422 errors echo the request body, and this body may hold a token."""
    try:
        data = json.loads(await request.body() or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(400, "the request body is not JSON") from None
    if not isinstance(data, dict):
        raise HTTPException(400, "the request body must be a JSON object")
    return data


def _session(request: Request):
    s = registry.get(request.headers.get("x-session"))
    if s is None:
        raise HTTPException(401, "unknown session: connect again with your Modal token")
    return s


def _sse(ev: dict) -> bytes:
    return f"data: {json.dumps(ev, default=str)}\n\n".encode()


def _stream_thread(work) -> StreamingResponse:
    """Run `work(emit)` in a thread and stream every event it emits. Ends with a 'done' or 'error' event."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def emit(ev):
        loop.call_soon_threadsafe(q.put_nowait, ev)

    def run():
        try:
            result = work(emit)
            emit({"type": "done", **(result or {})})
        except Exception as e:  # noqa: BLE001
            log.warning("stream failed: %s", e)
            emit({"type": "error", "message": _friendly(e)})
        finally:
            emit(None)

    threading.Thread(target=run, daemon=True).start()

    async def gen():
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), 15)
            except asyncio.TimeoutError:
                yield b": ping\n\n"          # keeps proxies from closing a quiet stream
                continue
            if ev is None:
                return
            yield _sse(ev)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})


def _friendly(e: Exception) -> str:
    name = type(e).__name__
    if name == "AuthenticationError":
        return "The engine refused our key (the backend restarted with a new secret?). Stop the GPU and start again."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Lost the connection to the engine. It may have stopped: check the status, then try again."
    if name == "BadRequestError":
        return f"The engine rejected the request: {str(e)[:300]}"
    return str(e)[:400] or name


def _trim(history: list) -> list:
    """Keep the newest turns that fit; never start on a tool message (it needs its assistant tool_calls)."""
    if not isinstance(history, list):
        return []
    out, size = [], 0
    for m in reversed(history):
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "tool"):
            continue
        size += len(json.dumps(m))
        if size > MAX_HISTORY_CHARS:
            break
        out.append(m)
    out.reverse()
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def _ensure_ready(s, emit) -> None:
    """Lazy start: the first message starts the GPU and waits (progress goes to the events stream)."""
    if s.state == "ready" and s.handle is not None:
        return
    emit({"type": "waiting", "text": "Starting your GPU first (about 2 min warm, 7 min the very first time)…"})
    s.start()
    if not s.wait_ready(START_WAIT_S):
        err = (s.error or {}).get("message") or f"the engine is {s.state}"
        raise RuntimeError(f"The GPU did not become ready: {err}")


# ---------------------------------------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/api/health")
def health():
    return {"ok": True, "engine": "fake" if FAKE else "modal", "sessions": len(registry.sessions)}


@app.get("/api/config")
def config():
    return {"fake": FAKE, "idle_choices": IDLE_CHOICES, "tab_away_choices": TAB_AWAY_CHOICES,
            "engine": SPEC.label, "base_model": SPEC.base_model, "served_name": SPEC.served_name,
            "adapters": SPEC.adapters, "orders": DEFAULT_ORDERS, "system_prompt": chatmod.SYSTEM_PROMPT,
            "tools": chatmod.TOOLS}


# ---------------------------------------------------------------------------------------------- session
@app.post("/api/connect")
async def connect(request: Request):
    b = await _body(request)
    tid, sec = str(b.get("token_id", "")).strip(), str(b.get("token_secret", "")).strip()
    idle = int(b.get("idle_minutes", 15)) if str(b.get("idle_minutes", 15)).isdigit() else 15
    away = int(b.get("tab_away_minutes", 60)) if str(b.get("tab_away_minutes", 60)).isdigit() else 60
    try:
        client, mapp = await asyncio.to_thread(engine.connect, tid, sec)
    except engine.EngineError as e:
        return JSONResponse({"ok": False, "kind": e.kind, "message": str(e)}, status_code=400)
    del tid, sec, b                                  # nothing below needs the token
    s = registry.create(client, mapp, SPEC, idle if idle in IDLE_CHOICES else 15,
                        away if away in TAB_AWAY_CHOICES else 60)
    s.start(attach_only=True)                        # reattach if an engine is already running on this account
    return {"ok": True, "sid": s.sid, "app_id": getattr(mapp, "app_id", "")}


@app.post("/api/events")
async def events(request: Request):
    s = _session(request)
    loop = asyncio.get_running_loop()
    sub = Subscriber(loop, asyncio.Queue())
    s.subscribers.append(sub)
    s.last_seen = s.clock()
    await sub.queue.put(s.snapshot())
    for line in s.log_lines[-200:]:
        await sub.queue.put(line)

    async def gen():
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    ev = await asyncio.wait_for(sub.queue.get(), 10)
                except asyncio.TimeoutError:
                    yield _sse(s.snapshot())       # heartbeat with the idle countdown
                    continue
                yield _sse(ev)
        finally:
            if sub in s.subscribers:
                s.subscribers.remove(sub)
            s.last_seen = s.clock()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


@app.post("/api/start")
async def start(request: Request):
    s = _session(request)
    s.touch(engine_used=False)
    s.start()
    return s.snapshot()


@app.post("/api/stop")
async def stop(request: Request):
    s = _session(request)
    b = await _body(request)
    target = b.get("sandbox_id")
    if target and (s.handle is None or target != s.handle.sandbox_id):
        # Terminate from the "Running GPUs" list: an engine this tab is not attached to.
        stopped = await asyncio.to_thread(engine.stop, s.client, s.app, str(target))
        return {"stopped": stopped}
    await asyncio.to_thread(s.stop, "stop button")
    return s.snapshot()


@app.post("/api/gpus")
async def gpus(request: Request):
    s = _session(request)
    return {"running": await asyncio.to_thread(engine.list_running, s.client, s.app)}


@app.post("/api/keepalive")
async def keepalive(request: Request):
    s = _session(request)
    s.touch(engine_used=False)
    return s.snapshot()


@app.post("/api/settings")
async def settings(request: Request):
    s = _session(request)
    b = await _body(request)
    if b.get("idle_minutes") in IDLE_CHOICES:
        s.idle_minutes = b["idle_minutes"]
    if b.get("tab_away_minutes") in TAB_AWAY_CHOICES:
        s.tab_away_minutes = b["tab_away_minutes"]
    s.touch(engine_used=False)
    s.emit(s.snapshot())
    return s.snapshot()


@app.post("/api/disconnect")
async def disconnect(request: Request):
    s = registry.get(request.headers.get("x-session"))
    if s:
        registry.drop(s.sid)
    return {"ok": True, "note": "the session and its Modal client were dropped; a running GPU keeps its timers "
                                "only in the sandbox (watchdog and hard cap)"}


# ---------------------------------------------------------------------------------------------- model calls
@app.post("/api/chat")
async def chat(request: Request):
    s = _session(request)
    b = await _body(request)
    text = str(b.get("text", ""))[:MAX_TEXT].strip()
    if not text:
        raise HTTPException(400, "empty message")
    model = b.get("model", "helpdesk")
    if model not in ("helpdesk", SPEC.served_name, *SPEC.adapters):
        raise HTTPException(400, "unknown model")
    temperature = min(max(float(b.get("temperature", 0.3)), 0.0), 1.5)
    db = b.get("db") if isinstance(b.get("db"), dict) else {"rev": 0, "orders": DEFAULT_ORDERS}
    history = _trim(b.get("history"))
    s.touch()

    def work(emit):
        t = time.perf_counter()
        _ensure_ready(s, emit)
        s.touch()
        new = chatmod.chat_turn(s.handle, history, text, db, emit, model=model, temperature=temperature)
        s.touch()
        return {"new_messages": new, "turn_ms": round((time.perf_counter() - t) * 1000)}

    return _stream_thread(work)


@app.post("/api/arena")
async def arena(request: Request):
    s = _session(request)
    b = await _body(request)
    prompt = str(b.get("prompt", ""))[:MAX_TEXT].strip()
    models = [m for m in b.get("models", []) if m in (SPEC.served_name, *SPEC.adapters)][:3]
    if not prompt or not models:
        raise HTTPException(400, "a prompt and at least one model are needed")
    together = bool(b.get("together", True))
    s.touch()

    def work(emit):
        _ensure_ready(s, emit)
        s.touch()
        t = time.perf_counter()
        chatmod.arena(s.handle, prompt, models, emit, together=together)
        s.touch()
        return {"wall_ms": round((time.perf_counter() - t) * 1000), "together": together}

    return _stream_thread(work)


@app.post("/api/prompt")
async def final_prompt(request: Request):
    s = _session(request)
    b = await _body(request)
    if s.state != "ready":
        raise HTTPException(409, "the engine is not running: the chat template is applied by the engine")
    s.touch()
    try:
        return await asyncio.to_thread(chatmod.final_prompt, s.handle, _trim(b.get("history")),
                                       str(b.get("text", ""))[:MAX_TEXT])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, _friendly(e)) from None
