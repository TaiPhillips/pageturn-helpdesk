"""The backend's whole conversation with Modal (plan steps 1–4 and 7, layer 1).

    connect()          token → Modal client + app namespace          (cheap; validates the token)
    find()             is this visitor's engine already running?      (reattach: refresh, 2nd tab, backend restart)
    start()            create the GPU sandbox, stream progress, wait until READY
    ensure_running()   find(), else start()                           (what the first chat message calls)
    list_running()     every engine sandbox on the visitor's account  ("Running GPUs" list)
    stop()             terminate one or all of them

It is synchronous on purpose (Modal's sync API, plain threads), so you can step through it in a debugger. The web
layer (step 5) will call it from a thread pool.

Debugging: set A5_DEBUG=1 to log every phase and the engine's log lines (tokens are always redacted, and the API key
is never part of a log line or a repr).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import modal
import requests

from engine.specs import CACHE_MOUNT, EngineSpec

log = logging.getLogger("a5.modal_engine")
DEBUG = bool(os.environ.get("A5_DEBUG"))

APP_NAME = "a5-helpdesk"               # the app namespace created in the VISITOR's account
VOLUME_NAME = "a5-hf-cache"            # weights + compile cache (spike E3c: it survives the sandbox)
HARD_TIMEOUT_S = 3 * 60 * 60           # stop layer 3: Modal ends the sandbox after 3 h whatever happens
START_TIMEOUT_S = 15 * 60              # cold start measured at 7 min 15 s; give it room before calling it failed
ROLE_TAG = "a5-engine"

Event = dict
OnEvent = Callable[[Event], None]


# ---------------------------------------------------------------------------------------------- errors
class EngineError(Exception):
    """An error the visitor can act on. `kind` lets the UI pick a message and a fix-it hint."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind   # auth | billing | gpu | build | start_timeout | exited | modal


def _classify(e: Exception) -> EngineError:
    """Turn a Modal exception into something the visitor can act on.
    Tested: a fake token → AuthError("Token not found") (spike E1). The exception for billing
    errors is not tested yet, so we match on the message."""
    if isinstance(e, EngineError):
        return e
    text = str(e)
    low = text.lower()
    if isinstance(e, modal.exception.AuthError) or "token not found" in low:
        return EngineError("auth", "Modal rejected this token. Check that the token id (ak-…) and secret (as-…) "
                                   "belong together, and that the token was not deleted.")
    if any(w in low for w in ("payment", "billing", "credit", "spend limit", "spending limit")):
        return EngineError("billing", "Modal will not start a machine on this account: it needs a payment method "
                                      "or has no credit left. Open modal.com/settings, add a payment method under "
                                      "Usage and Billing, or raise your spend limit. Then try again.")
    if isinstance(e, modal.exception.ImageBuildError):
        return EngineError("build", f"Building the engine image failed: {text[:300]}")
    if isinstance(e, modal.exception.ResourceExhaustedError) or "gpu" in low and "unavailable" in low:
        return EngineError("gpu", "Modal has no free T4 right now. Wait a minute and try again.")
    return EngineError("modal", f"Modal said: {text[:300]}")


# ---------------------------------------------------------------------------------------------- API key
def _server_secret() -> bytes:
    """One secret for the whole website (a Railway env var), never a visitor's token. If it is missing (local dev),
    a random one per process is used: then a backend restart cannot reach a running engine and replaces it."""
    s = os.environ.get("A5_SERVER_SECRET")
    if not s:
        if not getattr(_server_secret, "_warned", False):
            log.warning("A5_SERVER_SECRET is not set: using a per-process secret (reattach after restart will fail)")
            _server_secret._warned = True
            _server_secret._fallback = secrets.token_bytes(32)
        return _server_secret._fallback
    return s.encode()


def api_key_for(nonce: str) -> str:
    """The engine's --api-key, derived, not stored (decision 2 of spike run 2).
    The nonce is a random tag on the sandbox, so after a backend restart we read the tag and recompute the key.
    The nonce alone is useless without the server secret."""
    digest = hmac.new(_server_secret(), nonce.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


# ---------------------------------------------------------------------------------------------- handle
@dataclass
class EngineHandle:
    """A running engine. Everything the chat code needs to call it."""
    spec: EngineSpec
    sandbox_id: str
    url: str
    api_key: str = field(repr=False)            # never in a repr, a log line or an error message
    started_at: float = field(default_factory=time.time)
    reattached: bool = False
    sandbox: modal.Sandbox | None = field(default=None, repr=False)
    log_tail: deque = field(default_factory=lambda: deque(maxlen=300), repr=False)

    @property
    def openai_base_url(self) -> str:
        return f"{self.url}/v1"

    def auth_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def is_running(self) -> bool:
        return self.sandbox is not None and self.sandbox.poll() is None


# ---------------------------------------------------------------------------------------------- connect
def connect(token_id: str, token_secret: str) -> tuple[modal.Client, modal.App]:
    """Plan step 1. Validates the token with one cheap call; creates the app namespace in the visitor's account.
    The token lives only in the returned client object (memory); nothing is written anywhere."""
    if not (token_id.startswith("ak-") and token_secret.startswith("as-")):
        raise EngineError("auth", "A Modal token id starts with ak- and its secret with as-.")
    try:
        client = modal.Client.from_credentials(token_id, token_secret)
        app = modal.App.lookup(APP_NAME, create_if_missing=True, client=client)
    except Exception as e:  # noqa: BLE001 — every Modal failure becomes an EngineError
        raise _classify(e) from None
    log.info("connected: app %s", app.app_id)
    return client, app


# ---------------------------------------------------------------------------------------------- find / list
def _sandbox_name(spec: EngineSpec) -> str:
    return f"{spec.key}-engine"     # unique within the app → one engine per visitor account per engine type


def find(client: modal.Client, app: modal.App, spec: EngineSpec) -> EngineHandle | None:
    """Plan step 2: reattach. Tested in spike E8 (from a brand-new process)."""
    try:
        sb = modal.Sandbox.from_name(APP_NAME, _sandbox_name(spec), client=client)
    except modal.exception.NotFoundError:
        return None
    except Exception as e:  # noqa: BLE001
        raise _classify(e) from None
    if sb.poll() is not None:
        return None
    nonce = (sb.get_tags() or {}).get("nonce")
    if not nonce:
        log.info("found %s but it has no nonce tag; it cannot be reached and will be replaced", sb.object_id)
        sb.terminate()
        return None
    url = sb.tunnels()[spec.port].url
    handle = EngineHandle(spec, sb.object_id, url, api_key_for(nonce), reattached=True, sandbox=sb)
    if not _models_ready(handle):
        # Reachable but the key does not match (the server secret changed) or it is still starting.
        if _key_rejected(handle):
            log.info("reattach %s: key rejected (server secret changed?); replacing it", sb.object_id)
            sb.terminate()
            return None
    log.info("reattached %s", sb.object_id)
    return handle


def list_running(client: modal.Client, app: modal.App) -> list[dict]:
    """The 'Running GPUs on your account' list. Spike E7: list by tag works."""
    out = []
    for sb in modal.Sandbox.list(app_id=app.app_id, tags={"role": ROLE_TAG}, client=client):
        tags = sb.get_tags() or {}
        out.append({"id": sb.object_id, "engine": tags.get("engine", "?"), "started": float(tags.get("started", 0))})
    return out


# ---------------------------------------------------------------------------------------------- start
def _emit(on_event: OnEvent | None, event: Event) -> None:
    if DEBUG and event.get("type") != "log":
        log.info("event %s", event)
    if on_event:
        try:
            on_event(event)
        except Exception:  # noqa: BLE001 — a broken listener must never break the engine
            log.exception("on_event listener failed")


def _pump(handle: EngineHandle, t0: float, on_event: OnEvent | None) -> None:
    """Read the sandbox's stdout (chunks, not lines: spike finding) and turn lines into phase events.
    Lecture link: the same lines the lab's cell 6 parses from /content/vllm.log."""
    spec, seen, buf = handle.spec, set(), ""
    try:
        for chunk in handle.sandbox.stdout:
            buf += chunk
            *lines, buf = buf.replace("\r", "\n").split("\n")
            for line in lines:
                if not line.strip():
                    continue
                handle.log_tail.append(line)
                harmless = spec.is_harmless(line)
                if DEBUG:
                    log.info("engine | %s", line[:240])
                _emit(on_event, {"type": "log", "line": line[:500], "harmless": harmless})
                for ph in spec.phases:
                    detail = ph.match(line)
                    if detail is None:
                        continue
                    key = ph.key if ph.key != "adapters" else f"adapters:{detail}"
                    if key not in seen:
                        seen.add(key)
                        _emit(on_event, {"type": "phase", "key": ph.key, "label": ph.label, "detail": detail,
                                         "elapsed": round(time.monotonic() - t0, 1)})
    except Exception as e:  # noqa: BLE001 — the stream ends when the sandbox ends
        log.debug("stdout pump ended: %s", e)


def _models_ready(handle: EngineHandle) -> bool:
    """READY = /v1/models lists the base model and every adapter (the port opens before the adapters load)."""
    try:
        r = requests.get(f"{handle.url}/v1/models", headers=handle.auth_headers(), timeout=10)
        if not r.ok:
            return False
        ids = {m["id"] for m in r.json().get("data", [])}
        return {handle.spec.served_name, *handle.spec.adapters} <= ids
    except requests.RequestException:
        return False


def _key_rejected(handle: EngineHandle) -> bool:
    try:
        return requests.get(f"{handle.url}/v1/models", headers=handle.auth_headers(), timeout=10).status_code == 401
    except requests.RequestException:
        return False


def start(client: modal.Client, app: modal.App, spec: EngineSpec, idle_minutes: float = 15,
          on_event: OnEvent | None = None) -> EngineHandle:
    """Plan steps 3–4: create the GPU sandbox and wait until READY, emitting progress events.
    Measured: cold 7 min 15 s (first image build 2.5 min), warm 3 min 0 s."""
    t0 = time.monotonic()
    nonce = secrets.token_urlsafe(16)
    _emit(on_event, {"type": "phase", "key": "image", "label": "Preparing the engine image", "detail": "",
                     "elapsed": 0.0})
    try:
        image = spec.image()
        cache = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, client=client)
        sb = modal.Sandbox.create(
            *spec.command(api_key_for(nonce), idle_minutes),
            app=app, name=_sandbox_name(spec), image=image, gpu=spec.gpu,
            tags={"role": ROLE_TAG, "engine": spec.key, "nonce": nonce, "started": str(int(time.time()))},
            volumes={CACHE_MOUNT: cache}, encrypted_ports=[spec.port], timeout=HARD_TIMEOUT_S, client=client)
    except modal.exception.AlreadyExistsError:
        # Another tab or request created it a moment ago: use that one instead of a second GPU.
        handle = find(client, app, spec)
        if handle:
            return wait_ready(handle, t0, on_event)
        raise EngineError("modal", "An engine with this name exists but could not be reached. Stop it and retry.")
    except Exception as e:  # noqa: BLE001
        raise _classify(e) from None

    _emit(on_event, {"type": "phase", "key": "container", "label": "GPU container started",
                     "detail": sb.object_id, "elapsed": round(time.monotonic() - t0, 1)})
    handle = EngineHandle(spec, sb.object_id, url="", api_key=api_key_for(nonce), sandbox=sb)
    threading.Thread(target=_pump, args=(handle, t0, on_event), daemon=True, name=f"pump-{sb.object_id}").start()
    try:
        return wait_ready(handle, t0, on_event)
    except EngineError:
        sb.terminate()       # never leave a half-started GPU billing
        raise


def wait_ready(handle: EngineHandle, t0: float, on_event: OnEvent | None = None) -> EngineHandle:
    """Poll the engine itself through its tunnel until it answers (and lists the adapters).
    Not Modal's TCP readiness probe: in testing it never turned ready for a vLLM cold start whose port opened
    after ~6 minutes, and an engine can open its port before its adapters are loaded."""
    sb, deadline = handle.sandbox, t0 + START_TIMEOUT_S
    if not handle.url:
        try:
            handle.url = sb.tunnels(timeout=300)[handle.spec.port].url
        except Exception as e:  # noqa: BLE001
            if sb.poll() is not None:
                raise _exited(handle) from None
            raise EngineError("start_timeout", f"Modal did not open the tunnel to the engine ({e}).") from None
    while not _models_ready(handle):
        if sb.poll() is not None:
            raise _exited(handle)
        if time.monotonic() > deadline:
            raise EngineError("start_timeout", "The engine did not become ready in time.")
        time.sleep(3)
    _emit(on_event, {"type": "ready", "sandbox_id": handle.sandbox_id,
                     "elapsed": round(time.monotonic() - t0, 1)})
    log.info("READY %s after %.0fs", handle.sandbox_id, time.monotonic() - t0)
    return handle


def _exited(handle: EngineHandle) -> EngineError:
    tail = [l for l in handle.log_tail if not handle.spec.is_harmless(l)][-12:]
    return EngineError("exited", f"The engine stopped during start-up (exit code {handle.sandbox.poll()}). "
                                 "Last log lines:\n" + "\n".join(tail))


def ensure_running(client: modal.Client, app: modal.App, spec: EngineSpec, idle_minutes: float = 15,
                   on_event: OnEvent | None = None) -> EngineHandle:
    """What the first chat message calls (lazy start): reuse a running engine, else start one."""
    handle = find(client, app, spec)
    if handle:
        t0 = time.monotonic()
        _emit(on_event, {"type": "phase", "key": "reattach", "label": "Found your running engine",
                         "detail": handle.sandbox_id, "elapsed": 0.0})
        return handle if _models_ready(handle) else wait_ready(handle, t0, on_event)
    return start(client, app, spec, idle_minutes, on_event)


# ---------------------------------------------------------------------------------------------- stop
def stop(client: modal.Client, app: modal.App, sandbox_id: str | None = None) -> list[str]:
    """Stop one engine (by id) or every engine of ours on the account. Returns the ids stopped.
    Spike E7: terminate(wait=True) → exit code; the account then shows 0 containers."""
    stopped = []
    for sb in modal.Sandbox.list(app_id=app.app_id, tags={"role": ROLE_TAG}, client=client):
        if sandbox_id and sb.object_id != sandbox_id:
            continue
        sb.terminate(wait=True)
        stopped.append(sb.object_id)
    log.info("stopped %s", stopped)
    return stopped
