"""Visitor sessions and the timers that stop GPUs (plan steps 2 and 7).

One Session per browser tab that connected with a token. It holds, in memory only:
  - the Modal client built from the visitor's token (the token itself is not kept anywhere else),
  - the engine handle once the GPU is up,
  - the timers: idle (default 15 min, 10–180) and tab-away (default 60 min).

State machine:

    idle ──start──► starting ──READY──► ready ──stop/idle/tab-away──► stopping ──► stopped
                       │                  │                                         │
                       └──error──► error  └──engine gone (other tab, watchdog)──► stopped ──start──► starting …

Stop layers handled here (layer 1): the Stop button, the idle timer with a 2-minute warning, the tab-away timer
(no live event stream for N minutes), and the "Running GPUs" list. Layer 2 (watchdog in the sandbox) and layer 3
(Modal timeout=) need nothing from this file, except that a visitor who presses "Keep it running" must also keep
the watchdog happy: the reaper sends the engine a 1-token request before the watchdog's own idle limit.

All timing goes through `clock`, so the tests can move time forward without waiting.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from engine.specs import EngineSpec

log = logging.getLogger("a5.sessions")

IDLE_CHOICES = (10, 15, 30, 60, 120, 180)       # 10 to 180 minutes
TAB_AWAY_CHOICES = (5, 15, 30, 60, 120, 180)
WARN_BEFORE_S = 120                              # "Your GPU stops in 2:00 — Keep it running"
WATCHDOG_EXTRA_MIN = 5                           # watchdog idle = idle + 5: it only fires if this backend is gone
GC_AFTER_S = 60 * 60                             # forget a stopped session with no open tab after 1 h
MAX_SESSIONS = 300


@dataclass
class Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue


@dataclass
class Session:
    sid: str
    client: object = field(repr=False)          # modal.Client: the only place the token lives
    app: object = field(repr=False)
    spec: EngineSpec
    engine: object = field(repr=False)          # backend.modal_engine, or backend.fake_engine in tests
    clock: Callable[[], float] = time.monotonic
    idle_minutes: int = 15
    tab_away_minutes: int = 60

    state: str = "idle"
    reason: str = ""
    error: dict | None = None
    handle: object = None
    phases: list = field(default_factory=list)
    log_lines: list = field(default_factory=list)
    started_wall: float | None = None
    watchdog_idle_minutes: float | None = None
    last_activity: float = 0.0
    last_engine_touch: float = 0.0
    last_seen: float = 0.0                       # last moment a tab had the event stream open
    warned: bool = False
    stop_requested: bool = False
    attaching: bool = False                      # the "is an engine already running?" check is in progress
    start_after_attach: bool = False             # a message arrived during that check: start if none is found
    subscribers: list = field(default_factory=list)
    ready_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self):
        now = self.clock()
        self.last_activity = self.last_engine_touch = self.last_seen = now

    # ------------------------------------------------------------------ events
    def emit(self, ev: dict) -> None:
        if ev.get("type") == "phase":
            self.phases.append(ev)
        elif ev.get("type") == "log":
            self.log_lines.append(ev)
            del self.log_lines[:-400]
        for s in list(self.subscribers):
            try:
                s.loop.call_soon_threadsafe(s.queue.put_nowait, ev)
            except RuntimeError:          # the subscriber's loop is closed
                self.subscribers.remove(s)

    def snapshot(self) -> dict:
        now = self.clock()
        idle_left = None
        if self.state == "ready":
            idle_left = max(0, round(self.idle_minutes * 60 - (now - self.last_activity)))
        return {"type": "status", "state": self.state, "reason": self.reason, "error": self.error,
                "sandbox_id": getattr(self.handle, "sandbox_id", None),
                "reattached": getattr(self.handle, "reattached", False),
                "idle_minutes": self.idle_minutes, "tab_away_minutes": self.tab_away_minutes,
                "idle_left_s": idle_left, "phases": self.phases,
                "engine": self.spec.key, "base_model": self.spec.base_model,
                "models": [self.spec.served_name, *self.spec.adapters]}

    def _set(self, state: str, reason: str = "") -> None:
        self.state, self.reason = state, reason
        log.info("session %s… → %s %s", self.sid[:6], state, reason)
        self.emit(self.snapshot())

    def touch(self, engine_used: bool = True) -> None:
        """Any visitor action resets the idle timer (and hides the 2-minute warning)."""
        now = self.clock()
        self.last_activity = now
        if engine_used:
            self.last_engine_touch = now
        if self.warned:
            self.warned = False
            self.emit({"type": "idle_warning_cleared"})

    # ------------------------------------------------------------------ start
    def start(self, attach_only: bool = False) -> None:
        """Start (or reattach to) the engine in a background thread. Safe to call many times."""
        with self.lock:
            if self.state in ("starting", "ready"):
                if self.attaching and not attach_only:
                    self.start_after_attach = True
                return
            self.stop_requested = False
            self.attaching, self.start_after_attach = attach_only, False
            self.error, self.phases = None, []
            self.ready_event.clear()
            self._set("starting", "looking for your engine" if attach_only else "starting the GPU")
        threading.Thread(target=self._run_start, args=(attach_only,), daemon=True,
                         name=f"start-{self.sid[:6]}").start()

    def _run_start(self, attach_only: bool) -> None:
        eng = self.engine
        try:
            if attach_only:
                handle = eng.find(self.client, self.app, self.spec)
                if handle is None:
                    with self.lock:
                        self.attaching = False
                        if not self.start_after_attach:
                            self._set("idle", "no engine running yet: it starts with your first message")
                            return
                    attach_only = False          # a message is waiting: start the GPU now
            if attach_only:
                self.emit({"type": "phase", "key": "reattach", "label": "Found your running engine",
                           "detail": handle.sandbox_id, "elapsed": 0.0})
                if not eng._models_ready(handle):
                    handle = eng.wait_ready(handle, time.monotonic(), self.emit)
            else:
                self.attaching = False
                self.watchdog_idle_minutes = self.idle_minutes + WATCHDOG_EXTRA_MIN
                handle = eng.ensure_running(self.client, self.app, self.spec,
                                            idle_minutes=self.watchdog_idle_minutes, on_event=self.emit)
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.attaching = False
                if self.stop_requested:
                    self._set("stopped", "stopped during start-up")
                else:
                    err = e if isinstance(e, eng.EngineError) else eng._classify(e)
                    self.error = {"kind": err.kind, "message": str(err)}
                    self._set("error", err.kind)
                self.ready_event.set()       # wake every waiting request now; wait_ready() checks the state
            return
        with self.lock:
            self.attaching = False
            if self.stop_requested:            # Stop was pressed while we were starting
                self._stop_engine(handle.sandbox_id)
                self._set("stopped", "stopped during start-up")
                self.ready_event.set()
                return
            self.handle = handle
            self.started_wall = time.time()
            if self.watchdog_idle_minutes is None:   # reattached: we do not know its watchdog setting
                self.watchdog_idle_minutes = min(IDLE_CHOICES) + WATCHDOG_EXTRA_MIN
            self.touch()
            self.ready_event.set()
            self._set("ready", "reattached to your running engine" if handle.reattached else "engine ready")

    def wait_ready(self, timeout: float) -> bool:
        return self.ready_event.wait(timeout) and self.state == "ready"

    # ------------------------------------------------------------------ stop
    def _stop_engine(self, sandbox_id: str | None) -> list:
        try:
            return self.engine.stop(self.client, self.app, sandbox_id)
        except Exception as e:  # noqa: BLE001
            log.warning("stop failed: %s", e)
            self.emit({"type": "warning", "text": f"Stopping failed: {e}. Use the Running GPUs list or "
                                                  "modal.com to make sure it is stopped."})
            return []

    def stop(self, reason: str = "stop button") -> None:
        with self.lock:
            if self.state == "starting":
                self.stop_requested = True
                self._set("stopping", reason)
                sid = None                       # no handle yet: stop every engine of ours on the account
            elif self.state == "ready":
                self._set("stopping", reason)
                sid = self.handle.sandbox_id
            else:
                return
            self.ready_event.clear()
        stopped = self._stop_engine(sid)
        with self.lock:
            self.handle = None
            self.warned = False
            if self.state != "stopped":
                self._set("stopped", reason)
            self.emit({"type": "stopped", "reason": reason, "sandboxes": stopped})

    # ------------------------------------------------------------------ timers (called by the reaper)
    def tick(self) -> None:
        now = self.clock()
        if self.subscribers:
            self.last_seen = now
        if self.state not in ("starting", "ready"):
            return
        # Tab-away: no tab has had the event stream open for N minutes.
        if not self.subscribers and now - self.last_seen >= self.tab_away_minutes * 60:
            threading.Thread(target=self.stop, args=(f"no open tab for {self.tab_away_minutes} min",),
                             daemon=True).start()
            return
        if self.state != "ready":
            return
        # Did the engine end on its own (watchdog, Modal timeout, another tab pressed Stop)?
        if self.handle is not None and not self.handle.is_running():
            with self.lock:
                self.handle = None
                self.ready_event.clear()
                self._set("stopped", "the engine stopped outside this tab (another tab, the watchdog or Modal)")
            return
        left = self.idle_minutes * 60 - (now - self.last_activity)
        if left <= 0:
            threading.Thread(target=self.stop, args=(f"idle for {self.idle_minutes} min",), daemon=True).start()
            return
        if left <= WARN_BEFORE_S and not self.warned:
            self.warned = True
            self.emit({"type": "idle_warning", "seconds_left": round(left)})
        # Keep the in-sandbox watchdog from firing while this backend still wants the engine.
        wd = (self.watchdog_idle_minutes or 0) * 60
        if wd and now - self.last_engine_touch >= wd - 180:
            self.last_engine_touch = now
            threading.Thread(target=self._ping_engine, daemon=True).start()

    def _ping_engine(self) -> None:
        h = self.handle
        if h is None:
            return
        try:
            import requests
            requests.post(f"{h.url}/v1/completions", headers=h.auth_headers(), timeout=30,
                          json={"model": self.spec.served_name, "prompt": "ok", "max_tokens": 1})
            log.info("session %s…: pinged the engine to keep the watchdog quiet", self.sid[:6])
        except Exception as e:  # noqa: BLE001
            log.warning("watchdog ping failed: %s", e)


class Registry:
    """All sessions of this backend process, plus the reaper thread that runs the timers."""

    def __init__(self, engine, clock: Callable[[], float] = time.monotonic, tick_seconds: float = 5.0):
        self.engine = engine
        self.clock = clock
        self.tick_seconds = tick_seconds
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def create(self, client, app, spec: EngineSpec, idle_minutes: int = 15, tab_away_minutes: int = 60) -> Session:
        with self.lock:
            if len(self.sessions) >= MAX_SESSIONS:
                self._gc(force=True)
            sid = secrets.token_urlsafe(24)
            s = Session(sid, client, app, spec, self.engine, self.clock, idle_minutes, tab_away_minutes)
            self.sessions[sid] = s
            return s

    def get(self, sid: str | None) -> Session | None:
        return self.sessions.get(sid or "")

    def drop(self, sid: str) -> None:
        with self.lock:
            self.sessions.pop(sid, None)

    def _gc(self, force: bool = False) -> None:
        now = self.clock()
        for sid, s in list(self.sessions.items()):
            idle_for = now - max(s.last_seen, s.last_activity)
            if s.state in ("idle", "stopped", "error") and not s.subscribers and (force or idle_for >= GC_AFTER_S):
                self.sessions.pop(sid, None)

    def tick_all(self) -> None:
        for s in list(self.sessions.values()):
            try:
                s.tick()
            except Exception:  # noqa: BLE001
                log.exception("tick failed")
        with self.lock:
            self._gc()

    def start_reaper(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        def loop():
            while not self._stop.wait(self.tick_seconds):
                self.tick_all()
        self._thread = threading.Thread(target=loop, daemon=True, name="reaper")
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
