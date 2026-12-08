"""In-container idle watchdog: the entrypoint of the GPU sandbox (the second stop layer: it works even if the website is down).

It starts the engine server as a child process, then watches the engine's own /metrics. When no request has started
or finished for --idle-minutes, it stops the server and exits, which ends the sandbox and the billing. It runs inside
the visitor's Modal container, so it works even if our website backend crashes or the visitor closes the tab.

Usage (this is the Sandbox command):
    python /app/watchdog.py --idle-minutes 15 --port 8000 -- vllm serve Qwen/Qwen2.5-1.5B-Instruct ...

Only the Python standard library is used, so it runs in any engine image.
Lecture link: the counters are the ones the Live panel and cell "metrics" of the Session 3 lab read.
"""

import argparse
import signal
import subprocess
import sys
import time
import urllib.request

# Counters that change whenever a request arrives or finishes. vLLM prefixes "vllm:", SGLang "sglang:" (A6).
ACTIVITY_COUNTERS = ("request_success_total", "prompt_tokens_total", "generation_tokens_total")
RUNNING_GAUGES = ("num_requests_running", "num_requests_waiting", "num_running_reqs", "num_queue_reqs")


def log(msg: str) -> None:
    print(f"[watchdog {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_metrics(port: int) -> tuple[float, float] | None:
    """Return (activity_total, running_now) from /metrics, or None if the server is not answering yet."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:
        return None
    activity = running = 0.0
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{")[0].split(":")[-1]
        try:
            v = float(value)
        except ValueError:
            continue
        if name in ACTIVITY_COUNTERS:
            activity += v
        elif name in RUNNING_GAUGES:
            running += v
    return activity, running


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--idle-minutes", type=float, required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--check-seconds", type=float, default=30)
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="engine command after --")
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        p.error("give the engine command after --")

    # Never print the full command: it contains --api-key.
    log(f"starting engine: {cmd[0]} {cmd[1] if len(cmd) > 1 else ''} ... (idle stop after {a.idle_minutes} min)")
    # stderr joins stdout so the backend reads one stream (Python logging writes to stderr by default).
    child = subprocess.Popen(cmd, stdout=sys.stdout, stderr=subprocess.STDOUT)

    def stop_child(reason: str) -> int:
        log(f"stopping engine: {reason}")
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return 0

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(stop_child("sandbox terminated")))

    last_activity_value = None
    last_change = time.monotonic()
    server_seen = False
    while True:
        rc = child.poll()
        if rc is not None:
            log(f"engine exited with code {rc}")
            return rc
        m = read_metrics(a.port)
        if m is not None:
            if not server_seen:
                server_seen = True
                last_change = time.monotonic()   # the idle clock starts when the server is up
                log("engine /metrics answering; idle clock started")
            activity, running = m
            if activity != last_activity_value or running > 0:
                last_activity_value = activity
                last_change = time.monotonic()
            idle_s = time.monotonic() - last_change
            if idle_s >= a.idle_minutes * 60:
                return stop_child(f"idle for {idle_s / 60:.1f} min")
        time.sleep(a.check_seconds)


if __name__ == "__main__":
    sys.exit(main())
