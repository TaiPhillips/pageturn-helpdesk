"""The whole website against a real Modal T4, driven the way the browser drives it (costs ~3–4 min of GPU ≈ $0.05).

    .venv/bin/python scripts/e2e_site.py

It runs the FastAPI app in-process and checks each Assignment 5 requirement:
  connect → lazy start on the first message (progress events) → tool call whose result the answer uses →
  multi-turn (a follow-up that needs the earlier turn) → a database edit changes the answer → an adapter chosen by the
  visitor → the arena (base + 2 adapters) → the final prompt → metrics on every reply → Stop → nothing running.
The GPU is stopped in `finally`, whatever fails.
"""

import json
import os
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("A5_FAKE", None)
os.environ.setdefault("A5_SERVER_SECRET", "e2e-test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from backend import app as appmod  # noqa: E402
from backend import chat  # noqa: E402
from backend.tools import DEFAULT_ORDERS  # noqa: E402
import re  # noqa: E402

TRIAGE_MSGS = ["Where is my order 4417?", "Has 5120 arrived yet?", "I'd like to return Sapiens from order 3301.",
               "Please cancel order 4417, I ordered it by mistake.", "Can you send order 4417 to Nairobi instead of Mombasa?",
               "Third time writing!! Parcel 4417 is lost and NOBODY answers.", "I want my money back for order 6033.",
               "Where is my order?", "What is your return policy?", "Do you sell gift cards?", "Hi there!",
               "Thanks, that's all for today."]

T0 = time.monotonic()
RESULTS = []


def say(*a):
    print(f"[{time.monotonic() - T0:6.1f}s]", *a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    say("PASS" if ok else "FAIL", name, "—", str(detail)[:300])


def token():
    cfg = tomllib.loads((Path.home() / ".modal.toml").read_text())
    p = next(v for v in cfg.values() if isinstance(v, dict) and v.get("active"))
    return p["token_id"], p["token_secret"]


def stream(c, path, h, body):
    evs = []
    with c.stream("POST", path, headers=h, json=body, timeout=1200) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                ev["_t"] = time.monotonic()        # arrival time, for the triage wait below
                evs.append(ev)
                if ev["type"] in ("specialist", "policy", "tool", "warning", "error", "waiting"):
                    say("  ", {k: v for k, v in ev.items() if k != "messages"})
                elif ev["type"] == "metrics":
                    say("   metrics", {k: ev.get(k) for k in ("lane", "model", "round", "tool_choice", "ttft_ms", "itl_ms",
                                                          "tok_s", "completion_tokens", "prompt_tokens",
                                                          "cached_tokens", "finish_reason")})
    return evs


def answer(evs, lane="main"):
    return "".join(e["text"] for e in evs if e["type"] == "token" and e["lane"] == lane)


def done(evs):
    return next((e for e in evs if e["type"] == "done"), None)


with TestClient(appmod.app) as c:
    h = None
    try:
        tid, sec = token()
        r = c.post("/api/connect", json={"token_id": tid, "token_secret": sec, "idle_minutes": 10})
        del tid, sec
        check("connect", r.status_code == 200 and r.json()["ok"], r.json().get("app_id"))
        h = {"X-Session": r.json()["sid"]}
        s = appmod.registry.get(h["X-Session"])
        phase_log = []
        orig_emit = s.emit

        def spy(ev):
            if ev.get("type") in ("phase", "ready"):
                phase_log.append(ev)
                say("   phase", ev.get("key", ev["type"]), ev.get("detail", ""), f"{ev.get('elapsed')}s")
            orig_emit(ev)
        s.emit = spy
        time.sleep(3)
        say("state after connect:", s.state, s.reason)

        db = {"rev": 1, "orders": json.loads(json.dumps(DEFAULT_ORDERS))}

        # 1. first message: lazy start + specialists + forced lookup + answer that uses it
        say("TURN 1: Where is my order 4417? …")
        e1 = stream(c, "/api/chat", h, {"text": "Where is my order 4417? It's been 9 days!!", "history": [], "db": db})
        d1 = done(e1)
        check("lazy start on first message", any(e["type"] == "waiting" for e in e1) and
              any(p.get("type") == "ready" for p in phase_log), f"{len(phase_log)} phase events")
        tools = [e for e in e1 if e["type"] == "tool"]
        check("tool called", tools and tools[0]["name"] == "lookup_order", tools[:1])
        a1 = answer(e1)
        say("   answer 1:", a1)
        check("answer uses the tool result", "ship" in a1.lower() and ("kenya" in a1.lower() or "dhl" in a1.lower()), a1)
        m1 = [e for e in e1 if e["type"] == "metrics"]
        check("metrics on every model call", m1 and all(m["ttft_ms"] and m["tok_s"] for m in m1 if m["completion_tokens"] and m["completion_tokens"] > 1),
              [(m["ttft_ms"], m["itl_ms"], m["tok_s"]) for m in m1])
        sp = {e["name"]: e for e in e1 if e["type"] == "specialist"}
        check("specialists ran (both adapters)", sp.get("intent", {}).get("raw") and sp.get("triage", {}).get("raw"),
              {"intent": sp.get("intent", {}).get("label"), "triage": sp.get("triage", {}).get("raw", "")[:120]})
        # The triage fix (10 Dec): its training prompt, schema in training key order, 320 tokens.
        tri = sp.get("triage", {})
        check("triage: five-key card in training order", isinstance(tri.get("json"), dict) and
              list(tri["json"]) == chat.TRIAGE_KEYS, tri.get("json") or tri.get("raw", "")[:160])
        check("triage: not cut off", tri.get("finish_reason") == "stop", tri.get("finish_reason"))
        fed = [e for e in e1 if e["type"] == "stage" and isinstance(tri.get("json"), dict) and
               str(tri["json"].get("suggested_reply", "@@"))[:40] in json.dumps(e.get("messages"))]
        check("triage: card never in the model's input", not fed, len(fed))
        last_tok = max((e["_t"] for e in e1 if e["type"] == "token"), default=None)
        if last_tok and "_t" in tri:
            say(f"   TRIAGE WAIT after the answer (T4): {max(0.0, tri['_t'] - last_tok) * 1000:.0f} ms; triage itself {tri.get('ms')} ms")

        # The 12 help desk messages, through the site's own specialists() on the T4
        oai = chat.client_for(s.handle)
        cards, cut, invented, ms = 0, 0, 0, []
        for t in TRIAGE_MSGS:
            r = chat.specialists(oai, t)[1].result()
            j = chat._parse_triage(r["raw"], r["finish_reason"])
            ok = isinstance(j, dict) and list(j) == chat.TRIAGE_KEYS
            cards += ok; cut += r["finish_reason"] == "length"; ms.append(r["ms"])
            inv = sorted(set(re.findall(r"\d{3,}", r["raw"])) - set(re.findall(r"\d{3,}", t)))
            invented += bool(inv)
            say(f"   {t[:44]:<46} " + (f"{j['emotion']}/{j['urgency']}/{j['next_action']}" if ok else f"NO CARD ({r['finish_reason']})")
                + (f"  invented {inv}" if inv else ""))
        say(f"   TRIAGE T4: cards {cards}/12, cut off {cut}, invented numbers {invented}/12, median {sorted(ms)[6]} ms")
        check("triage on the 12 help desk messages: every card valid, none cut off", cards == 12 and cut == 0,
              f"{cards}/12, cut {cut}")

        check("cached prompt tokens reported", any(m.get("cached_tokens") is not None for m in m1),
              [m.get("cached_tokens") for m in m1])
        hist = d1["new_messages"] if d1 else []

        # 2. multi-turn: needs turn 1 to know which order
        say("TURN 2: Which books are in that order?")
        e2 = stream(c, "/api/chat", h, {"text": "Which books are in that order?", "history": hist, "db": db})
        a2 = answer(e2)
        say("   answer 2:", a2)
        check("multi-turn: follow-up answered from context", "dune" in a2.lower() or "hobbit" in a2.lower(), a2)
        hist += done(e2)["new_messages"] if done(e2) else []

        # 3. database edit: the visitor marks 4417 delivered; ask again
        db["rev"] = 2
        db["orders"]["4417"]["status"] = "delivered"
        db["orders"]["4417"]["delivered_days_ago"] = 0
        say("TURN 3 (db rev 2: 4417 delivered): Any update on order 4417?")
        e3 = stream(c, "/api/chat", h, {"text": "Any update on order 4417?", "history": hist, "db": db})
        a3 = answer(e3)
        say("   answer 3:", a3)
        check("db edit reflected in the answer", "deliver" in a3.lower(), a3)

        # 4. an adapter chosen by the visitor
        say("ADAPTER: triage only")
        e4 = stream(c, "/api/chat", h, {"text": "The book arrived with torn pages and I want my money back now!",
                                        "history": [], "db": db, "model": "triage", "temperature": 0})
        a4 = answer(e4)
        say("   triage says:", a4[:300])
        check("triage only: its card, switched on by its training prompt", a4.lstrip().startswith('{"emotion"'), a4[:80])
        check("adapter reply streamed with metrics", a4 and any(e["type"] == "metrics" and e.get("model") == "triage" for e in e4), a4[:120])

        # 5. arena
        say("ARENA: together")
        e5 = stream(c, "/api/arena", h, {"prompt": "Where is my order 4417? It's been 9 days!!",
                                         "models": ["qwen25", "intent", "triage"], "together": True})
        lanes = {e["lane"]: e for e in e5 if e["type"] == "metrics"}
        for ln in ("qwen25", "intent", "triage"):
            say(f"   {ln}:", answer(e5, ln)[:160].replace("\n", " "))
        check("arena: three lanes with metrics", set(lanes) == {"qwen25", "intent", "triage"}, done(e5))

        # 6. final prompt
        p = c.post("/api/prompt", headers=h, json={"history": hist[:2], "text": ""}).json()
        check("final prompt via /tokenize", "<|im_start|>system" in p.get("prompt", ""), f"{p.get('tokens')} tokens, tools={p.get('includes_tools')}")
        say("   prompt head:", p.get("prompt", "")[:400].replace("\n", "⏎"))

        # 7. running list
        g = c.post("/api/gpus", headers=h).json()
        check("running GPUs list shows the engine", len(g["running"]) == 1, g)
    finally:
        if h:
            st = c.post("/api/stop", headers=h).json()
            say("stop →", st.get("state"), st.get("reason"))
            g = c.post("/api/gpus", headers=h).json()
            check("nothing running after Stop", g["running"] == [], g)

print("\nSUMMARY")
for name, ok in RESULTS:
    print(("  PASS  " if ok else "  FAIL  ") + name)
print(f"{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} passed in {time.monotonic() - T0:.0f}s")
