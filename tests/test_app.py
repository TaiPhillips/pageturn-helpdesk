"""Steps 2–4 without a GPU: sessions and timers (fake clock), the tool loop, metrics, and the web API end to end
against the fake engine.   Run:  .venv/bin/python -m unittest -v tests.test_app
"""

import json
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["A5_FAKE"] = "1"
os.environ["A5_FAKE_SPEED"] = "0"
os.environ.setdefault("A5_SERVER_SECRET", "test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from backend import fake_engine  # noqa: E402
from backend.chat import tool_policy, _parse_triage, specialists, TRIAGE_SYSTEM, TRIAGE_SCHEMA, TRIAGE_KEYS  # noqa: E402
from backend.metrics import StreamMeter  # noqa: E402
from backend.sessions import Registry  # noqa: E402
from backend.tools import DEFAULT_ORDERS, run_tool  # noqa: E402
from engine.specs import VLLM  # noqa: E402

DB = {"rev": 3, "orders": DEFAULT_ORDERS}


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class RecordingTab:
    """Stands in for a Subscriber (an open tab's event stream): records every event synchronously."""
    def __init__(self, sink):
        self.loop, self.queue, self.sink = self, self, sink

    def call_soon_threadsafe(self, fn, ev):
        fn(ev)

    def put_nowait(self, ev):
        self.sink.append(ev)


def wait_for(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------------------------------------- pure logic
class TestTools(unittest.TestCase):
    def test_lookup_has_as_of_and_destination(self):
        r = run_tool("lookup_order", '{"order_id": 4417}', DB)
        self.assertEqual(r["status"], "shipped")
        self.assertEqual(r["destination_region"], "Kenya")
        self.assertEqual(r["as_of"], "revision 3")

    def test_errors_are_results_not_exceptions(self):
        self.assertIn("error", run_tool("lookup_order", '{"order_id": 1}', DB))
        self.assertIn("error", run_tool("lookup_order", "{broken", DB))
        self.assertIn("error", run_tool("nope", "{}", DB))
        self.assertIn("not delivered", run_tool("start_return", '{"order_id": 4417, "item_code": "BK-1184"}', DB)["error"])
        self.assertTrue(run_tool("start_return", '{"order_id": 3301, "item_code": "BK-5524"}', DB)["return_id"])

    def test_wrong_order_in_the_call_is_not_run(self):
        """Seen in the guided steps: after turns about 4417, "return Sapiens from order 3301" became a call for 4417."""
        from backend.chat import wrong_order
        msg = "I want to return Sapiens from order 3301, it arrived damaged."
        err = wrong_order("start_return", '{"order_id": 4417, "item_code": "BK-1184"}', msg, DB)
        self.assertIn('{"order_id": 3301, "item_code": "BK-5524"}', err["error"])
        self.assertIn("BK-5524", wrong_order("start_return", '{"order_id": 3301, "item_code": "BK-1184"}', msg, DB)["error"])
        self.assertIsNone(wrong_order("start_return", '{"order_id": 3301, "item_code": "BK-5524"}', msg, DB))
        self.assertIsNone(wrong_order("lookup_order", '{"order_id": 4417}', "And now?", DB))   # no order named: no check
        self.assertIsNone(wrong_order("escalate_to_human", '{"reason": "x"}', msg, DB))

    def test_tool_policy(self):
        self.assertEqual(tool_policy("where is 4417?", "", DB)[0], "required")      # known order
        self.assertEqual(tool_policy("my order 9999 is late", "", DB)[0], "required")  # order words + number
        self.assertEqual(tool_policy("hello there", "", DB)[0], "auto")
        self.assertEqual(tool_policy("I have 3 books", "general", DB)[0], "auto")

    def test_policy_after_the_data_changes(self):
        """The lecturer's test: edit the data, then ask a vague follow-up. The lookup must run again."""
        from backend.chat import context_notes
        hist = [{"role": "user", "content": "Was my order 5120 delivered?"},
                {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"order_id": 5120, "as_of": "revision 1"})}]
        changed, same = {"rev": 2, "orders": DEFAULT_ORDERS}, {"rev": 1, "orders": DEFAULT_ORDERS}
        self.assertEqual(tool_policy("Can you check again where it went?", "switch_account", same)[0], "auto")  # before
        p = tool_policy("Can you check again where it went?", "switch_account", changed, hist)
        self.assertEqual(p[0], "required")
        self.assertIn("changed since the last lookup", p[1])
        from backend.chat import choice_for, choice_label
        self.assertEqual(choice_for(p), {"type": "function", "function": {"name": "lookup_order"}})   # the tool is named
        self.assertEqual(choice_label(choice_for(p)), "lookup_order (named)")
        self.assertEqual(choice_for(tool_policy("where is 4417?", "", DB)), "required")
        self.assertEqual(tool_policy("Where is it now?", "", same, hist)[0], "required")      # follow-up about 5120
        self.assertEqual(tool_policy("Do you sell gift cards?", "", same, hist)[0], "auto")   # unrelated: not forced
        notes = context_notes(hist, "And now?", changed, p)
        self.assertIn("order in this conversation is 5120", notes)
        self.assertIn("now revision 2", notes)
        self.assertEqual(context_notes(hist, "Do you sell gift cards?", same, ("auto", "")), "")

    def test_triage_parse_checks_finish_reason(self):
        self.assertEqual(_parse_triage('x {"a": 1} y', "stop"), {"a": 1})
        self.assertIsNone(_parse_triage('{"a": 1', "length"))
        self.assertIsNone(_parse_triage('{"a": 1}', "length"))

    def test_triage_request_switches_the_adapter_on(self):
        """The triage adapter's training system prompt, its schema in training key order, and room to finish
        (local proof: 0/60 -> 59/60 five-key cards; ~/serving-lab/learn HD5 and J1). intent stays message-only."""
        sent = []

        class Rec:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        sent.append(kw)
                        raise RuntimeError("recorded")

        intent, ft = specialists(Rec, "Where is order 4417?")
        ft.result()
        tri = next(k for k in sent if k["model"] == "triage")
        ints = next(k for k in sent if k["model"] == "intent")
        self.assertEqual(tri["messages"][0], {"role": "system", "content": TRIAGE_SYSTEM})
        self.assertTrue(TRIAGE_SYSTEM.startswith("You are SupportLM"))
        self.assertEqual(tri["max_tokens"], 320)
        schema = tri["response_format"]["json_schema"]["schema"]
        self.assertIs(schema, TRIAGE_SCHEMA)
        self.assertEqual(list(schema["properties"]), TRIAGE_KEYS)          # training order: vLLM enforces it
        self.assertEqual(TRIAGE_KEYS, ["emotion", "urgency", "summary", "next_action", "suggested_reply"])
        self.assertEqual([m["role"] for m in ints["messages"]], ["user"])
        self.assertNotIn("response_format", ints)
        self.assertEqual(intent["finish_reason"], "error")               # a failed specialist never fails the turn

    def test_meter(self):
        m = StreamMeter()
        for _ in range(5):
            m.piece()
            time.sleep(0.01)

        class U:
            completion_tokens, prompt_tokens, prompt_tokens_details = 5, 10, None
        r = m.result(U(), "stop")
        self.assertGreater(r["tok_s"], 0)
        self.assertIsNotNone(r["ttft_ms"])
        self.assertEqual(r["pieces"], 5)


# ---------------------------------------------------------------------------------------------- timers
class TestSessionTimers(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.reg = Registry(fake_engine, clock=self.clock)
        client, app = fake_engine.connect(f"ak-test{id(self)}", "as-secret")
        self.s = self.reg.create(client, app, VLLM, idle_minutes=10, tab_away_minutes=30)
        self.events = []
        self.s.subscribers.append(RecordingTab(self.events))   # a tab is open, and we see what it receives

    def start_ready(self):
        self.s.start()
        self.assertTrue(wait_for(lambda: self.s.state == "ready"), self.s.state)

    def test_lazy_start_emits_phases_then_ready(self):
        self.start_ready()
        keys = [e["key"] for e in self.events if isinstance(e, dict) and e.get("type") == "phase"]
        self.assertEqual(keys[:3], ["image", "container", "engine"])
        self.assertIn("api", keys)

    def test_message_during_attach_check_starts_the_gpu(self):
        fake_engine.SPEED = 0
        orig = fake_engine.find
        gate = __import__("threading").Event()

        def slow_find(*a):
            gate.wait(2)
            return orig(*a)
        fake_engine.find = slow_find
        try:
            self.s.start(attach_only=True)        # what /api/connect does
            self.s.start()                        # the first message arrives during the check
            gate.set()
            self.assertTrue(wait_for(lambda: self.s.state == "ready"), self.s.state)
        finally:
            fake_engine.find = orig

    def test_idle_warning_then_stop(self):
        self.start_ready()
        self.clock.t += 10 * 60 - 100                # 100 s left
        self.s.tick()
        self.assertTrue(any(e.get("type") == "idle_warning" for e in self.events))
        self.s.touch()                               # "Keep it running"
        self.assertTrue(any(e.get("type") == "idle_warning_cleared" for e in self.events))
        self.clock.t += 10 * 60 + 1
        self.s.tick()
        self.assertTrue(wait_for(lambda: self.s.state == "stopped"))
        self.assertIn("idle", self.s.reason)
        self.assertEqual(fake_engine.list_running(self.s.client, self.s.app), [])

    def test_tab_away_stop(self):
        self.start_ready()
        self.s.idle_minutes = 180                    # so that only the tab-away timer can fire here
        self.s.subscribers.clear()                   # the last tab closed
        self.clock.t += 29 * 60
        self.s.tick()
        self.assertEqual(self.s.state, "ready")
        self.s.touch()                               # activity does not count: only an open tab does
        self.clock.t += 2 * 60
        self.s.tick()
        self.assertTrue(wait_for(lambda: self.s.state == "stopped"))
        self.assertIn("no open tab", self.s.reason)

    def test_engine_stopped_elsewhere_is_noticed(self):
        self.start_ready()
        fake_engine.stop(self.s.client, self.s.app)  # another tab / the watchdog
        self.s.tick()
        self.assertEqual(self.s.state, "stopped")

    def test_watchdog_ping_before_its_limit(self):
        self.start_ready()
        self.s.idle_minutes = 180                    # visitor raised the idle time after start (watchdog: 10+5)
        pinged = []
        self.s._ping_engine = lambda: pinged.append(1)
        self.clock.t += 12 * 60 + 1                  # 15 min − 3 min margin
        self.s.tick()
        self.assertTrue(wait_for(lambda: pinged))

    def test_stop_during_start(self):
        os.environ["A5_FAKE_SPEED"] = "0"
        fake_engine.SPEED = 0.2
        try:
            self.s.start()
            time.sleep(0.15)
            self.s.stop()
            self.assertTrue(wait_for(lambda: self.s.state == "stopped"))
            time.sleep(0.8)
            self.assertEqual(self.s.state, "stopped")
            self.assertEqual(fake_engine.list_running(self.s.client, self.s.app), [])
        finally:
            fake_engine.SPEED = 0


# ---------------------------------------------------------------------------------------------- web API
def read_sse(resp):
    out = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


class TestWebApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend import app as appmod
        cls.appmod = appmod
        cls.c = TestClient(appmod.app)

    def connect(self, tid="ak-web1"):
        r = self.c.post("/api/connect", json={"token_id": tid, "token_secret": "as-x"})
        self.assertEqual(r.status_code, 200, r.text)
        return {"X-Session": r.json()["sid"]}

    def test_security_headers_and_page(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("script-src 'self'", r.headers["content-security-policy"])
        self.assertEqual(r.headers["referrer-policy"], "no-referrer")

    def test_bad_token_and_no_echo(self):
        r = self.c.post("/api/connect", json={"token_id": "ak-bad123", "token_secret": "as-SECRETVALUE"})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("SECRETVALUE", r.text)
        r = self.c.post("/api/connect", content=b"not json as-SECRETVALUE")
        self.assertNotIn("SECRETVALUE", r.text)

    def test_unknown_session_is_401(self):
        self.assertEqual(self.c.post("/api/chat", json={"text": "hi"}, headers={"X-Session": "nope"}).status_code, 401)

    def test_chat_lazy_start_tool_loop_and_multiturn(self):
        h = self.connect("ak-web2")
        with self.c.stream("POST", "/api/chat", headers=h,
                           json={"text": "Where is my order 4417?", "history": [], "db": DB}) as r:
            evs = read_sse(r)
        types = [e["type"] for e in evs]
        self.assertIn("waiting", types)                     # lazy start
        self.assertEqual([e["name"] for e in evs if e["type"] == "specialist"], ["intent", "triage"])
        tri = next(e for e in evs if e["type"] == "specialist" and e["name"] == "triage")
        self.assertEqual(list(tri["json"]), TRIAGE_KEYS)                    # switched on: the five-key card
        pol = next(e for e in evs if e["type"] == "policy")
        self.assertEqual(pol["tool_choice"], "required")
        tool = next(e for e in evs if e["type"] == "tool")
        self.assertEqual(tool["result"]["status"], "shipped")
        answer = "".join(e["text"] for e in evs if e["type"] == "token")
        self.assertIn("shipped", answer)                    # the answer uses the tool result
        self.assertIn("revision 3", answer)
        metrics = [e for e in evs if e["type"] == "metrics"]
        self.assertEqual([m["tool_choice"] for m in metrics], ["required", "auto"])
        self.assertTrue(all(m["ttft_ms"] is not None for m in metrics))
        done = evs[-1]
        self.assertEqual(done["type"], "done")
        roles = [m["role"] for m in done["new_messages"]]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])

        # Turn 2 sends the history back: the model sees earlier turns.
        with self.c.stream("POST", "/api/chat", headers=h,
                           json={"text": "thanks, anything else?", "history": done["new_messages"], "db": DB,
                                 "model": "qwen25"}) as r:
            evs2 = read_sse(r)
        answer2 = "".join(e["text"] for e in evs2 if e["type"] == "token")
        self.assertIn("2 user message(s)", answer2)
        self.assertNotIn("waiting", [e["type"] for e in evs2])   # already running

    def test_db_edit_changes_answer(self):
        h = self.connect("ak-web3")
        db = {"rev": 4, "orders": {**DEFAULT_ORDERS, "4417": {**DEFAULT_ORDERS["4417"], "status": "delivered"}}}
        with self.c.stream("POST", "/api/chat", headers=h, json={"text": "order 4417?", "db": db}) as r:
            answer = "".join(e["text"] for e in read_sse(r) if e["type"] == "token")
        self.assertIn("delivered", answer)
        self.assertIn("revision 4", answer)

    def test_arena_prompt_gpus_stop(self):
        h = self.connect("ak-web4")
        with self.c.stream("POST", "/api/arena", headers=h,
                           json={"prompt": "order 4417 late!", "models": ["qwen25", "intent", "triage"]}) as r:
            evs = read_sse(r)
        lanes = {e["lane"] for e in evs if e["type"] == "metrics"}
        self.assertEqual(lanes, {"qwen25", "intent", "triage"})
        p = self.c.post("/api/prompt", headers=h, json={"history": [], "text": "hello"}).json()
        self.assertIn("<|im_start|>system", p["prompt"])
        self.assertEqual(len(self.c.post("/api/gpus", headers=h).json()["running"]), 1)
        self.assertEqual(self.c.post("/api/stop", headers=h).json()["state"], "stopped")
        self.assertEqual(self.c.post("/api/gpus", headers=h).json()["running"], [])

    def test_reattach_from_a_second_tab(self):
        h1 = self.connect("ak-web5")
        self.c.post("/api/start", headers=h1)
        s1 = self.appmod.registry.get(h1["X-Session"])
        self.assertTrue(wait_for(lambda: s1.state == "ready"))
        h2 = self.connect("ak-web5")                     # same account, new tab
        s2 = self.appmod.registry.get(h2["X-Session"])
        self.assertTrue(wait_for(lambda: s2.state == "ready"))
        self.assertTrue(s2.handle.reattached)
        self.assertEqual(s2.handle.sandbox_id, s1.handle.sandbox_id)

    def test_disconnect_forgets_session(self):
        h = self.connect("ak-web6")
        self.c.post("/api/disconnect", headers=h)
        self.assertEqual(self.c.post("/api/gpus", headers=h).status_code, 401)

    def test_trim_never_starts_with_tool(self):
        hist = [{"role": "user", "content": "x" * 5000}, {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "tool_call_id": "a", "content": "y" * 5000}, {"role": "user", "content": "z"}]
        out = self.appmod._trim(hist)
        self.assertEqual(out[0]["role"], "user")


if __name__ == "__main__":
    unittest.main()
