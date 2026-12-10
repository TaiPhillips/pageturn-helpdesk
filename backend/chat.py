"""One help-desk turn, the single-model chat, and the adapter arena (plan step 5).

A help-desk turn:
  1. Specialists, at the same time: `intent` and `triage` adapters (one GPU batch, --max-loras 2)
  2. Tool policy chosen in code: `required` on the first step if the message names a known order, else `auto`.
     Small models often skip the tool when it is optional.
  3. Base model with tools; the tool loop of cells 33–35. After a tool result: always `auto`.
  4. The final answer streams; metrics are measured on every model call (backend/metrics.py).

Everything is reported through `emit(event_dict)`; the web layer turns events into SSE.
The conversation history lives in the browser and is sent with every request (multi-turn, plan step 5).
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from openai import OpenAI

from backend.metrics import StreamMeter
from backend.tools import TOOLS, run_tool

Emit = Callable[[dict], None]

# Byte-stable: never put anything that changes (time, user data) here. A one-letter change at the start of the prompt
# can drop the cached prefix from thousands of tokens to a handful.
SYSTEM_PROMPT = (
    "You are the help desk of PageTurn Books, an online bookshop. Use the tools to look up orders, to start returns "
    "and to hand over to a human. Never guess the status of an order: call lookup_order. Every tool result has an "
    "as_of revision; if results disagree, trust the one with the highest revision, because the shop data can change "
    "during a conversation: a newer revision is an update, not a mistake: state the current value plainly and do not "
    "apologise for a discrepancy. destination_region is where the order is going. If the customer refers to an order "
    "mentioned earlier (\"that order\", \"it\"), use that order number from the conversation. Answer in at most "
    "three sentences."
)

# The triage adapter (Ompatil19/SupportLM_V1.0.2) was trained with THIS system prompt on every example: it is the
# adapter's on-switch, not an instruction it reads. Without it, the adapter wrote 0 of 60 five-key triage cards; with
# it, 59 of 60 (local proof, ~/serving-lab/learn: C1 step 5, HD5, J1 step 2). Keep it byte-identical to training.
TRIAGE_SYSTEM = (
    "You are SupportLM, a customer support triage assistant.\n\n"
    "Read the customer's support message and reply with a single JSON object "
    "and nothing else.\nKeys, in this order:\n"
    "- emotion\n- urgency\n- summary\n- next_action\n- suggested_reply\n\n"
    "Never invent specifics that the customer did not provide. If an order number, "
    "date, amount or address is needed but missing, ask for it in the reply and "
    "write it as [ORDER_ID], [DATE] or [AMOUNT] rather than guessing.")
# The schema guarantees the shape and the legal words; it never decides which value is right. vLLM writes the keys in
# the schema's order, so they MUST stay in training order (reversed: next_action right 37 -> 24 of 60; J1 step 5).
TRIAGE_KEYS = ["emotion", "urgency", "summary", "next_action", "suggested_reply"]
TRIAGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": TRIAGE_KEYS, "properties": {
    "emotion": {"enum": ["Angry", "Frustrated", "Confused", "Anxious", "Neutral", "Polite", "Happy"]},
    "urgency": {"enum": ["Low", "Medium", "High", "Critical"]},
    "summary": {"type": "string"}, "next_action": {"type": "string"}, "suggested_reply": {"type": "string"}}}
# Its training replies are ~150 tokens: at 120, 57 of 60 switched-on replies were cut off (J1 step 4).
TRIAGE_MAX_TOKENS = 320

MAX_TOOL_ROUNDS = 3
ANSWER_MAX_TOKENS = 300
FOLLOW_UP = re.compile(r"\b(again|still|now|it|that|this|status|where|check|update|changed?)\b", re.I)
ORDER_WORDS = re.compile(r"order|track|deliver|ship|parcel|package|return|refund|cancel|arriv|status", re.I)


def client_for(handle) -> OpenAI:
    """The OpenAI client, pointed at the engine's tunnel (cell 12, but the URL is the tunnel, not localhost)."""
    return OpenAI(base_url=handle.openai_base_url, api_key=handle.api_key, timeout=120, max_retries=0)


# ---------------------------------------------------------------------------------------------- streaming helper
def stream_call(oai: OpenAI, emit: Emit, lane: str, **kw) -> tuple[str, list[dict], dict]:
    """One streamed chat completion. Emits text pieces; collects tool-call fragments; returns metrics."""
    meter = StreamMeter()
    content, calls, usage, finish = "", {}, None, None
    for ev in oai.chat.completions.create(stream=True, stream_options={"include_usage": True}, **kw):
        if ev.usage:
            usage = ev.usage
        if not ev.choices:
            continue
        ch = ev.choices[0]
        d = ch.delta
        if d.content:
            meter.piece()
            content += d.content
            emit({"type": "token", "lane": lane, "text": d.content})
        if d.tool_calls:
            meter.piece()
            for tc in d.tool_calls:   # arguments arrive in pieces, keyed by index
                c = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                c["id"] = tc.id or c["id"]
                if tc.function:
                    c["name"] += tc.function.name or ""
                    c["arguments"] += tc.function.arguments or ""
        if ch.finish_reason:
            finish = ch.finish_reason
    m = meter.result(usage, finish)
    m["model"] = kw.get("model")
    return content, [calls[i] for i in sorted(calls)], m


# ---------------------------------------------------------------------------------------------- specialists
def _specialist(oai: OpenAI, model: str, text: str, max_tokens: int, system: str | None = None,
                schema: dict | None = None) -> dict:
    t = time.perf_counter()
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    kw = {"response_format": {"type": "json_schema", "json_schema": {"name": model, "schema": schema}}} if schema else {}
    try:
        r = oai.chat.completions.create(model=model, messages=msgs, max_tokens=max_tokens, temperature=0, **kw)
        raw = r.choices[0].message.content or ""
        finish = r.choices[0].finish_reason
        usage = {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens} if r.usage else {}
    except Exception as e:  # noqa: BLE001 — a failed specialist must not fail the turn
        raw, finish, usage = f"(failed: {e})", "error", {}
    return {"model": model, "raw": raw.strip(), "finish_reason": finish, "ms": round((time.perf_counter() - t) * 1000),
            **usage}


def _parse_triage(raw: str, finish: str | None) -> dict | None:
    """Check finish_reason before parsing: a cut-off answer is broken JSON (cells 17–19, 31)."""
    if finish != "stop":
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _intent_label(raw: str) -> str:
    """The intent adapter answers with JSON such as {"intent": "get_order", "order_id": "4417"} (seen on the T4)."""
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("intent")
            if isinstance(v, str):
                return v[:40]
        except (json.JSONDecodeError, AttributeError):
            pass
    return raw.splitlines()[0][:40] if raw else ""


_POOL = ThreadPoolExecutor(8, thread_name_prefix="specialist")


def specialists(oai: OpenAI, text: str):
    """Both adapters start at once (vLLM batches them in one GPU step). Only `intent` is waited for: it is short and
    it feeds the tool policy. `triage` keeps running next to the main answer and is shown when it finishes.
    E2E run 1 (T4): triage invents details (a book, a publisher, an ISBN), so its output is shown to the visitor
    as the adapter's opinion and never put in the model's input.
    `triage` gets its training system prompt (its on-switch), the schema in training key order, and room to finish.
    `intent` was trained on the bare message (its card's prompt has no system turn), so it gets the message only."""
    ft = _POOL.submit(_specialist, oai, "triage", text, TRIAGE_MAX_TOKENS, TRIAGE_SYSTEM, TRIAGE_SCHEMA)
    intent = _specialist(oai, "intent", text, 48)
    intent["label"] = _intent_label(intent["raw"])
    return intent, ft


def seen_revision(history: list[dict]) -> int | None:
    """The newest data revision any tool result in this conversation has seen (each result says "as_of": "revision N")."""
    revs = [int(r) for m in history if m.get("role") == "tool"
            for r in re.findall(r"revision (\d+)", str(m.get("content")))]
    return max(revs, default=None)


def wrong_order(name: str, arguments: str, text: str, db: dict) -> dict | None:
    """Argument check by the harness, before a tool runs. If the customer's message names an order (and, for a return,
    an item title) and the model's call uses something else, the call is not run; the model gets an error that spells
    out the right arguments and must call again. Seen in the guided steps: after turns about order 4417 (Dune),
    "return Sapiens from order 3301" became start_return(4417, Dune's code), then (3301, Dune's code)."""
    if name not in ("lookup_order", "start_return"):
        return None
    orders = db.get("orders") or {}
    named = [o for o in dict.fromkeys(re.findall(r"\b\d{3,6}\b", text)) if o in orders]
    try:
        args = json.loads(arguments or "{}")
        got, item = str(args.get("order_id", "")), str(args.get("item_code", ""))
    except (json.JSONDecodeError, AttributeError):
        return None
    if not named or not got:
        return None
    oid = got if got in named else named[0]
    want = dict(args, order_id=int(oid) if oid.isdigit() else oid)
    if name == "start_return":
        low = text.lower()
        meant = [i for i in orders[oid].get("items", []) if i.get("title") and
                 i["title"].split(" (")[0].lower() in low]
        if len(meant) == 1:
            want["item_code"] = meant[0]["code"]
    if got == oid and str(want.get("item_code", "")) == item:
        return None
    return {"error": f"these arguments do not match the customer's message: call {name} again with exactly "
                     f"{json.dumps(want)}", "as_of": f"revision {db.get('rev', 0)}"}


def last_order(history: list[dict], db: dict) -> str | None:
    """The most recent known order number in the conversation: tool results first, then the messages' text."""
    orders = db.get("orders") or {}
    for m in reversed(history):
        text = str(m.get("content") or "")
        if m.get("role") == "tool":
            try:
                oid = str(json.loads(text).get("order_id", ""))
            except (json.JSONDecodeError, AttributeError):
                oid = ""
            if oid in orders:
                return oid
        for oid in reversed(re.findall(r"\b\d{3,6}\b", text)):
            if oid in orders:
                return oid
    return None


def tool_policy(text: str, intent_label: str, db: dict, history: list[dict] = ()) -> tuple[str, str]:
    """`required` only when we can be sure a lookup is needed AND possible (a known order number is present, in the
    message or earlier in the conversation); forcing a tool without an order number would make the model invent one.

    Data that changes during a conversation (the lecturer's test, Session 4 [02:01]): when the shop data has a newer
    revision than the last tool result in the history, the old result is stale, so the lookup is forced again even if
    the message is vague ("check again", "and now?"). Measured on the local twin: without this, a vague follow-up
    after an edit never re-ran the tool (0/3); with it 3/3."""
    ids = re.findall(r"\b\d{3,6}\b", text)
    known = [i for i in ids if i in (db.get("orders") or {})]
    if known:
        return "required", f"the message names order {known[0]}"
    if ids and ORDER_WORDS.search(intent_label or text):
        return "required", f"order-related intent and a number ({ids[0]})"
    oid, seen = last_order(history, db), seen_revision(history)
    if oid and seen is not None and seen < db.get("rev", 0):
        # The harness knows WHICH lookup went stale, so it names the tool: with plain "required" the engine's grammar
        # forces a tool call but the model still picks the name (measured: escalate_to_human on "And now?").
        return "required", (f"the shop data changed since the last lookup (revision {seen} -> {db.get('rev')}): "
                            f"re-checking order {oid} with lookup_order"), "lookup_order"
    if oid and FOLLOW_UP.search(text):
        return "required", f"a follow-up about order {oid} from earlier in the chat"
    return "auto", "no known order number in the message"


def choice_for(policy: tuple) -> str | dict:
    """The first round's tool_choice: a named tool when the policy names one, else "required"."""
    return {"type": "function", "function": {"name": policy[2]}} if len(policy) > 2 else "required"


def choice_label(choice) -> str | None:
    """What the page shows: "lookup_order (named)" for a named tool, else the string itself."""
    return f"{choice['function']['name']} (named)" if isinstance(choice, dict) else choice


def context_notes(history: list[dict], text: str, db: dict, policy: tuple[str, str]) -> str:
    """Notes for THIS call only, appended at the END of the last user message (the cache keeps the prefix), never
    stored. (1) Which order the conversation is about, so a forced lookup does not invent a number. (2) That the data
    changed since the last lookup, so the model looks the order up (not escalate_to_human) and reads the new result
    as an update. Measured (5 runs, his change / change-back test): correct 6/10 without the change note, 10/10 with it."""
    out = ""
    oid = last_order(history, db)
    if policy[0] == "required" and oid and oid not in text:
        out += f"\n[help desk note, not from the customer: the order in this conversation is {oid}]"
    seen = seen_revision(history)
    if seen is not None and seen < db.get("rev", 0):
        out += (f"\n[help desk note, not from the customer: the shop data changed since the last lookup (now revision "
                f"{db.get('rev')}); earlier tool results and answers are out of date]")
    return out


def _notes(intent: dict) -> str:
    """The intent specialist's label for THIS call only, appended at the END of the last user message (variable
    content at the end keeps the cached prefix intact). Not stored in the history."""
    label = intent.get("label")
    return f"\n\n[help desk note, not from the customer: intent={label}]" if label else ""


# ---------------------------------------------------------------------------------------------- one turn
def chat_turn(handle, history: list[dict], text: str, db: dict, emit: Emit, model: str = "helpdesk",
              temperature: float = 0.3) -> list[dict]:
    """Run one turn. Returns the messages to append to the browser's history (user, tool steps, answer)."""
    oai = client_for(handle)
    new: list[dict] = [{"role": "user", "content": text}]
    use_tools = model in ("helpdesk", handle.spec.served_name)
    call_model = handle.spec.served_name if model == "helpdesk" else model
    notes, policy = "", ("auto", "single-model chat")

    triage_future = None
    if model == "helpdesk":
        emit({"type": "stage", "stage": "specialists"})
        intent, triage_future = specialists(oai, text)
        emit({"type": "specialist", "name": "intent", **intent})
        notes = _notes(intent)
        policy = tool_policy(text, intent.get("label", ""), db, history)
    elif use_tools:
        policy = tool_policy(text, "", db, history)
    if use_tools:
        notes += context_notes(history, text, db, policy)
        emit({"type": "policy", "tool_choice": choice_label(choice_for(policy)) if policy[0] == "required" else policy[0],
              "reason": policy[1]})

    # "triage adapter only" gets its training prompt too, so the visitor sees the adapter switched on.
    system = ([{"role": "system", "content": SYSTEM_PROMPT}] if use_tools else
              [{"role": "system", "content": TRIAGE_SYSTEM}] if model == "triage" else [])
    retry = None   # a tool the harness rejected for the wrong order: the next round must call it again
    for rnd in range(MAX_TOOL_ROUNDS + 1):
        last_user = {"role": "user", "content": text + notes}
        msgs = system + history + [last_user] + new[1:]
        kw = dict(model=call_model, messages=msgs, max_tokens=ANSWER_MAX_TOKENS, temperature=temperature)
        if use_tools:
            kw["tools"] = TOOLS
            kw["tool_choice"] = (choice_for(policy) if rnd == 0 and policy[0] == "required" else
                                 "none" if rnd == MAX_TOOL_ROUNDS else
                                 {"type": "function", "function": {"name": retry}} if retry else "auto")
            retry = None
        emit({"type": "stage", "stage": "answer" if rnd == 0 else f"answer after tools (round {rnd + 1})",
              "tool_choice": choice_label(kw.get("tool_choice")), "messages": msgs})
        content, calls, m = stream_call(oai, emit, "main", **kw)
        calls = [c for c in calls if c["name"]]
        m["round"] = rnd + 1
        m["tool_choice"] = choice_label(kw.get("tool_choice"))
        emit({"type": "metrics", "lane": "main", **m})

        if not calls and "<tool_call>" in content:
            # The model wrote a tool call as text that the parser could not read. Retry once without tools.
            emit({"type": "warning", "text": "The model wrote a malformed tool call; asking it to answer in words."})
            emit({"type": "discard_text", "lane": "main"})
            kw["tool_choice"] = "none"
            content, calls, m = stream_call(oai, emit, "main", **kw)
            calls = []
            emit({"type": "metrics", "lane": "main", **m, "round": rnd + 1, "tool_choice": "none"})

        if not calls:
            new.append({"role": "assistant", "content": content})
            break

        if content:
            emit({"type": "discard_text", "lane": "main"})
        calls = [{**c, "id": c["id"] or f"call_{rnd}_{i}"} for i, c in enumerate(calls)]
        new.append({"role": "assistant", "content": content or "",
                    "tool_calls": [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
        for c in calls:
            bad = wrong_order(c["name"], c["arguments"], text, db)
            retry = c["name"] if bad else retry
            result = bad or run_tool(c["name"], c["arguments"], db)
            emit({"type": "tool", "name": c["name"], "arguments": c["arguments"], "result": result})
            new.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
    if triage_future is not None:
        triage = triage_future.result()
        triage["json"] = _parse_triage(triage["raw"], triage["finish_reason"])
        emit({"type": "specialist", "name": "triage", **triage})
    return new


# ---------------------------------------------------------------------------------------------- arena
def arena(handle, prompt: str, models: list[str], emit: Emit, together: bool = True,
          max_tokens: int = 200) -> None:
    """The same prompt on several models, streamed side by side. `together` sends them at once (one GPU batch);
    otherwise one after another. Spike E5: base 68 tok/s alone, 26 tok/s when batched with two adapters."""
    oai = client_for(handle)

    def lane(m: str) -> None:
        try:
            emit({"type": "lane_start", "lane": m})
            _, _, met = stream_call(oai, emit, m, model=m, messages=[{"role": "user", "content": prompt}],
                                    max_tokens=max_tokens, temperature=0)
            emit({"type": "metrics", "lane": m, **met})
        except Exception as e:  # noqa: BLE001
            emit({"type": "lane_error", "lane": m, "message": str(e)[:300]})

    if together:
        with ThreadPoolExecutor(len(models)) as pool:
            list(pool.map(lane, models))
    else:
        for m in models:
            lane(m)


def final_prompt(handle, history: list[dict], text: str) -> dict:
    """What the model actually reads after the chat template."""
    import requests
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + history + ([{"role": "user", "content": text}] if text else [])
    base = {"model": handle.spec.served_name, "messages": msgs, "add_generation_prompt": True}
    h = handle.auth_headers()
    r = requests.post(f"{handle.url}/tokenize", json={**base, "tools": TOOLS}, headers=h, timeout=30)
    with_tools = r.ok
    if not r.ok:
        r = requests.post(f"{handle.url}/tokenize", json=base, headers=h, timeout=30)
    r.raise_for_status()
    tokens = r.json()["tokens"]
    d = requests.post(f"{handle.url}/detokenize", json={"model": handle.spec.served_name, "tokens": tokens},
                      headers=h, timeout=30)
    d.raise_for_status()
    return {"tokens": len(tokens), "prompt": d.json()["prompt"], "includes_tools": with_tools}
