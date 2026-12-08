# PageTurn help desk: vLLM on your own Modal GPU

**Live:** https://a5-helpdesk.onrender.com

A chat website for an imaginary online bookshop. The visitor pastes their **own** Modal token; the site starts a T4 in
the visitor's Modal account, runs [vLLM](https://github.com/vllm-project/vllm) there, and chats through it. The web
server never runs the model.

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` plus two LoRA adapters:
  - `intent`: `mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned`
  - `triage`: `Ompatil19/SupportLM_V1.0.2`
- **Tools:** `lookup_order`, `start_return` and `escalate_to_human`, run in the backend on an orders table that the
  visitor can edit in the browser.
- **Multi-turn chat**, with a model picker: help desk, base model or either adapter. An **adapter arena** tab
  compares the base model and both adapters side by side.
- **Per-reply metrics:** TTFT, inter-token latency, tokens/s, prompt tokens and cached tokens.
- **Stop button and automatic stops:**
  - after N idle minutes (10–180) or when no tab is open;
  - a watchdog inside the GPU container, in case the website is down;
  - a 3-hour hard limit set on Modal.

## How it fits together

```
browser (plain JS, strict CSP)
   │  POST + server-sent events, session id in a header
FastAPI backend (backend/app.py)          ← any host that runs one long-lived Python process
   │  Modal SDK with the visitor's token (control: start / find / stop)
   │  HTTPS tunnel + per-engine API key (data: OpenAI-compatible /v1)
Modal Sandbox on a T4: watchdog → vllm serve (engine/specs.py)
```

| File | What it does |
|---|---|
| `engine/specs.py` | The vLLM command, image, start-up phases parsed from the log, and harmless warnings |
| `engine/watchdog.py` | Entrypoint in the GPU container; stops vLLM after the idle time + 5 min |
| `backend/modal_engine.py` | Connect, start, reattach, list and stop sandboxes in the visitor's account |
| `backend/sessions.py` | Per-tab session state, idle and tab-away timers |
| `backend/chat.py` | Specialists, tool policy, tool loop, arena, final prompt |
| `backend/tools.py`, `backend/metrics.py` | The tools; streaming metrics |
| `backend/fake_engine.py` | The same API with no GPU, for development and tests |
| `web/` | The page |

## Token safety

A Modal token is a password.
- The backend keeps it only in memory, in the visitor's Modal client, and sends it only to Modal.
- It is never logged (a logging filter also masks `ak-…`/`as-…`), never written to disk and never put in a URL.
- "Remember my token" uses the visitor's own localStorage.
- The vLLM server is locked with a separate key: HMAC of a server secret and a random value stored on the sandbox.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

A5_FAKE=1 .venv/bin/uvicorn backend.app:app --reload          # no GPU: a fake engine
A5_SERVER_SECRET=dev .venv/bin/uvicorn backend.app:app         # real Modal: paste a token in the page

.venv/bin/python -m unittest tests.test_step1 tests.test_app  # tests, no GPU
.venv/bin/python scripts/e2e_site.py                          # whole site on a real T4 (~$0.05, uses ~/.modal.toml)
```

**Deploy:** use `render.yaml` (Render Blueprint) or `Procfile`.
- Run **one** process with **one** worker, because sessions are in memory.
- Set `A5_SERVER_SECRET` to a long random value.

Built for Assignment 5 of the course *vLLM & SGLang Engineering*.
