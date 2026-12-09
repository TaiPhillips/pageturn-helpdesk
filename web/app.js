// PageTurn help desk: the browser side. Plain JS, no libraries (the page's CSP allows only this file).
// Every model text is inserted with textContent, never innerHTML: model output is untrusted.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const LS = { token: "a5.token", db: "a5.db", idle: "a5.idle" };
const SS = { history: "a5.history" };

const S = {
  sid: null, cfg: null, status: null, history: [], db: null, busy: false,
  token: null,           // kept in memory (and localStorage only if "remember" is ticked) to reconnect after a backend restart
  eventsAbort: null,
};

// ------------------------------------------------------------------------------------------ server calls
class SessionLost extends Error {}

async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Session": S.sid || "" },
    body: JSON.stringify(body || {}) });
  if (r.status === 401) throw new SessionLost();
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || data.message || r.statusText);
  return data;
}

// Server-Sent Events over fetch (EventSource cannot send headers, and the session id must not go in a URL).
async function sse(path, body, onEvent, signal) {
  const r = await fetch(path, { method: "POST", signal,
    headers: { "Content-Type": "application/json", "X-Session": S.sid || "" }, body: JSON.stringify(body || {}) });
  if (r.status === 401) throw new SessionLost();
  if (!r.ok) { const d = await r.json().catch(() => ({})); throw new Error(d.detail || r.statusText); }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const line of chunk.split("\n")) if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

// Retry once after reconnecting if the backend forgot us (it restarted, or the session expired).
async function withSession(fn) {
  try { return await fn(); }
  catch (e) {
    if (!(e instanceof SessionLost)) throw e;
    if (!S.token) { showConnect("Your session ended (the server restarted). Paste your token again."); throw e; }
    await connect(S.token.id, S.token.secret, true);
    return await fn();
  }
}

// ------------------------------------------------------------------------------------------ connect
async function connect(id, secret, silent) {
  const r = await fetch("/api/connect", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token_id: id, token_secret: secret, idle_minutes: +$("idleSel0").value }) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok || !d.ok) throw new Error(d.message || d.detail || "could not connect");
  S.sid = d.sid;
  S.token = { id, secret };
  if (!silent) {
    if ($("remember").checked) localStorage.setItem(LS.token, JSON.stringify(S.token));
    else localStorage.removeItem(LS.token);
  }
  $("connect").classList.add("hidden");
  $("main").classList.remove("hidden");
  $("statusbar").classList.remove("hidden");
  openEvents();
}

function showConnect(msg) {
  if (S.eventsAbort) S.eventsAbort.abort();
  S.sid = null;
  $("main").classList.add("hidden");
  $("statusbar").classList.add("hidden");
  $("connect").classList.remove("hidden");
  setMsg(msg || "", true);
}

function setMsg(text, err) { const m = $("connectMsg"); m.textContent = text; m.className = "msg" + (err ? " err" : ""); }

// The live event stream: status, start-up phases, engine log, idle warnings. Its being open = "a tab is here".
async function openEvents() {
  if (S.eventsAbort) S.eventsAbort.abort();
  const ctl = new AbortController(); S.eventsAbort = ctl;
  let delay = 1000;
  while (!ctl.signal.aborted && S.sid) {
    try {
      await sse("/api/events", {}, onServerEvent, ctl.signal);
      delay = 1000;
    } catch (e) {
      if (ctl.signal.aborted) return;
      if (e instanceof SessionLost) {
        if (!S.token) return showConnect("Your session ended. Paste your token again.");
        try { await connect(S.token.id, S.token.secret, true); } catch (e2) { return showConnect(e2.message); }
        return;
      }
    }
    await new Promise((r) => setTimeout(r, delay)); delay = Math.min(delay * 2, 15000);
  }
}

// ------------------------------------------------------------------------------------------ status + progress
const PHASES = [
  ["image", "Preparing the engine image"], ["container", "GPU container started"], ["engine", "Starting vLLM"],
  ["weights", "Model weights loaded"], ["compile", "Compiling the model (first time only)"],
  ["graphs", "Capturing CUDA graphs"], ["memory", "Memory plan"], ["adapters", "Loading LoRA adapters"],
  ["api", "API server up"], ["ready", "Ready"],
];
let startClock = null;

function onServerEvent(ev) {
  switch (ev.type) {
    case "status": renderStatus(ev); break;
    case "phase": if (S.status) { S.status.phases = [...(S.status.phases || []).filter((p) => !(p.key === ev.key && p.detail === ev.detail)), ev]; renderPhases(); } break;
    case "ready": break;
    case "log": appendLog(ev); break;
    case "idle_warning": showBanner(ev.seconds_left); break;
    case "idle_warning_cleared": hideBanner(); break;
    case "stopped": hideBanner(); refreshGpus(); break;
    case "warning": showError(ev.text); break;
  }
}

function renderStatus(st) {
  const prev = S.status && S.status.state;
  S.status = st;
  const pill = $("pill");
  pill.textContent = st.state; pill.className = "pill " + st.state;
  $("statusText").textContent = st.reason || "";
  $("stopBtn").disabled = $("stopBtn2").disabled = !(st.state === "ready" || st.state === "starting");
  $("startBtn").disabled = st.state === "starting" || st.state === "ready" || st.state === "stopping";
  $("idleLeft").textContent = st.idle_left_s != null ? `idle stop in ${fmt(st.idle_left_s)}` : "";
  if (st.state === "starting" && prev !== "starting") { startClock = Date.now(); $("startLog").textContent = ""; }
  $("progress").classList.toggle("hidden", st.state !== "starting");
  if (st.state === "error" && st.error) showError(errorText(st.error)); else if (st.state !== "error") $("errorBox").classList.add("hidden");
  if (prev && prev !== st.state && (st.state === "ready" || st.state === "stopped")) refreshGpus();
  renderPhases(); renderGpuInfo(); syncSelects();
}

function renderPhases() {
  const list = $("phaseList"); list.textContent = "";
  const got = (S.status && S.status.phases) || [];
  const keys = got.map((p) => p.key);
  const last = keys.length ? PHASES.findIndex(([k]) => k === keys[keys.length - 1]) : -1;
  PHASES.forEach(([key, label], i) => {
    if (key === "reattach") return;
    const mine = got.filter((p) => p.key === key);
    const li = el("li", "", label);
    if (mine.length) {
      li.className = "done";
      const det = mine.map((p) => p.detail).filter(Boolean).join(", ");
      if (det) li.append(el("span", "t", det));
      li.append(el("span", "t", `${mine[mine.length - 1].elapsed}s`));
    } else if (i === last + 1) li.className = "now";
    else if (i < last && key === "compile") { li.className = "skip"; li.append(el("span", "t", "cached, skipped")); }
    list.append(li);
  });
  const re = got.find((p) => p.key === "reattach");
  if (re) list.prepend(el("li", "done", `Found your running engine ${re.detail}`));
}

setInterval(() => {
  if (S.status && S.status.state === "starting" && startClock) $("progElapsed").textContent = fmt(Math.round((Date.now() - startClock) / 1000));
  if (S.status && S.status.state === "ready" && S.status.idle_left_s != null) {
    S.status.idle_left_s = Math.max(0, S.status.idle_left_s - 1);
    $("idleLeft").textContent = `idle stop in ${fmt(S.status.idle_left_s)}`;
  }
}, 1000);

function appendLog(ev) {
  const span = el("span", ev.harmless ? "harmless" : "", ev.line + "\n");
  const big = $("engineLog");
  if (!(ev.harmless && $("hideHarmless").checked)) { big.append(span.cloneNode(true)); trimPre(big); }
  const small = $("startLog");
  if (!ev.harmless) { small.append(span); trimPre(small); small.scrollTop = small.scrollHeight; }
}
function trimPre(pre) { while (pre.childNodes.length > 400) pre.removeChild(pre.firstChild); }

const HINTS = {
  auth: "Check the token at modal.com/settings/tokens. The ID starts with ak-, the secret with as-.",
  billing: "Open modal.com/settings → Usage and Billing, add a payment method or raise the spend limit, then press Start GPU.",
  gpu: "Modal is out of T4s for the moment. Wait a minute, then press Start GPU.",
  start_timeout: "Press Start GPU to try again. If it keeps failing, open the engine log on the GPU tab.",
  exited: "The engine stopped during start-up. The last log lines are above; press Start GPU to try again.",
};
function errorText(err) { return `${err.message}\n\n${HINTS[err.kind] || ""}`.trim(); }
function showError(text) { const b = $("errorBox"); b.textContent = text; b.classList.remove("hidden"); }

function showBanner(secs) {
  let left = secs;
  $("banner").classList.remove("hidden");
  const tick = () => { $("bannerText").textContent = `No activity: your GPU stops in ${fmt(left)} to save money.`; };
  tick(); clearInterval(showBanner.t);
  showBanner.t = setInterval(() => { left = Math.max(0, left - 1); tick(); }, 1000);
}
function hideBanner() { clearInterval(showBanner.t); $("banner").classList.add("hidden"); }
function fmt(s) { s = Math.max(0, s | 0); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }

// ------------------------------------------------------------------------------------------ orders table
function loadDb() {
  // This tab only (sessionStorage): a reload keeps your edits, a new tab or window starts from the shop's own orders.
  localStorage.removeItem(LS.db);   // copies saved by older versions of the page
  try { S.db = JSON.parse(sessionStorage.getItem(LS.db)); } catch { S.db = null; }
  if (!S.db || !S.db.orders) S.db = { rev: 1, orders: structuredClone(S.cfg.orders) };
}
function saveDb(bump) { if (bump) S.db.rev += 1; sessionStorage.setItem(LS.db, JSON.stringify(S.db)); renderDb(); }

function renderDb() {
  $("dbRev").textContent = `revision ${S.db.rev}`;
  const body = $("ordersBody"); body.textContent = "";
  for (const [id, o] of Object.entries(S.db.orders)) {
    const tr = el("tr");
    tr.append(el("td", "", id));
    const st = el("select");
    for (const v of ["processing", "shipped", "delivered", "refund sent", "cancelled", "lost in transit"]) {
      const op = el("option", "", v); op.value = v; if (v === o.status) op.selected = true; st.append(op);
    }
    if (![...st.options].some((x) => x.value === o.status)) { const op = el("option", "", o.status); op.selected = true; st.append(op); }
    st.onchange = () => { o.status = st.value; saveDb(true); };
    const dest = el("input"); dest.value = o.destination_region || "";
    dest.onchange = () => { o.destination_region = dest.value.slice(0, 40); saveDb(true); };
    const tdS = el("td"); tdS.append(st); const tdD = el("td"); tdD.append(dest);
    tr.append(tdS, tdD, el("td", "small", (o.items || []).map((i) => `${i.code} ${i.title}`).join("; ")));
    body.append(tr);
  }
}

// ------------------------------------------------------------------------------------------ guide + defaults
// The guide is shown in the empty chat and in the Guide dialog. Each step: what to do (a prompt to send, or a one-click
// change), then what to look for. Every step shows one feature of the assignment.
const guideSteps = () => GUIDE;
const GUIDE = [
  { title: "A tool call", acts: [{ send: "Where is my order 4417? It's been 9 days!!", short: "Ask: where is order 4417?" }],
    look: "The first message starts your GPU (about 2 minutes, longer the very first time; progress is shown). Then look for the blue step (why the backend made the model call a tool), the amber step lookup_order with the shop's data, and an answer that uses it: shipped 9 days ago, DHL, to Kenya." },
  { title: "Multi-turn: it remembers", acts: [{ send: "Which books are in that order?", short: "Ask: which books?" }],
    look: "\"That order\" only makes sense because the whole conversation is sent again with each message. Compare \"in\" (prompt tokens) with the first reply, and see \"cached\": vLLM reuses the part it has already seen." },
  { title: "Change the data, ask again",
    acts: [{ label: "Mark 4417 as lost in transit", short: "Mark 4417 lost", run: () => setOrder("4417", "lost in transit") }, { send: "Where is my order 4417 now?", short: "Ask again" }],
    look: "The answer follows the new status, not the earlier tool result. The orders on the right live in your browser and are sent with each message; you can edit any of them." },
  { title: "The LoRA adapters",
    acts: [{ send: "I want to return Sapiens from order 3301, it arrived damaged.", short: "Ask: return Sapiens" },
           { label: "Use the intent adapter only", short: "Intent adapter only", run: () => setModel("intent") },
           { send: "I want to return Sapiens from order 3301, it arrived damaged.", short: "Same message again" }],
    look: "The purple steps are two LoRA adapters on the same base model: intent names what you want, triage rates the ticket. With \"intent adapter only\" chosen, the same message gets the adapter's own trained answer instead of a reply." },
  { title: "Speed, measured while it streams", acts: [{ label: "Open the adapter arena", short: "Open adapter arena", run: () => openTab("arena") }],
    look: "The grey line under each reply: TTFT (time to the first token), ITL (the gap between tokens), tok/s, tokens in and out, cached. In the arena, the base model and both adapters answer the same prompt side by side." },
  { title: "Stop the GPU", acts: [{ label: "Open GPU & settings", short: "Open GPU & settings", run: () => openTab("gpu") }],
    look: "Press Stop GPU at the top when you are done. If you forget, it stops itself after the idle time chosen on that tab." },
];

const SGKEY = 'a5.sg';
const INTRO = 'Ask the help desk about an order, or use the suggested prompts below: six steps, each showing one feature (a tool call, multi-turn, changing the data, the LoRA adapters, speed, stopping the GPU).';
const FOOT = 'A 1.5B model will make mistakes: How it works → Known limitations lists the ones seen so far. Reset to defaults puts the model, temperature, conversation, orders and these steps back to how they started.';
// The suggestions strip between the chat and the message box. Collapsed: every step's options as short buttons.
// Expanded: the same steps with what to look for. A step is ticked once one of its options is used.
const SG = { open: localStorage.getItem(SGKEY + ".open") === "1",
  done: new Set((() => { try { return JSON.parse(sessionStorage.getItem(SGKEY + ".done")) || []; } catch { return []; } })()) };
function sgSave() { localStorage.setItem(SGKEY + ".open", SG.open ? "1" : "0"); sessionStorage.setItem(SGKEY + ".done", JSON.stringify([...SG.done])); }
function runAct(a, i) { SG.done.add(i); sgSave(); renderStrip(); if (a.send) send(a.send); else a.run(); }
function actButton(a, i, short) {
  const b = a.send ? el("button", "chip", short ? a.short : a.send) : el("button", "do", short ? a.short : a.label);
  b.type = "button"; b.title = a.send || a.label; b.onclick = () => runAct(a, i); return b;
}
function renderStrip() {
  const steps = guideSteps(), next = steps.findIndex((_, i) => !SG.done.has(i));
  $("sgProgress").textContent = next < 0 ? `all ${steps.length} steps tried ✓` :
    `${SG.done.size} of ${steps.length} tried · next: ${next + 1}. ${steps[next].title}`;
  $("sgToggle").textContent = SG.open ? "Hide explanations ▴" : "Show explanations ▾";
  document.body.classList.toggle("sg-open", SG.open);
  const body = $("sgBody"); body.textContent = "";
  if (!SG.open) {
    const flow = el("div", "sg-flow");
    steps.forEach((g, i) => {
      const grp = el("div", "sg-step" + (SG.done.has(i) ? " done" : "") + (i === next ? " next" : ""));
      grp.title = `${i + 1}. ${g.title}`;
      grp.append(el("span", "sg-num", SG.done.has(i) ? "✓" : String(i + 1)));
      for (const a of g.acts) grp.append(actButton(a, i, true));
      flow.append(grp);
    });
    body.append(flow);
  } else {
    const ol = el("ol", "guide");
    steps.forEach((g, i) => {
      const li = el("li", (SG.done.has(i) ? "done" : "") + (i === next ? " next" : ""));
      li.append(el("b", "", g.title));
      const acts = el("div", "acts"); for (const a of g.acts) acts.append(actButton(a, i, false));
      li.append(acts, el("p", "look", g.look)); ol.append(li);
    });
    body.append(ol, el("p", "guide-foot", FOOT));
  }
}
function showEmptyGuide() {
  const d = el("div", "empty"); d.id = "emptyHint";
  d.append(el("p", "", INTRO), el("p", "muted small", "Show explanations (below, on the right) says what each one demonstrates and what to look for."));
  $("messages").textContent = ""; $("messages").append(d);
}
function openTab(name) { document.querySelector(`.tabs button[data-tab="${name}"]`).click(); }
function setOrder(id, status) { if (S.db.orders[id]) { S.db.orders[id].status = status; saveDb(true); } }
function setModel(v) { $("modelSel").value = v; markChanged(); }

const DEFAULTS = { model: "helpdesk", temp: "0.3" };
function markChanged() {
  $("modelSel").closest("label").classList.toggle("changed", $("modelSel").value !== DEFAULTS.model);
  $("temp").closest("label").classList.toggle("changed", $("temp").value !== DEFAULTS.temp);
}
function resetAll() {
  const dbChanged = JSON.stringify(S.db.orders) !== JSON.stringify(S.cfg.orders);
  if ((S.history.length || dbChanged) &&
      !confirm("Reset to defaults? This clears the conversation, sets Model and Temperature back, and restores the orders.")) return;
  $("modelSel").value = DEFAULTS.model; $("temp").value = DEFAULTS.temp; $("tempVal").textContent = DEFAULTS.temp; markChanged();
  S.history = []; saveHistory(); showEmptyGuide(); SG.done.clear(); sgSave(); renderStrip();
  if (dbChanged) { S.db = { rev: S.db.rev + 1, orders: structuredClone(S.cfg.orders) }; saveDb(false); }
}

// ------------------------------------------------------------------------------------------ chat
function saveHistory() { sessionStorage.setItem(SS.history, JSON.stringify(S.history)); }

function addUser(text) { $("emptyHint")?.remove(); const d = el("div", "m-user", text); $("messages").append(d); scroll(); }
function scroll() { const m = $("messages"); m.scrollTop = m.scrollHeight; }

function renderHistory() {
  // After a page refresh: show the stored conversation (answers and tool steps, without metrics).
  for (const m of S.history) {
    if (m.role === "user") addUser(m.content);
    else if (m.role === "assistant" && m.content) { const b = el("div", "m-bot"); b.append(el("div", "answer", m.content)); $("messages").append(b); }
    else if (m.role === "tool") { const b = el("div", "m-bot"); b.append(step("tool", "tool result", m.content)); $("messages").append(b); }
  }
  scroll();
}

function step(kind, title, body) {
  const d = el("div", "step " + kind); d.append(el("b", "", title));
  if (body != null) d.append(el("pre", "", typeof body === "string" ? body : JSON.stringify(body)));
  return d;
}

function metricsLine(m, browserTtft) {
  const d = el("div", "metrics");
  const parts = [];
  if (m.round) parts.push(`round ${m.round}`);
  if (m.model) parts.push(m.model);
  if (m.tool_choice) parts.push(`tool_choice=${m.tool_choice}`);
  const add = (label, v, unit) => { if (v != null) parts.push([label, v + unit]); };
  add("TTFT", m.ttft_ms, " ms"); add("ITL", m.itl_ms, " ms"); add("", m.tok_s, " tok/s");
  add("out", m.completion_tokens, " tok"); add("in", m.prompt_tokens, " tok");
  if (m.cached_tokens != null) parts.push(["cached", `${m.cached_tokens}`]);
  if (m.finish_reason) parts.push(`finish=${m.finish_reason}`);
  if (browserTtft != null) parts.push(["browser TTFT", browserTtft + " ms"]);
  parts.forEach((p, i) => {
    if (i) d.append(" · ");
    if (Array.isArray(p)) { if (p[0]) d.append(p[0] + " "); d.append(el("b", "", p[1])); } else d.append(p);
  });
  return d;
}

async function send(text) {
  if (S.busy || !text.trim()) return;
  S.busy = true; $("sendBtn").disabled = true;
  addUser(text);
  const bot = el("div", "m-bot"); $("messages").append(bot);
  let answer = null; const t0 = performance.now(); let firstAt = null;
  const ensureAnswer = () => { if (!answer) { answer = el("div", "answer"); bot.append(answer); } return answer; };
  const body = { text, history: S.history, db: S.db, model: $("modelSel").value, temperature: +$("temp").value };
  const tag = `settings: ${$("modelSel").selectedOptions[0].textContent.split(":")[0]} · temperature ${body.temperature} · orders revision ${S.db.rev}`;
  try {
    await withSession(() => sse("/api/chat", body, (ev) => {
      switch (ev.type) {
        case "waiting": bot.append(step("policy", ev.text)); break;
        case "specialist": {
          if (ev.name === "intent") bot.append(step("spec", `intent adapter (${ev.ms} ms) → ${ev.label}`, ev.raw));
          else bot.append(step("spec", `triage adapter's opinion (${ev.ms} ms, ran next to the answer; not given to the model)`,
            ev.json ? JSON.stringify(ev.json) : ev.raw));
          break;
        }
        case "policy": bot.append(step("policy", `tool_choice: ${ev.tool_choice}`, ev.reason)); break;
        case "token": if (firstAt == null) firstAt = Math.round(performance.now() - t0); ensureAnswer().textContent += ev.text; scroll(); break;
        case "discard_text": if (answer) { answer.remove(); answer = null; } break;
        case "tool": bot.append(step("tool", `tool call: ${ev.name}(${ev.arguments})`, ev.result)); answer = null; break;
        case "metrics": bot.append(metricsLine(ev, firstAt)); firstAt = null; break;
        case "warning": bot.append(step("warn", ev.text)); break;
        case "done":
          S.history.push(...ev.new_messages); saveHistory();
          bot.append(el("div", "metrics", `turn ${ev.turn_ms} ms in total`), el("div", "settings-tag", tag));
          break;
        case "error": bot.append(step("warn", "Error", ev.message)); break;
      }
      scroll();
    }));
  } catch (e) {
    bot.append(step("warn", "Error", e.message));
  } finally {
    S.busy = false; $("sendBtn").disabled = false; scroll();
  }
}

async function showPrompt() {
  try {
    const d = await withSession(() => api("/api/prompt", { history: S.history, text: $("chatInput").value }));
    $("promptMeta").textContent = `${d.tokens} tokens${d.includes_tools ? ", tools included" : ""}`;
    $("promptText").textContent = d.prompt;
    $("promptDlg").showModal();
  } catch (e) { alert(e.message); }
}

// ------------------------------------------------------------------------------------------ arena
async function runArena() {
  const models = [...document.querySelectorAll(".a-model:checked")].map((c) => c.value);
  const prompt = $("arenaPrompt").value.trim();
  if (!models.length || !prompt) return;
  const lanes = $("lanes"); lanes.textContent = "";
  const L = {};
  for (const m of models) {
    const box = el("div", "lane"); box.append(el("h4", "", m === "qwen25" ? "base (qwen25)" : `${m} adapter`));
    const out = el("div", "out"); box.append(out); lanes.append(box); L[m] = { box, out };
  }
  $("arenaRun").disabled = true; $("arenaSummary").textContent = "running…";
  try {
    await withSession(() => sse("/api/arena", { prompt, models, together: $("arenaMode").value === "1" }, (ev) => {
      if (ev.type === "token") L[ev.lane].out.textContent += ev.text;
      else if (ev.type === "metrics") L[ev.lane].box.append(metricsLine(ev));
      else if (ev.type === "lane_error") L[ev.lane].box.append(step("warn", "Error", ev.message));
      else if (ev.type === "waiting") $("arenaSummary").textContent = ev.text;
      else if (ev.type === "done") $("arenaSummary").textContent = `${ev.together ? "together" : "one after another"}: ${ev.wall_ms} ms wall time`;
      else if (ev.type === "error") $("arenaSummary").textContent = "Error: " + ev.message;
    }));
  } catch (e) { $("arenaSummary").textContent = "Error: " + e.message; }
  finally { $("arenaRun").disabled = false; }
}

// ------------------------------------------------------------------------------------------ GPU tab
function renderGpuInfo() {
  const st = S.status; if (!st) return;
  const dl = $("gpuInfo"); dl.textContent = "";
  const row = (k, v) => { dl.append(el("dt", "", k), el("dd", "", v)); };
  row("State", `${st.state}${st.reason ? " (" + st.reason + ")" : ""}`);
  row("Engine", `vLLM · ${st.base_model}`);
  row("Models", (st.models || []).join(", "));
  row("Sandbox", st.sandbox_id || "—");
  if (st.idle_left_s != null) row("Idle stop in", fmt(st.idle_left_s));
}

async function refreshGpus() {
  if (!S.sid) return;
  const ul = $("gpuList");
  try {
    const d = await withSession(() => api("/api/gpus"));
    ul.textContent = "";
    if (!d.running.length) { ul.append(el("li", "muted", "No GPU of this site is running on your account.")); return; }
    for (const g of d.running) {
      const li = el("li");
      const since = g.started ? `, started ${new Date(g.started * 1000).toLocaleTimeString()}` : "";
      li.append(el("span", "", `${g.id} · ${g.engine}${since}`));
      const b = el("button", "danger small", "Terminate");
      b.onclick = async () => { b.disabled = true; await withSession(() => api("/api/stop", { sandbox_id: g.id })).catch((e) => alert(e.message)); refreshGpus(); };
      li.append(b); ul.append(li);
    }
  } catch (e) { ul.textContent = ""; ul.append(el("li", "muted", "Could not list: " + e.message)); }
}

function fillSelect(sel, choices, value) {
  sel.textContent = "";
  for (const c of choices) { const o = el("option", "", String(c)); o.value = c; if (c === value) o.selected = true; sel.append(o); }
}
function syncSelects() {
  if (!S.status) return;
  if (document.activeElement !== $("idleSel")) $("idleSel").value = S.status.idle_minutes;
  if (document.activeElement !== $("awaySel")) $("awaySel").value = S.status.tab_away_minutes;
}

async function stopGpu() {
  $("stopBtn").disabled = $("stopBtn2").disabled = true;
  try { await withSession(() => api("/api/stop")); } catch (e) { showError(e.message); }
}

// ------------------------------------------------------------------------------------------ wiring
async function init() {
  S.cfg = await (await fetch("/api/config")).json();
  fillSelect($("idleSel0"), S.cfg.idle_choices, +(localStorage.getItem(LS.idle) || 15));
  fillSelect($("idleSel"), S.cfg.idle_choices, 15);
  fillSelect($("awaySel"), S.cfg.tab_away_choices, 60);
  if (S.cfg.fake) document.querySelector(".sub").textContent += " · FAKE ENGINE (no GPU, canned answers)";
  for (const t of S.cfg.tools) $("toolList").append(el("li", "", `${t.function.name}: ${t.function.description}`));
  loadDb(); renderDb();
  try { S.history = JSON.parse(sessionStorage.getItem(SS.history)) || []; } catch { S.history = []; }
  showEmptyGuide(); renderHistory(); markChanged(); renderStrip();

  document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("hidden", t.id !== "tab-" + b.dataset.tab));
    if (b.dataset.tab === "gpu") refreshGpus();
  });
  $("connectBtn").onclick = async () => {
    const id = $("tokId").value.trim(), secret = $("tokSecret").value.trim();
    if (!id || !secret) return setMsg("Paste both the token ID and the secret.", true);
    $("connectBtn").disabled = true; setMsg("Checking the token with Modal…");
    localStorage.setItem(LS.idle, $("idleSel0").value);
    try { await connect(id, secret, false); $("tokSecret").value = ""; setMsg(""); }
    catch (e) { setMsg(e.message, true); }
    finally { $("connectBtn").disabled = false; }
  };
  $("stopBtn").onclick = $("stopBtn2").onclick = stopGpu;
  $("startBtn").onclick = () => withSession(() => api("/api/start")).catch((e) => showError(e.message));
  $("keepBtn").onclick = () => { hideBanner(); withSession(() => api("/api/keepalive")).then(renderStatus).catch(() => {}); };
  $("idleSel").onchange = () => withSession(() => api("/api/settings", { idle_minutes: +$("idleSel").value })).catch((e) => showError(e.message));
  $("awaySel").onchange = () => withSession(() => api("/api/settings", { tab_away_minutes: +$("awaySel").value })).catch((e) => showError(e.message));
  $("gpuRefresh").onclick = refreshGpus;
  $("forgetBtn").onclick = async () => {
    await api("/api/disconnect").catch(() => {});
    localStorage.removeItem(LS.token); S.token = null; S.history = []; saveHistory();
    showConnect("Disconnected. Your token was removed from this browser and from the server's memory.");
  };
  $("showLog").onchange = () => $("startLog").classList.toggle("hidden", !$("showLog").checked);
  $("hideHarmless").onchange = () => { $("engineLog").textContent = ""; };
  $("temp").oninput = () => { $("tempVal").textContent = $("temp").value; markChanged(); };
  $("modelSel").onchange = markChanged;
  $("newChat").onclick = () => { S.history = []; saveHistory(); showEmptyGuide(); };
  $("resetAll").onclick = resetAll;
  $("sgToggle").onclick = () => { SG.open = !SG.open; sgSave(); renderStrip(); };
  $("resetDb").onclick = () => { S.db = { rev: S.db.rev + 1, orders: structuredClone(S.cfg.orders) }; saveDb(false); };
  $("chatForm").onsubmit = (e) => { e.preventDefault(); const t = $("chatInput").value; $("chatInput").value = ""; send(t); };
  $("chatInput").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chatForm").requestSubmit(); } };
  document.querySelectorAll(".a-preset").forEach((c) => c.onclick = () => { $("arenaPrompt").value = c.textContent; });
  $("arenaRun").onclick = runArena;
  $("promptBtn").onclick = showPrompt;
  $("promptClose").onclick = () => $("promptDlg").close();

  const saved = localStorage.getItem(LS.token);
  if (saved) {
    try {
      const t = JSON.parse(saved); $("remember").checked = true;
      setMsg("Reconnecting with the token remembered in this browser…");
      await connect(t.id, t.secret, true);
    } catch (e) { setMsg(e.message, true); }
  }
}

init();
