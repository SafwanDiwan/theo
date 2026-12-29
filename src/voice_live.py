"""Real-time Gemini Live voice bridge for Theodore (Theo).

Serves a lightweight, zero-build browser UI over Starlette + WebSockets so
you can talk live to Theo from a Mac, Linux desktop, or phone (via Tailscale)
with zero native audio dependencies (no PortAudio/PyAudio needed).

Every Live call shares Theo's SQLite memory, rules, plugins, MCP tools,
``web_search``, and ``ask_strong_model``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from typing import Any, Awaitable, Callable

from google.genai import types
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from src.brain import TheoBrain

logger = logging.getLogger("theo.voice_live")

VOICE_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Theodore (Theo) — Live Voice</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1115;
      --panel: #171b22;
      --border: #2a313d;
      --text: #eef1f5;
      --muted: #98a2b3;
      --accent: #4f8cff;
      --danger: #ef4444;
      --ok: #22c55e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      justify-content: center;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    main {
      width: 100%;
      max-width: 720px;
      padding: 28px 20px 40px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    h1 { margin: 0; font-size: 1.35rem; font-weight: 650; }
    .pill {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.8rem;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
    }
    .pill.live { color: #bbf7d0; border-color: #166534; background: #052e16; }
    .controls {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }
    button {
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      border-radius: 10px;
      padding: 11px 18px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.stop { background: var(--danger); border-color: var(--danger); color: #fff; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .log {
      flex: 1;
      min-height: 320px;
      max-height: 62vh;
      overflow-y: auto;
      padding: 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--panel);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .entry { line-height: 1.45; font-size: 0.94rem; white-space: pre-wrap; }
    .entry strong { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; margin-right: 6px; }
    .entry.user strong { color: #93c5fd; }
    .entry.model strong { color: #86efac; }
    .entry.tool { color: var(--muted); font-size: 0.84rem; }
    .entry.error { color: #fca5a5; }
    .plugin-card {
      border: 1px solid #334155;
      background: #0b1220;
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .plugin-card pre {
      margin: 0;
      max-height: 220px;
      overflow: auto;
      padding: 8px;
      background: #06090f;
      border-radius: 6px;
      font-size: 0.78rem;
      color: #cbd5e1;
    }
    .plugin-warn { color: #fbbf24; font-size: 0.82rem; }
    .plugin-actions { display: flex; gap: 8px; flex-wrap: wrap; }
    .plugin-actions button { padding: 7px 12px; font-size: 0.82rem; }
    .hint { color: var(--muted); font-size: 0.83rem; margin: 0; }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Theodore (Theo) — Live Voice</h1>
      <span id="status" class="pill">Offline</span>
    </header>
    <div class="controls">
      <button id="toggleBtn" class="primary">Start Live Call</button>
      <button id="muteBtn" disabled>Mute Mic</button>
      <span id="modelBadge" class="pill"></span>
    </div>
    <div id="log" class="log"></div>
    <form id="textForm" class="controls">
      <input id="textInput" type="text" placeholder="Or type a message / paste a URL or code…" style="flex:1;padding:11px 14px;border-radius:10px;border:1px solid var(--border);background:var(--panel);color:var(--text);font-size:0.94rem;" />
      <button id="sendBtn" type="submit" disabled>Send</button>
    </form>
    <p class="hint">Uses your browser microphone (or typed messages) over a local WebSocket to Gemini Live. You can interrupt Theo mid-sentence.</p>
  </main>
  <script>
    const statusEl = document.getElementById("status");
    const toggleBtn = document.getElementById("toggleBtn");
    const muteBtn = document.getElementById("muteBtn");
    const modelBadge = document.getElementById("modelBadge");
    const logEl = document.getElementById("log");
    const textForm = document.getElementById("textForm");
    const textInput = document.getElementById("textInput");
    const sendBtn = document.getElementById("sendBtn");

    let ws = null;
    let micCtx = null;
    let playCtx = null;
    let stream = null;
    let processor = null;
    let muted = false;
    let nextPlayTime = 0;
    let activeSources = [];
    let currentLine = { role: null, node: null };

    function setStatus(text, isLive = false) {
      statusEl.textContent = text;
      statusEl.className = isLive ? "pill live" : "pill";
    }

    function appendEntry(role, label, text, merge = false) {
      if (merge && currentLine.role === role && currentLine.node) {
        currentLine.node.lastChild.textContent += text;
        logEl.scrollTop = logEl.scrollHeight;
        return;
      }
      const div = document.createElement("div");
      div.className = "entry " + role;
      const strong = document.createElement("strong");
      strong.textContent = label;
      const span = document.createElement("span");
      span.textContent = text;
      div.appendChild(strong);
      div.appendChild(span);
      logEl.appendChild(div);
      logEl.scrollTop = logEl.scrollHeight;
      currentLine = merge ? { role, node: div } : { role: null, node: null };
    }

    function renderPluginCard(approval) {
      const card = document.createElement("div");
      card.className = "plugin-card";
      const title = document.createElement("div");
      const b = document.createElement("strong");
      b.textContent = "Plugin Draft: " + approval.plugin_name;
      title.appendChild(b);
      card.appendChild(title);
      if (approval.summary) {
        const s = document.createElement("div");
        s.textContent = approval.summary;
        card.appendChild(s);
      }
      if (approval.missing_deps && approval.missing_deps.length) {
        const w = document.createElement("div");
        w.className = "plugin-warn";
        w.textContent = "Missing package(s): " + approval.missing_deps.join(", ");
        card.appendChild(w);
      }
      if (approval.missing_env_vars && approval.missing_env_vars.length) {
        const w = document.createElement("div");
        w.className = "plugin-warn";
        w.textContent = "Unset env var(s): " + approval.missing_env_vars.join(", ");
        card.appendChild(w);
      }
      const pre = document.createElement("pre");
      pre.textContent = approval.code || "";
      card.appendChild(pre);

      const actions = document.createElement("div");
      actions.className = "plugin-actions";
      const sendDecision = (action) => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        actions.querySelectorAll("button").forEach((btn) => (btn.disabled = true));
        ws.send(JSON.stringify({ type: "plugin_decision", action, plugin_name: approval.plugin_name }));
      };
      if (approval.missing_deps && approval.missing_deps.length) {
        const instBtn = document.createElement("button");
        instBtn.className = "primary";
        instBtn.textContent = "Install & Approve";
        instBtn.onclick = () => sendDecision("install_approve");
        actions.appendChild(instBtn);
      }
      const okBtn = document.createElement("button");
      okBtn.className = (approval.missing_deps && approval.missing_deps.length) ? "" : "primary";
      okBtn.textContent = "Approve";
      okBtn.onclick = () => sendDecision("approve");
      const checkBtn = document.createElement("button");
      checkBtn.textContent = "Dry-Check";
      checkBtn.onclick = () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "plugin_decision", action: "check", plugin_name: approval.plugin_name }));
        }
      };
      const rejBtn = document.createElement("button");
      rejBtn.textContent = "Reject";
      rejBtn.onclick = () => sendDecision("reject");
      actions.appendChild(okBtn);
      actions.appendChild(checkBtn);
      actions.appendChild(rejBtn);
      card.appendChild(actions);
      logEl.appendChild(card);
      logEl.scrollTop = logEl.scrollHeight;
    }

    function stopPlayback() {
      for (const s of activeSources) {
        try { s.stop(); } catch (_) {}
      }
      activeSources = [];
      if (playCtx) nextPlayTime = playCtx.currentTime;
    }

    function schedulePcm24k(arrayBuffer) {
      if (!playCtx) return;
      const int16 = new Int16Array(arrayBuffer);
      if (!int16.length) return;
      const float32 = new Float32Array(int16.length);
      for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / 32768;
      }
      const audioBuf = playCtx.createBuffer(1, float32.length, 24000);
      audioBuf.copyToChannel(float32, 0);
      const src = playCtx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(playCtx.destination);
      const startAt = Math.max(playCtx.currentTime, nextPlayTime);
      src.start(startAt);
      nextPlayTime = startAt + audioBuf.duration;
      activeSources.push(src);
      src.onended = () => {
        activeSources = activeSources.filter((x) => x !== src);
      };
    }

    function floatTo16kPcm(float32, inRate) {
      const outRate = 16000;
      const ratio = inRate / outRate;
      const outLen = Math.max(1, Math.floor(float32.length / ratio));
      const out = new Int16Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const idx = Math.floor(i * ratio);
        const s = Math.max(-1, Math.min(1, float32[idx] || 0));
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return out.buffer;
    }

    async function startCall() {
      toggleBtn.disabled = true;
      setStatus("Connecting…");
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        micCtx = new (window.AudioContext || window.webkitAudioContext)();
        playCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
        await micCtx.resume();
        await playCtx.resume();
        nextPlayTime = playCtx.currentTime;

        const proto = location.protocol === "https:" ? "wss" : "ws";
        ws = new WebSocket(`${proto}://${location.host}/ws`);
        ws.binaryType = "arraybuffer";

        ws.onmessage = (ev) => {
          if (ev.data instanceof ArrayBuffer) {
            schedulePcm24k(ev.data);
            return;
          }
          let msg;
          try { msg = JSON.parse(ev.data); } catch (_) { return; }
          if (msg.type === "ready") {
            modelBadge.textContent = msg.model;
            setStatus("Live", true);
            toggleBtn.textContent = "End Call";
            toggleBtn.className = "stop";
            toggleBtn.disabled = false;
            muteBtn.disabled = false;
            sendBtn.disabled = false;
          } else if (msg.type === "user_transcript") {
            appendEntry("user", "You", msg.text, true);
          } else if (msg.type === "model_transcript") {
            appendEntry("model", "Theo", msg.text, true);
          } else if (msg.type === "turn_complete") {
            currentLine = { role: null, node: null };
          } else if (msg.type === "interrupted") {
            stopPlayback();
            currentLine = { role: null, node: null };
          } else if (msg.type === "tool") {
            appendEntry("tool", "Tool", msg.text, false);
          } else if (msg.type === "plugin_approval") {
            renderPluginCard(msg.approval);
          } else if (msg.type === "plugin_status") {
            appendEntry("tool", "Plugin", msg.text, false);
          } else if (msg.type === "error") {
            appendEntry("error", "Error", msg.text, false);
          }
        };

        ws.onclose = () => endCall(false);
        ws.onerror = () => appendEntry("error", "Error", "WebSocket connection error.", false);

        const source = micCtx.createMediaStreamSource(stream);
        processor = micCtx.createScriptProcessor(4096, 1, 1);
        source.connect(processor);
        processor.connect(micCtx.destination);
        processor.onaudioprocess = (e) => {
          if (muted || !ws || ws.readyState !== WebSocket.OPEN) return;
          const pcm = floatTo16kPcm(e.inputBuffer.getChannelData(0), micCtx.sampleRate);
          ws.send(pcm);
        };
      } catch (err) {
        appendEntry("error", "Error", err.message || String(err), false);
        endCall(false);
      }
    }

    function endCall(closeWs = true) {
      stopPlayback();
      if (processor) { processor.disconnect(); processor = null; }
      if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
      if (micCtx) { micCtx.close(); micCtx = null; }
      if (playCtx) { playCtx.close(); playCtx = null; }
      if (closeWs && ws) { const old = ws; ws = null; old.close(); } else { ws = null; }
      muted = false;
      muteBtn.textContent = "Mute Mic";
      muteBtn.disabled = true;
      sendBtn.disabled = true;
      toggleBtn.textContent = "Start Live Call";
      toggleBtn.className = "primary";
      toggleBtn.disabled = false;
      setStatus("Offline", false);
      currentLine = { role: null, node: null };
    }

    toggleBtn.addEventListener("click", () => (ws ? endCall(true) : startCall()));
    muteBtn.addEventListener("click", () => {
      muted = !muted;
      muteBtn.textContent = muted ? "Unmute Mic" : "Mute Mic";
    });
    textForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const val = textInput.value.trim();
      if (!val || !ws || ws.readyState !== WebSocket.OPEN) return;
      appendEntry("user", "You", val, false);
      ws.send(JSON.stringify({ type: "text", text: val }));
      textInput.value = "";
    });
  </script>
</body>
</html>
"""


def _build_live_config(brain: TheoBrain, declarations: list[types.FunctionDeclaration]) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=brain.build_system_instruction(),
        tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
            )
        ),
    )


async def _handle_live_websocket(ws: WebSocket, brain: TheoBrain) -> None:
    await ws.accept()
    live_models = list(brain.settings.gemini_live_models)
    if not live_models:
        await ws.send_json({"type": "error", "text": "No GEMINI_LIVE_MODELS configured."})
        await ws.close()
        return

    declarations, core_dispatch = brain._build_unified_tools()
    config = _build_live_config(brain, declarations)

    last_err: Exception | None = None
    for model_name in live_models:
        try:
            async with brain.beta_client.aio.live.connect(model=model_name, config=config) as session:
                logger.info("Gemini Live connected using model '%s'", model_name)
                await ws.send_json({"type": "ready", "model": model_name})
                await _relay_session(ws, session, brain, core_dispatch)
                return
        except WebSocketDisconnect:
            return
        except Exception as exc:
            last_err = exc
            logger.warning("Gemini Live model '%s' failed (%s); trying next...", model_name, exc)

    await ws.send_json(
        {
            "type": "error",
            "text": f"All Gemini Live models failed: {type(last_err).__name__}: {last_err}",
        }
    )
    await ws.close()


async def _relay_session(
    ws: WebSocket,
    session: Any,
    brain: TheoBrain,
    core_dispatch: dict[str, Any],
) -> None:
    user_buf: list[str] = []
    model_buf: list[str] = []

    def _flush_transcripts() -> None:
        user_text = "".join(user_buf).strip()
        model_text = "".join(model_buf).strip()
        if user_text:
            brain.memory.add_message(role="user", content=user_text, source="live_voice")
            user_buf.clear()
        if model_text:
            brain.memory.add_message(role="model", content=model_text, source="live_voice")
            model_buf.clear()

    async def browser_to_gemini() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                if raw_bytes:
                    await session.send_realtime_input(
                        audio=types.Blob(data=raw_bytes, mime_type="audio/pcm;rate=16000")
                    )
                    continue
                raw_text = msg.get("text")
                if raw_text:
                    try:
                        payload = json.loads(raw_text)
                        msg_type = payload.get("type")
                        if msg_type == "text" and payload.get("text"):
                            await session.send_realtime_input(text=str(payload["text"]))
                        elif msg_type == "plugin_decision":
                            await _handle_live_plugin_decision(ws, session, brain, payload)
                    except json.JSONDecodeError:
                        await session.send_realtime_input(text=raw_text)
        except WebSocketDisconnect:
            pass

    async def gemini_to_browser() -> None:
        async for message in session.receive():
            server_content = getattr(message, "server_content", None)
            if server_content is not None:
                if getattr(server_content, "interrupted", False):
                    _flush_transcripts()
                    await ws.send_json({"type": "interrupted"})

                in_tr = getattr(server_content, "input_transcription", None)
                if in_tr and getattr(in_tr, "text", None):
                    user_buf.append(str(in_tr.text))
                    await ws.send_json({"type": "user_transcript", "text": str(in_tr.text)})

                out_tr = getattr(server_content, "output_transcription", None)
                if out_tr and getattr(out_tr, "text", None):
                    model_buf.append(str(out_tr.text))
                    await ws.send_json({"type": "model_transcript", "text": str(out_tr.text)})

                model_turn = getattr(server_content, "model_turn", None)
                if model_turn and getattr(model_turn, "parts", None):
                    for part in model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            await ws.send_bytes(bytes(inline.data))

                if getattr(server_content, "turn_complete", False):
                    _flush_transcripts()
                    await ws.send_json({"type": "turn_complete"})

            tool_call = getattr(message, "tool_call", None)
            if tool_call and getattr(tool_call, "function_calls", None):
                responses: list[types.FunctionResponse] = []
                for fc in tool_call.function_calls:
                    fn_name = fc.name or ""
                    fn_args = dict(fc.args) if fc.args else {}
                    await ws.send_json({"type": "tool", "text": f"{fn_name}({fn_args})"})
                    result = await brain._dispatch_tool(fn_name, fn_args, core_dispatch)
                    responses.append(
                        types.FunctionResponse(
                            id=getattr(fc, "id", None),
                            name=fn_name,
                            response=result,
                        )
                    )
                await session.send_tool_response(function_responses=responses)
                for approval in brain.core_tools.pop_pending_approvals():
                    await ws.send_json({"type": "plugin_approval", "approval": approval})

    try:
        tasks = [
            asyncio.create_task(browser_to_gemini()),
            asyncio.create_task(gemini_to_browser()),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            # Propagate unexpected errors unless it's a normal disconnect
            exc = task.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                raise exc
    finally:
        _flush_transcripts()


async def _handle_live_plugin_decision(
    ws: WebSocket,
    session: Any,
    brain: TheoBrain,
    payload: dict[str, Any],
) -> None:
    action = str(payload.get("action") or "").strip().lower()
    plugin_name = str(payload.get("plugin_name") or "").strip()
    if not plugin_name:
        return
    pm = brain.plugin_manager
    if action == "check":
        res = await asyncio.to_thread(pm.dry_check_plugin, plugin_name)
        status = "Dry-check passed." if res["ok"] else f"Dry-check issues: {'; '.join(res['errors'])}"
        await ws.send_json({"type": "plugin_status", "text": f"{plugin_name}: {status}"})
        return
    if action == "reject":
        res = pm.reject_plugin(plugin_name)
        msg = f"Rejected '{plugin_name}'." if res["ok"] else f"Could not reject '{plugin_name}'."
        await ws.send_json({"type": "plugin_status", "text": msg})
        return
    if action == "install_approve":
        await ws.send_json({"type": "plugin_status", "text": f"Installing deps for '{plugin_name}'..."})
        res = await asyncio.to_thread(pm.approve_plugin_with_deps, plugin_name)
    elif action == "approve":
        res = await asyncio.to_thread(pm.approve_plugin, plugin_name)
    else:
        await ws.send_json({"type": "plugin_status", "text": f"Unknown plugin action: {action}"})
        return

    if res["ok"]:
        await ws.send_json(
            {
                "type": "plugin_status",
                "text": f"Approved & hot-loaded '{plugin_name}' (function: {res['entry_function']}).",
            }
        )
    else:
        err = res.get("error", "unknown error")
        await ws.send_json({"type": "plugin_status", "text": f"Failed '{plugin_name}': {err}"})
        # Feed error straight back into the live call so Theo can self-debug
        await session.send_realtime_input(
            text=f"[SYSTEM ERROR] Approving plugin '{plugin_name}' failed: {err}. Please diagnose and fix it."
        )


def _is_webhook_authorized(request: Request, secret: str) -> bool:
    if secret:
        auth_header = request.headers.get("authorization", "")
        token = auth_header.removeprefix("Bearer ").strip() if auth_header.lower().startswith("bearer ") else ""
        if not token:
            token = request.headers.get("x-theo-secret", "").strip()
        return bool(token) and hmac.compare_digest(token, secret)
    # Without a configured secret, allow only loopback requests
    client_host = request.client.host if request.client else ""
    return client_host in ("127.0.0.1", "::1", "localhost")


def create_voice_app(
    brain: TheoBrain,
    *,
    webhook_secret: str = "",
    notify_callback: Callable[[str], Awaitable[None]] | None = None,
) -> Starlette:
    """Create the Starlette app serving Gemini Live Voice UI, /event webhook, and /health."""

    async def index(_request: Request) -> HTMLResponse:
        return HTMLResponse(VOICE_UI_HTML)

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "model": brain.settings.gemini_model,
                "active_plugins": len(brain.plugin_manager.list_active_plugins()),
                "active_schedules": len(brain.memory.get_active_schedules()),
            }
        )

    async def event_webhook(request: Request) -> JSONResponse:
        if not _is_webhook_authorized(request, webhook_secret):
            return JSONResponse({"ok": False, "error": "Unauthorized"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)
        event_text = str(body.get("event") or body.get("text") or "").strip()
        if not event_text:
            return JSONResponse({"ok": False, "error": "Missing 'event' or 'text' field"}, status_code=400)
        source = str(body.get("source") or "webhook").strip()[:40] or "webhook"
        notify = bool(body.get("notify", False))
        try:
            result = await brain.process_input(event_text, source=source, is_automation_event=True)
        except Exception as exc:
            logger.exception("Webhook event processing failed")
            return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)

        if notify and notify_callback is not None:
            try:
                await notify_callback(result.reply)
            except Exception as exc:
                logger.warning("Failed to forward webhook reply to Telegram: %s", exc)

        return JSONResponse(
            {
                "ok": True,
                "reply": result.reply,
                "tool_calls": [tc["name"] for tc in result.tool_calls],
            }
        )

    async def ws_endpoint(ws: WebSocket) -> None:
        await _handle_live_websocket(ws, brain)

    return Starlette(
        routes=[
            Route("/", index),
            Route("/health", health, methods=["GET"]),
            Route("/event", event_webhook, methods=["POST"]),
            WebSocketRoute("/ws", ws_endpoint),
        ]
    )


async def start_voice_server_handle(
    brain: TheoBrain,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    webhook_secret: str = "",
    notify_callback: Callable[[str], Awaitable[None]] | None = None,
) -> tuple[Any, asyncio.Task[None]]:
    """Start the Live Voice + /event server as a background task inside an existing loop."""
    import uvicorn

    if host == "0.0.0.0" and not webhook_secret:
        logger.warning(
            "Voice/webhook server is bound to 0.0.0.0 without THEO_WEBHOOK_SECRET. "
            "Prefer Tailscale or 127.0.0.1 (and set THEO_WEBHOOK_SECRET for remote webhooks)."
        )
    app = create_voice_app(brain, webhook_secret=webhook_secret, notify_callback=notify_callback)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    logger.info("Theo Live Voice UI + /event webhook running at http://%s:%d", host, port)
    return server, task


async def run_voice_server(
    brain: TheoBrain,
    host: str = "127.0.0.1",
    port: int = 8765,
    webhook_secret: str = "",
    notify_callback: Callable[[str], Awaitable[None]] | None = None,
) -> None:
    """Run the local Gemini Live voice UI + /event webhook with uvicorn."""
    _, task = await start_voice_server_handle(
        brain,
        host=host,
        port=port,
        webhook_secret=webhook_secret,
        notify_callback=notify_callback,
    )
    await task
