"""Entry point for Theodore (Theo): Telegram bot + CLI mode."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import sys
from typing import Any

from google.genai import types
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.brain import TheoBrain
from src.config import BASE_DIR, ENV_PATH, Settings, reload_env
from src.mcp_client import MCPClientManager
from src.memory import MemoryStore
from src.plugin_manager import PluginManager
from src.scheduler import TheoScheduler
from src.setup_wizard import ensure_configured, run_setup_wizard
from src.tools import CoreTools

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("theo.main")

TELEGRAM_MAX_LEN = 4096


def _is_automation_trigger(text: str, triggers: tuple[str, ...]) -> bool:
    stripped = text.strip()
    if stripped.upper().startswith("[AUTOMATION]"):
        return True
    lower = stripped.lower()
    return any(lower == t.lower() for t in triggers)


def _strip_automation_prefix(text: str) -> str:
    stripped = text.strip()
    if stripped.upper().startswith("[AUTOMATION]"):
        return stripped[len("[AUTOMATION]") :].strip() or stripped
    return stripped


def _chunk_text(text: str, max_len: int = TELEGRAM_MAX_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = max_len
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip("\n")
    return chunks


class TheoApp:
    """Wires together memory, plugin manager, MCP client, brain, and Telegram handlers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self.memory = MemoryStore(settings.db_path)
        self.plugin_manager = PluginManager(
            base_dir=settings.base_dir,
            plugins_dir=settings.plugins_dir,
            staging_dir=settings.plugins_staging_dir,
            disabled_dir=settings.plugins_disabled_dir,
            memory=self.memory,
        )
        self.mcp_client = MCPClientManager(settings.mcp_config_path)
        self.core_tools = CoreTools(settings, self.memory, self.plugin_manager)
        self.brain = TheoBrain(
            settings=settings,
            memory=self.memory,
            plugin_manager=self.plugin_manager,
            mcp_client=self.mcp_client,
            core_tools=self.core_tools,
        )
        self._turn_lock = asyncio.Lock()
        self._voice_reply_enabled = False
        self._scheduler: TheoScheduler | None = None
        self._voice_server: Any = None
        self._voice_task: asyncio.Task[None] | None = None
        self._tg_app: Application | None = None

    def _is_authorized(self, update: Update) -> bool:
        allowed = self.settings.telegram_allowed_user_id
        user = update.effective_user
        if allowed is None or user is None:
            return False
        return user.id == allowed

    async def _send_proactive_message(self, text: str) -> None:
        if self._tg_app is None or self.settings.telegram_allowed_user_id is None:
            return
        for chunk in _chunk_text(text):
            await self._tg_app.bot.send_message(
                chat_id=self.settings.telegram_allowed_user_id,
                text=chunk,
            )

    async def _on_schedule_trigger(self, sched: dict[str, Any]) -> None:
        prompt = str(sched.get("prompt") or "").strip()
        mode = str(sched.get("mode") or "notify").lower()
        if not prompt:
            return
        if mode == "agent":
            async with self._turn_lock:
                result = await self.brain.process_input(
                    f"[SCHEDULED TASK] {prompt}",
                    source="scheduler",
                )
            await self._send_proactive_message(result.reply)
        else:
            await self._send_proactive_message(f"⏰ Reminder: {prompt}")

    async def post_init(self, application: Application) -> None:
        self._tg_app = application
        loaded = self.plugin_manager.load_all_plugins()
        logger.info("Active plugins loaded: %s", loaded or "none")
        mcp_result = await self.mcp_client.connect_all()
        logger.info(
            "MCP startup complete: connected=%s, tools=%d, errors=%s",
            mcp_result["connected"],
            mcp_result["tools"],
            mcp_result["errors"],
        )

        # Start persistent SQLite scheduler
        self._scheduler = TheoScheduler(
            memory=self.memory,
            on_trigger=self._on_schedule_trigger,
            timezone_name=self.settings.timezone,
        )
        self._scheduler.start()

        # Start Live Voice UI + /event webhook in the same process
        if self.settings.enable_voice_server:
            try:
                from src.voice_live import start_voice_server_handle

                self._voice_server, self._voice_task = await start_voice_server_handle(
                    self.brain,
                    host=self.settings.voice_host,
                    port=self.settings.voice_port,
                    webhook_secret=self.settings.webhook_secret,
                    notify_callback=self._send_proactive_message,
                )
            except Exception as exc:
                logger.warning("Could not start embedded voice/webhook server: %s", exc)

    async def post_shutdown(self, application: Application) -> None:
        if self._scheduler is not None:
            await self._scheduler.stop()
            self._scheduler = None
        if self._voice_server is not None:
            self._voice_server.should_exit = True
        if self._voice_task is not None:
            try:
                await asyncio.wait_for(self._voice_task, timeout=5.0)
            except Exception:
                self._voice_task.cancel()
            self._voice_task = None
            self._voice_server = None
        await self.mcp_client.close()
        logger.info("Theo shut down cleanly.")

    # ------------------------------------------------------------------
    # Telegram command handlers
    # ------------------------------------------------------------------
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        await update.message.reply_text(
            "Hey — I'm Theodore (Theo). I'm online and ready.\n\n"
            "Commands:\n"
            "/plugins — list active & staged plugins\n"
            "/disable_plugin <name> — unload and archive a plugin\n"
            "/revert_plugin <name> — restore the latest archived plugin\n"
            "/reload_mcp — reconnect MCP servers from mcp_config.json\n"
            "/rules — list active behavioral rules\n"
            "/facts — list saved long-term facts\n"
            "/memories — full memory dashboard\n"
            "/undo — undo last fact, rule, or turn\n"
            "/schedules — list reminders & recurring jobs\n"
            "/suggestions — list capability-gap suggestions\n"
            "/voice — get the Live Voice UI link\n"
            "/voice_reply [on|off] — toggle spoken replies on Telegram\n"
            "/status — show runtime status"
        )

    async def cmd_plugins(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        active = self.plugin_manager.list_active_plugins()
        staged = self.plugin_manager.list_staged_plugins()

        lines = ["Active plugins:"]
        if active:
            for p in active:
                lines.append(f"• {p['name']} ({p['entry_function']}) — {p['docstring']}")
        else:
            lines.append("• (none)")

        if staged:
            lines.append("\nStaged (awaiting approval):")
            for s in staged:
                lines.append(f"• {s.get('plugin_name')} — {s.get('summary', '')}")

        await update.message.reply_text("\n".join(lines))

    async def cmd_disable_plugin(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        if not context.args:
            await update.message.reply_text("Usage: /disable_plugin <plugin_name>")
            return
        plugin_name = context.args[0].strip()
        result = await asyncio.to_thread(self.plugin_manager.disable_plugin, plugin_name)
        if result["ok"]:
            await update.message.reply_text(
                f"Disabled plugin '{plugin_name}' (git: {result['git']})."
            )
        else:
            await update.message.reply_text(f"Could not disable '{plugin_name}': {result['error']}")

    async def cmd_revert_plugin(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        if not context.args:
            await update.message.reply_text("Usage: /revert_plugin <plugin_name>")
            return
        plugin_name = context.args[0].strip()
        result = await asyncio.to_thread(self.plugin_manager.restore_plugin, plugin_name)
        if result["ok"]:
            await update.message.reply_text(
                f"Restored plugin '{plugin_name}' from {result['restored_from']} "
                f"(function: {result['entry_function']}, git: {result['git']})."
            )
        else:
            await update.message.reply_text(f"Could not restore '{plugin_name}': {result['error']}")

    async def cmd_facts(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        facts = self.memory.get_facts()
        if not facts:
            await update.message.reply_text("No saved facts yet.")
            return
        lines = ["Saved facts:"] + [f"• {f['fact']}" for f in facts]
        await update.message.reply_text("\n".join(lines))

    async def cmd_suggestions(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        suggestions = self.memory.get_tool_suggestions()
        if not suggestions:
            await update.message.reply_text("No capability-gap suggestions recorded yet.")
            return
        lines = ["Tool suggestions:"]
        for s in suggestions:
            lines.append(f"• {s['topic']} [{s['status']}] — {s['recommended_solution']}")
        await update.message.reply_text("\n".join(lines))

    async def cmd_reload_mcp(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        await update.message.reply_text("Reloading MCP servers...")
        result = await self.mcp_client.reload()
        lines = [
            f"Connected servers: {', '.join(result['connected']) or '(none)'}",
            f"Discovered tools: {result['tools']}",
        ]
        if result["errors"]:
            lines.append("Errors:")
            for srv, err in result["errors"].items():
                lines.append(f"• {srv}: {err}")
        await update.message.reply_text("\n".join(lines))

    async def cmd_rules(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        rules = self.memory.get_active_rules(prune=True)
        if not rules:
            await update.message.reply_text("No active rules right now.")
            return
        lines = ["Active rules:"]
        for r in rules:
            expiry = f" (expires {r['expires_at']} UTC)" if r["expires_at"] else ""
            lines.append(f"• #{r['id']}: {r['rule_text']}{expiry}")
        await update.message.reply_text("\n".join(lines))

    async def cmd_schedules(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        schedules = self.memory.get_active_schedules()
        if not schedules:
            await update.message.reply_text("No active reminders or scheduled tasks.")
            return
        lines = ["Active schedules:"]
        for s in schedules:
            when = f"cron '{s['cron_expr']}'" if s["cron_expr"] else f"{s['run_at']} UTC"
            lines.append(f"• #{s['id']} [{s['mode']}] {when} — {s['prompt']}")
        await update.message.reply_text("\n".join(lines))

    async def cmd_memories(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        facts = self.memory.get_facts()
        rules = self.memory.get_active_rules(prune=True)
        summaries = self.memory.get_recent_summaries(limit=3)
        suggestions = self.memory.get_tool_suggestions()
        schedules = self.memory.get_active_schedules()
        plugins = self.plugin_manager.list_active_plugins()

        lines = [
            "Theodore (Theo) Memory Dashboard",
            f"Messages: {self.memory.count_messages()} | Embeddings: {self.memory.count_embeddings()} | Summaries: {self.memory.count_summaries()}",
            f"\nFacts ({len(facts)}):",
        ]
        lines.extend([f"• #{f['id']}: {f['fact']}" for f in facts[:15]] or ["• (none)"])
        if len(facts) > 15:
            lines.append(f"• ...and {len(facts) - 15} more")

        lines.append(f"\nActive rules ({len(rules)}):")
        lines.extend([f"• #{r['id']}: {r['rule_text']}" for r in rules] or ["• (none)"])

        lines.append(f"\nSchedules ({len(schedules)}):")
        lines.extend(
            [
                f"• #{s['id']}: {s['prompt']} ({s['cron_expr'] or s['run_at']})"
                for s in schedules[:10]
            ]
            or ["• (none)"]
        )

        lines.append(f"\nPlugins ({len(plugins)}):")
        lines.extend([f"• {p['name']} ({p['entry_function']})" for p in plugins] or ["• (none)"])

        if suggestions:
            lines.append(f"\nTool suggestions ({len(suggestions)}):")
            lines.extend([f"• {s['topic']} [{s['status']}]" for s in suggestions[:10]])

        if summaries:
            lines.append(f"\nLatest summary ({summaries[-1]['period_end']}):")
            lines.append(summaries[-1]["summary"][:500])

        for chunk in _chunk_text("\n".join(lines)):
            await update.message.reply_text(chunk)

    async def cmd_undo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("Undo last fact", callback_data="undo:fact"),
                    InlineKeyboardButton("Undo last rule", callback_data="undo:rule"),
                ],
                [
                    InlineKeyboardButton("Undo last chat turn", callback_data="undo:exchange"),
                ],
            ]
        )
        await update.message.reply_text("What would you like to undo?", reply_markup=keyboard)

    async def cmd_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        if not self.settings.enable_voice_server:
            await update.message.reply_text(
                "Embedded voice server is disabled (THEO_ENABLE_VOICE_SERVER=false). "
                "Run `./start.sh --voice` to launch it separately."
            )
            return
        url = f"http://{self.settings.voice_host}:{self.settings.voice_port}"
        await update.message.reply_text(
            f"Live Voice UI: {url}\n"
            f"Webhook endpoint: {url}/event\n"
            f"Health check: {url}/health"
        )

    async def cmd_voice_reply(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        arg = context.args[0].strip().lower() if context.args else ""
        if arg in ("on", "true", "1"):
            self._voice_reply_enabled = True
        elif arg in ("off", "false", "0"):
            self._voice_reply_enabled = False
        elif not arg:
            self._voice_reply_enabled = not self._voice_reply_enabled
        else:
            await update.message.reply_text("Usage: /voice_reply [on|off]")
            return
        state = "ON (uses Gemini TTS quota)" if self._voice_reply_enabled else "OFF (text only)"
        await update.message.reply_text(f"Spoken voice replies: {state}")

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        facts_count = len(self.memory.get_facts())
        rules_count = len(self.memory.get_active_rules(prune=True))
        msgs_count = self.memory.count_messages()
        summaries_count = self.memory.count_summaries()
        embeds_count = self.memory.count_embeddings()
        fts_label = "on" if self.memory.fts_enabled else "off"
        plugins_count = len(self.plugin_manager.list_active_plugins())
        mcp = self.mcp_client.list_status()
        fallback_count = len(self.settings.gemini_fallback_models)
        strong_count = len(self.settings.gemini_strong_models)
        await update.message.reply_text(
            f"Theodore (Theo) Status\n"
            f"• Model: {self.settings.gemini_model} (+{fallback_count} fallback, {strong_count} strong)\n"
            f"• DB: {self.settings.db_path.name} (journal={self.memory.get_journal_mode()}, fts5={fts_label})\n"
            f"• Memory: {facts_count} facts | {msgs_count} messages | {summaries_count} summaries | {embeds_count} embeddings\n"
            f"• Active rules: {rules_count} | Active plugins: {plugins_count}\n"
            f"• MCP servers: {len(mcp['connected_servers'])} | MCP tools: {len(mcp['tools'])}"
        )

    # ------------------------------------------------------------------
    # Message & plugin approval handlers
    # ------------------------------------------------------------------
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None or not update.message.text:
            return

        raw_text = update.message.text.strip()
        if not raw_text:
            return

        is_auto = _is_automation_trigger(raw_text, self.settings.automation_triggers)
        processed_text = _strip_automation_prefix(raw_text) if is_auto else raw_text

        async def _typing_pulse() -> None:
            try:
                while True:
                    await context.bot.send_chat_action(
                        chat_id=update.effective_chat.id, action=ChatAction.TYPING
                    )
                    await asyncio.sleep(4.0)
            except (asyncio.CancelledError, Exception):
                pass

        pulse_task = asyncio.create_task(_typing_pulse())
        async with self._turn_lock:
            try:
                result = await self.brain.process_input(
                    processed_text,
                    source="telegram",
                    is_automation_event=is_auto,
                )
            except Exception as exc:
                logger.exception("Error processing message")
                await update.message.reply_text(
                    f"Hit an error while thinking: {type(exc).__name__}: {exc}"
                )
                return
            finally:
                pulse_task.cancel()

        for chunk in _chunk_text(result.reply):
            await update.message.reply_text(chunk)

        for approval in result.pending_approvals:
            await self._send_plugin_approval_card(update, approval)

        if self._voice_reply_enabled:
            await self._maybe_send_voice_reply(update, result.reply)

    async def _maybe_send_voice_reply(self, update: Update, text: str) -> None:
        if update.message is None or not text.strip():
            return
        try:
            audio_bytes, _ = await self.brain.synthesize_speech(text[:1000])
            await update.message.reply_audio(audio=audio_bytes, title="Theo")
        except Exception as exc:
            logger.warning("Failed to synthesize Telegram voice reply: %s", exc)

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        media = update.message.voice or update.message.audio
        if media is None:
            return

        mime = getattr(media, "mime_type", None) or "audio/ogg"
        try:
            tg_file = await context.bot.get_file(media.file_id)
            raw_bytes = bytes(await tg_file.download_as_bytearray())
            transcript, used_model = await self.brain.transcribe_audio(raw_bytes, mime_type=mime)
        except Exception as exc:
            logger.exception("Voice note transcription failed")
            await update.message.reply_text(
                f"Couldn't transcribe that voice note: {type(exc).__name__}: {exc}"
            )
            return

        if not transcript:
            await update.message.reply_text("I couldn't make out any speech in that voice note.")
            return

        await update.message.reply_text(f"🎤 {transcript}")
        is_auto = _is_automation_trigger(transcript, self.settings.automation_triggers)
        processed_text = _strip_automation_prefix(transcript) if is_auto else transcript

        async with self._turn_lock:
            try:
                result = await self.brain.process_input(
                    processed_text,
                    source="telegram_voice",
                    is_automation_event=is_auto,
                )
            except Exception as exc:
                logger.exception("Error processing transcribed voice note")
                await update.message.reply_text(
                    f"Hit an error while thinking: {type(exc).__name__}: {exc}"
                )
                return

        for chunk in _chunk_text(result.reply):
            await update.message.reply_text(chunk)
        for approval in result.pending_approvals:
            await self._send_plugin_approval_card(update, approval)
        if self._voice_reply_enabled:
            await self._maybe_send_voice_reply(update, result.reply)

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.message is None:
            return
        caption = (update.message.caption or "").strip() or "Describe and help with what's in this image."
        mime = "image/jpeg"
        file_id: str | None = None

        if update.message.photo:
            file_id = update.message.photo[-1].file_id
        elif update.message.document and (update.message.document.mime_type or "").startswith("image/"):
            file_id = update.message.document.file_id
            mime = update.message.document.mime_type or "image/jpeg"

        if not file_id:
            return

        try:
            tg_file = await context.bot.get_file(file_id)
            raw_bytes = bytes(await tg_file.download_as_bytearray())
        except Exception as exc:
            logger.exception("Failed to download Telegram photo")
            await update.message.reply_text(f"Couldn't download that image: {type(exc).__name__}: {exc}")
            return

        media_parts = [types.Part.from_bytes(data=raw_bytes, mime_type=mime)]

        async def _typing_pulse() -> None:
            try:
                while True:
                    await context.bot.send_chat_action(
                        chat_id=update.effective_chat.id, action=ChatAction.TYPING
                    )
                    await asyncio.sleep(4.0)
            except (asyncio.CancelledError, Exception):
                pass

        pulse_task = asyncio.create_task(_typing_pulse())
        async with self._turn_lock:
            try:
                result = await self.brain.process_input(
                    caption,
                    source="telegram_photo",
                    media_parts=media_parts,
                )
            except Exception as exc:
                logger.exception("Error processing photo")
                await update.message.reply_text(
                    f"Hit an error analyzing that image: {type(exc).__name__}: {exc}"
                )
                return
            finally:
                pulse_task.cancel()

        for chunk in _chunk_text(result.reply):
            await update.message.reply_text(chunk)
        for approval in result.pending_approvals:
            await self._send_plugin_approval_card(update, approval)
        if self._voice_reply_enabled:
            await self._maybe_send_voice_reply(update, result.reply)

    async def _send_plugin_approval_card(self, update: Update, approval: dict[str, Any]) -> None:
        if update.message is None:
            return
        name = approval["plugin_name"]
        summary = approval.get("summary", "")
        topic = approval.get("topic")
        code = approval.get("code", "")

        header_lines = [
            f"<b>Plugin Draft Ready:</b> <code>{html.escape(name)}</code>",
            f"<b>Summary:</b> {html.escape(summary)}",
        ]
        if topic:
            header_lines.append(f"<b>Topic:</b> <code>{html.escape(topic)}</code>")
        missing_deps = approval.get("missing_deps") or []
        if missing_deps:
            header_lines.append(
                f"<b>⚠ Missing package(s):</b> <code>{html.escape(', '.join(missing_deps))}</code>"
            )
        missing_env = approval.get("missing_env_vars") or []
        if missing_env:
            header_lines.append(
                f"<b>⚠ Unset env var(s):</b> <code>{html.escape(', '.join(missing_env))}</code>"
            )

        escaped_code = html.escape(code)
        full_html = "\n".join(header_lines) + f"\n\n<pre><code class=\"language-python\">{escaped_code}</code></pre>"

        buttons = [
            InlineKeyboardButton("✅ Approve", callback_data=f"plugin_approve:{name}"),
            InlineKeyboardButton("🧪 Dry-Check", callback_data=f"plugin_check:{name}"),
            InlineKeyboardButton("❌ Reject", callback_data=f"plugin_reject:{name}"),
        ]
        if missing_deps:
            buttons.insert(
                0,
                InlineKeyboardButton(
                    "📦 Install & Approve",
                    callback_data=f"plugin_install_approve:{name}",
                ),
            )
        keyboard = InlineKeyboardMarkup([buttons])

        if len(full_html) <= TELEGRAM_MAX_LEN:
            await update.message.reply_text(
                full_html,
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
            )
            return

        # If the plugin code exceeds Telegram's 4096-char limit, send chunks then buttons
        await update.message.reply_text(
            "\n".join(header_lines),
            parse_mode=ParseMode.HTML,
        )
        for chunk in _chunk_text(code, max_len=3800):
            await update.message.reply_text(
                f"<pre><code>{html.escape(chunk)}</code></pre>",
                parse_mode=ParseMode.HTML,
            )
        await update.message.reply_text(
            f"Approve or reject plugin '{name}'?",
            reply_markup=keyboard,
        )

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or update.callback_query is None:
            return

        query = update.callback_query
        await query.answer()
        data = query.data or ""

        if data.startswith("plugin_install_approve:"):
            plugin_name = data.split(":", 1)[1].strip()
            await self._update_approval_message(query, f"Installing dependencies for '{plugin_name}'...")
            res = await asyncio.to_thread(self.plugin_manager.approve_plugin_with_deps, plugin_name)
            await self._handle_approval_result_telegram(query, plugin_name, res)

        elif data.startswith("plugin_approve:"):
            plugin_name = data.split(":", 1)[1].strip()
            res = await asyncio.to_thread(self.plugin_manager.approve_plugin, plugin_name)
            await self._handle_approval_result_telegram(query, plugin_name, res)

        elif data.startswith("plugin_check:"):
            plugin_name = data.split(":", 1)[1].strip()
            res = await asyncio.to_thread(self.plugin_manager.dry_check_plugin, plugin_name)
            if res["ok"]:
                extra = []
                if res.get("missing_deps"):
                    extra.append(f"missing deps: {', '.join(res['missing_deps'])}")
                if res.get("missing_env_vars"):
                    extra.append(f"unset env: {', '.join(res['missing_env_vars'])}")
                note = f" ({'; '.join(extra)})" if extra else ""
                if query.message is not None:
                    await query.message.reply_text(f"🧪 Dry-check passed for '{plugin_name}'{note}.")
            else:
                if query.message is not None:
                    await query.message.reply_text(
                        f"🧪 Dry-check failed for '{plugin_name}': {'; '.join(res['errors'])}"
                    )

        elif data.startswith("undo:"):
            kind = data.split(":", 1)[1].strip()
            if kind == "fact":
                removed = self.memory.undo_last_fact()
                msg = f"↩️ Removed last fact: {removed['fact']}" if removed else "No facts to undo."
            elif kind == "rule":
                removed = self.memory.undo_last_rule()
                msg = f"↩️ Removed last rule: {removed['rule_text']}" if removed else "No rules to undo."
            elif kind == "exchange":
                count = self.memory.undo_last_exchange()
                msg = f"↩️ Removed last {count} message(s)." if count else "No messages to undo."
            else:
                msg = f"Unknown undo action: {kind}"
            await self._update_approval_message(query, msg)

        elif data.startswith("plugin_reject:"):
            plugin_name = data.split(":", 1)[1].strip()
            res = self.plugin_manager.reject_plugin(plugin_name)
            if res["ok"]:
                status_text = f"❌ Rejected and deleted staged plugin '{plugin_name}'."
            else:
                status_text = f"⚠️ Could not reject '{plugin_name}' (already removed or not found)."
            await self._update_approval_message(query, status_text)

    async def _handle_approval_result_telegram(
        self,
        query: Any,
        plugin_name: str,
        res: dict[str, Any],
    ) -> None:
        if res["ok"]:
            pkg_note = (
                f", installed: {', '.join(res['installed_packages'])}"
                if res.get("installed_packages")
                else ""
            )
            status_text = (
                f"✅ Approved & hot-loaded plugin '{plugin_name}' "
                f"(function: {res['entry_function']}{pkg_note}, git: {res['git']})."
            )
            extra: list[str] = []
            if res.get("missing_deps"):
                pkgs = " ".join(self.plugin_manager.resolve_pypi_package(m) for m in res["missing_deps"])
                extra.append(f"Install missing package(s): pip install {pkgs}")
            if res.get("missing_env_vars"):
                extra.append(f"Set env var(s) in .env: {', '.join(res['missing_env_vars'])}")
            if extra:
                status_text += "\n⚠️ " + "\n⚠️ ".join(extra)
            await self._update_approval_message(query, status_text)
            return

        await self._update_approval_message(
            query,
            f"⚠️ Approval failed for '{plugin_name}': {res['error']}\nAuto-debugging with Theo...",
        )
        if query.message is not None:
            await self._auto_debug_telegram(query.message, plugin_name, res["error"])

    async def _auto_debug_telegram(self, message: Any, plugin_name: str, error_text: str) -> None:
        event_text = (
            f"[SYSTEM ERROR] Approving/loading plugin '{plugin_name}' failed: {error_text}. "
            "Diagnose the issue and either fix & re-stage the plugin via draft_plugin "
            "(or use stdlib/requests instead of missing packages), or explain concisely what the user needs to do."
        )
        try:
            async with self._turn_lock:
                result = await self.brain.process_input(event_text, source="system_error")
            for chunk in _chunk_text(result.reply):
                await message.reply_text(chunk)
            for approval in result.pending_approvals:
                fake_update = type("_U", (), {"message": message})()
                await self._send_plugin_approval_card(fake_update, approval)
        except Exception as exc:
            logger.exception("Auto-debug failed")
            await message.reply_text(f"Auto-debug hit an error: {type(exc).__name__}: {exc}")

    @staticmethod
    async def _update_approval_message(query: Any, status_text: str) -> None:
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except Exception:
            pass
        if query.message is not None:
            await query.message.reply_text(status_text)

    # ------------------------------------------------------------------
    # Runners
    # ------------------------------------------------------------------
    def run_telegram(self) -> None:
        if not self.settings.telegram_bot_token:
            raise SystemExit("TELEGRAM_BOT_TOKEN is missing in .env.")
        if self.settings.telegram_allowed_user_id is None:
            raise SystemExit("TELEGRAM_ALLOWED_USER_ID is missing or invalid in .env.")
        if not self.settings.gemini_api_key:
            raise SystemExit("GEMINI_API_KEY is missing in .env.")

        application = (
            Application.builder()
            .token(self.settings.telegram_bot_token)
            .post_init(self.post_init)
            .post_shutdown(self.post_shutdown)
            .build()
        )

        application.add_handler(CommandHandler("start", self.cmd_start))
        application.add_handler(CommandHandler("plugins", self.cmd_plugins))
        application.add_handler(CommandHandler("disable_plugin", self.cmd_disable_plugin))
        application.add_handler(CommandHandler("revert_plugin", self.cmd_revert_plugin))
        application.add_handler(CommandHandler("reload_mcp", self.cmd_reload_mcp))
        application.add_handler(CommandHandler("rules", self.cmd_rules))
        application.add_handler(CommandHandler("facts", self.cmd_facts))
        application.add_handler(CommandHandler("memories", self.cmd_memories))
        application.add_handler(CommandHandler("undo", self.cmd_undo))
        application.add_handler(CommandHandler("schedules", self.cmd_schedules))
        application.add_handler(CommandHandler("suggestions", self.cmd_suggestions))
        application.add_handler(CommandHandler("voice", self.cmd_voice))
        application.add_handler(CommandHandler("voice_reply", self.cmd_voice_reply))
        application.add_handler(CommandHandler("status", self.cmd_status))
        application.add_handler(CallbackQueryHandler(self.handle_callback))
        application.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, self.handle_photo))
        application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, self.handle_voice))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))

        logger.info("Starting Theodore (Theo) Telegram polling...")
        application.run_polling(drop_pending_updates=True)

    async def run_voice(self) -> None:
        if not self.settings.gemini_api_key:
            raise SystemExit("GEMINI_API_KEY is missing in .env.")
        from src.voice_live import run_voice_server

        self.plugin_manager.load_all_plugins()
        await self.mcp_client.connect_all()
        try:
            await run_voice_server(
                self.brain,
                host=self.settings.voice_host,
                port=self.settings.voice_port,
                webhook_secret=self.settings.webhook_secret,
            )
        finally:
            await self.mcp_client.close()

    async def run_cli(self) -> None:
        if not self.settings.gemini_api_key:
            raise SystemExit("GEMINI_API_KEY is missing in .env.")
        self.plugin_manager.load_all_plugins()
        await self.mcp_client.connect_all()
        print("Theodore (Theo) CLI ready. Type 'exit' to quit.")
        try:
            while True:
                try:
                    raw = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if raw.lower() in ("exit", "quit"):
                    break
                if not raw:
                    continue
                is_auto = _is_automation_trigger(raw, self.settings.automation_triggers)
                text = _strip_automation_prefix(raw) if is_auto else raw
                print("  [thinking...]", flush=True)
                try:
                    result = await self.brain.process_input(
                        text,
                        source="cli",
                        is_automation_event=is_auto,
                        on_status=lambda msg: print(f"  [{msg}]", flush=True),
                    )
                except Exception as exc:
                    print(f"[ERROR] {type(exc).__name__}: {exc}")
                    continue

                print(f"theo> {result.reply}")
                await self._handle_cli_approvals(result.pending_approvals, max_auto_debug=2)
        finally:
            await self.mcp_client.close()

    async def _handle_cli_approvals(
        self,
        approvals: list[dict[str, Any]],
        *,
        max_auto_debug: int = 2,
    ) -> None:
        queue = list(approvals)
        debug_attempts = 0
        while queue:
            approval = queue.pop(0)
            name = approval["plugin_name"]
            missing_deps = list(approval.get("missing_deps") or [])
            missing_env = list(approval.get("missing_env_vars") or [])
            print(f"\n[STAGED PLUGIN] {name}: {approval['summary']}")
            if missing_deps:
                pypi_names = [self.plugin_manager.resolve_pypi_package(m) for m in missing_deps]
                print(
                    f"[WARNING] Missing package(s): {', '.join(missing_deps)} "
                    f"(PyPI: {', '.join(pypi_names)})"
                )
            if missing_env:
                print(f"[WARNING] Unset env var(s): {', '.join(missing_env)}")
            print(approval["code"])

            prompt = (
                f"Install missing package(s) and approve '{name}'? [y/N]: "
                if missing_deps
                else f"Approve '{name}'? [y/N]: "
            )
            choice = input(prompt).strip().lower()
            if choice != "y":
                self.plugin_manager.reject_plugin(name)
                print(f"[PLUGIN] Rejected '{name}'.")
                continue

            if missing_deps:
                print(f"  [installing {', '.join(self.plugin_manager.resolve_pypi_package(m) for m in missing_deps)}...]", flush=True)
                res = await asyncio.to_thread(self.plugin_manager.approve_plugin_with_deps, name)
            else:
                res = await asyncio.to_thread(self.plugin_manager.approve_plugin, name)

            print(f"[PLUGIN] {res}")
            if res["ok"]:
                continue

            if debug_attempts >= max_auto_debug:
                print("[AUTO-DEBUG] Max auto-debug attempts reached.")
                continue

            debug_attempts += 1
            print(f"  [auto-debugging '{name}' (attempt {debug_attempts}/{max_auto_debug})...]", flush=True)
            err_event = (
                f"[SYSTEM ERROR] Approving/loading plugin '{name}' failed: {res['error']}. "
                "Diagnose the issue and fix/re-stage the plugin via draft_plugin (or explain concisely "
                "what the user needs to do)."
            )
            try:
                fix_turn = await self.brain.process_input(
                    err_event,
                    source="system_error",
                    on_status=lambda msg: print(f"  [{msg}]", flush=True),
                )
                print(f"theo> {fix_turn.reply}")
                queue.extend(fix_turn.pending_approvals)
            except Exception as exc:
                print(f"[AUTO-DEBUG ERROR] {type(exc).__name__}: {exc}")

    def run_doctor(self) -> int:
        """Run local self-diagnostics covering environment, DB, git, plugins, and MCP."""
        issues = 0
        print("=== Theodore (Theo) Doctor ===")
        print(f"• Python: {sys.version.split()[0]} ({sys.executable})")
        print(f"• .env present: {'yes' if ENV_PATH.exists() else 'NO (run ./start.sh --setup)'}")
        if not ENV_PATH.exists():
            issues += 1
        print(f"• GEMINI_API_KEY: {'set' if self.settings.gemini_api_key else 'MISSING'}")
        if not self.settings.gemini_api_key:
            issues += 1
        print(f"• GEMINI_MODEL: {self.settings.gemini_model}")
        print(f"• Git repo (.git): {'yes' if (self.settings.base_dir / '.git').exists() else 'NO'}")
        print(
            f"• SQLite: {self.settings.db_path} "
            f"(journal={self.memory.get_journal_mode()}, fts5={'on' if self.memory.fts_enabled else 'off'}, "
            f"facts={len(self.memory.get_facts())}, messages={self.memory.count_messages()}, "
            f"summaries={self.memory.count_summaries()})"
        )

        # Validate MCP JSON syntax
        if self.settings.mcp_config_path.exists():
            try:
                json.loads(self.settings.mcp_config_path.read_text(encoding="utf-8"))
                print(f"• mcp_config.json: valid JSON")
            except Exception as exc:
                issues += 1
                print(f"• mcp_config.json: INVALID ({exc})")
        else:
            print("• mcp_config.json: missing (optional)")

        # Re-validate active plugins
        loaded = self.plugin_manager.load_all_plugins()
        active_files = [p for p in sorted(self.settings.plugins_dir.glob("*.py")) if not p.name.startswith("_")]
        failed = [p.stem for p in active_files if p.stem not in loaded]
        print(f"• Active plugins loaded: {len(loaded)}/{len(active_files)}")
        if failed:
            issues += len(failed)
            print(f"  FAILED plugins: {', '.join(failed)}")

        # Check staged plugins & missing deps
        staged = self.plugin_manager.list_staged_plugins()
        if staged:
            print(f"• Staged plugins awaiting approval: {len(staged)}")
            for s in staged:
                deps = s.get("missing_deps") or []
                env_vars = s.get("missing_env_vars") or []
                print(f"  - {s.get('plugin_name')}: missing_deps={deps}, missing_env={env_vars}")

        print("Status: OK" if issues == 0 else f"Status: {issues} issue(s) found")
        return 0 if issues == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Theodore (Theo) Personal Assistant")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in local interactive CLI mode instead of Telegram polling.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Run the local Gemini Live real-time voice Web UI.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run local diagnostics for environment, SQLite, plugins, and MCP config.",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run the interactive configuration wizard to create or update .env.",
    )
    args = parser.parse_args(argv)

    if args.doctor:
        return TheoApp(Settings()).run_doctor()

    mode = "cli" if (args.cli or args.voice) else "telegram"

    if args.setup:
        run_setup_wizard(ENV_PATH, base_dir=BASE_DIR, mode=mode, full=True)
        reload_env(ENV_PATH)
        if not sys.stdin.isatty():
            return 0
        answer = input("Start Theo now? [Y/n]: ").strip().lower()
        if answer in ("n", "no"):
            return 0
    else:
        if ensure_configured(ENV_PATH, base_dir=BASE_DIR, mode=mode):
            reload_env(ENV_PATH)

    settings = Settings()
    app = TheoApp(settings)
    if args.voice:
        asyncio.run(app.run_voice())
    elif args.cli:
        asyncio.run(app.run_cli())
    else:
        app.run_telegram()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
