"""Core built-in tools exposed to Theodore (Theo) via Gemini function calling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Callable
from zoneinfo import ZoneInfo

from src.config import Settings
from src.memory import MemoryStore
from src.plugin_manager import PluginManager
from src.scheduler import validate_cron_expr

logger = logging.getLogger(__name__)


class CoreTools:
    """Binds Theo's built-in tools to its runtime dependencies."""

    def __init__(
        self,
        settings: Settings,
        memory: MemoryStore,
        plugin_manager: PluginManager,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.plugin_manager = plugin_manager
        self._pending_approvals: list[dict[str, Any]] = []

    def pop_pending_approvals(self) -> list[dict[str, Any]]:
        approvals = list(self._pending_approvals)
        self._pending_approvals.clear()
        return approvals

    def get_tool_functions(self) -> list[Callable[..., Any]]:
        return [
            self.save_memory,
            self.forget_memory,
            self.list_facts,
            self.search_history,
            self.save_rule,
            self.list_rules,
            self.delete_rule,
            self.schedule_task,
            self.list_schedules,
            self.cancel_schedule,
            self.record_tool_suggestion,
            self.draft_plugin,
        ]

    # ------------------------------------------------------------------
    # Memory & rules tools
    # ------------------------------------------------------------------
    def save_memory(self, fact: str) -> str:
        """Save a persistent long-term personal fact or preference about the user.

        Args:
            fact: A concise, self-contained fact to remember across restarts.
        """
        cleaned = fact.strip()
        if not cleaned:
            return "No fact saved: text was empty."
        inserted = self.memory.save_fact(cleaned)
        if inserted:
            return f"Saved fact to memory: {cleaned}"
        return f"Fact was already in memory: {cleaned}"

    def forget_memory(self, keyword: str) -> str:
        """Delete any saved long-term facts matching a keyword.

        Args:
            keyword: Keyword or phrase to match against saved facts (case-insensitive).
        """
        removed = self.memory.forget_fact(keyword)
        if not removed:
            return f"No saved facts matched '{keyword}'."
        return f"Removed {len(removed)} fact(s): " + "; ".join(removed)

    def list_facts(self) -> list[dict[str, Any]]:
        """List all saved long-term personal facts to inspect or avoid duplicates."""
        return self.memory.get_facts()

    def search_history(
        self,
        query: str,
        limit: int = 15,
        days: int | None = None,
    ) -> dict[str, Any]:
        """Search all past conversations and rolling summaries across months/years.

        Use this whenever the user references earlier discussions, dates, projects,
        or details that are not in the current short-term window or saved facts.

        Args:
            query: Keywords or phrase to search for (e.g., 'dentist', 'kitchen lights').
            limit: Maximum number of message matches to return (default: 15, max: 50).
            days: Optional lookback window in days (omit to search all history).
        """
        messages = self.memory.search_messages(query, limit=limit, days=days)
        summaries = self.memory.search_summaries(query, limit=5)
        return {
            "query": query,
            "message_matches": messages,
            "summary_matches": summaries,
        }

    def save_rule(self, rule_text: str, expires_in_hours: float | None = None) -> str:
        """Save a dynamic plain-English behavioral rule (for example, guest mode).

        Args:
            rule_text: The plain-English rule Theo must check before acting.
            expires_in_hours: Optional expiration duration in hours; omit for no expiry.
        """
        try:
            rule = self.memory.save_rule(rule_text, expires_in_hours=expires_in_hours)
        except ValueError as exc:
            return f"Could not save rule: {exc}"
        expiry = f" (expires {rule['expires_at']} UTC)" if rule["expires_at"] else " (no expiration)"
        return f"Saved rule #{rule['id']}: {rule['rule_text']}{expiry}"

    def list_rules(self) -> list[dict[str, Any]]:
        """List all currently active behavioral rules with their IDs and expiration times."""
        return self.memory.get_active_rules(prune=True)

    def delete_rule(self, rule_id_or_keyword: str) -> str:
        """Delete an active behavioral rule by numeric ID or keyword match.

        Args:
            rule_id_or_keyword: Numeric rule ID (e.g., '3') or keyword (e.g., 'guest').
        """
        removed = self.memory.delete_rule(rule_id_or_keyword)
        if not removed:
            return f"No active rule matched '{rule_id_or_keyword}'."
        desc = "; ".join(f"#{r['id']} ({r['rule_text']})" for r in removed)
        return f"Deleted {len(removed)} rule(s): {desc}"

    # ------------------------------------------------------------------
    # Scheduled reminders & recurring proactive check-ins
    # ------------------------------------------------------------------
    def schedule_task(
        self,
        prompt: str,
        delay_minutes: float | None = None,
        run_at_iso: str | None = None,
        cron_expr: str | None = None,
        mode: str = "notify",
    ) -> str:
        """Schedule a persistent one-shot reminder or recurring cron check-in.

        Args:
            prompt: Reminder text (mode='notify') or instruction for Theo to run (mode='agent').
            delay_minutes: One-shot delay from now in minutes (e.g., 30).
            run_at_iso: One-shot ISO timestamp (e.g., '2026-12-29T17:00:00'; naive uses configured/local TZ).
            cron_expr: Recurring 5-field cron expression in local time (e.g., '0 8 * * *' for daily 8 AM).
            mode: 'notify' sends prompt directly (0 quota); 'agent' runs Theo with tools when triggered.
        """
        run_at_utc: str | None = None
        if cron_expr:
            err = validate_cron_expr(cron_expr)
            if err:
                return f"Could not schedule: {err}"
        elif delay_minutes is not None:
            if delay_minutes <= 0:
                return "Could not schedule: delay_minutes must be positive."
            target = datetime.now(timezone.utc) + timedelta(minutes=float(delay_minutes))
            run_at_utc = target.strftime("%Y-%m-%d %H:%M:%S")
        elif run_at_iso:
            try:
                parsed = datetime.fromisoformat(run_at_iso.strip().replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    tz = ZoneInfo(self.settings.timezone) if self.settings.timezone else datetime.now().astimezone().tzinfo
                    parsed = parsed.replace(tzinfo=tz)
                run_at_utc = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            except Exception as exc:
                return f"Could not parse run_at_iso '{run_at_iso}': {exc}"
        else:
            return "Could not schedule: provide delay_minutes, run_at_iso, or cron_expr."

        try:
            sched = self.memory.save_schedule(prompt, run_at=run_at_utc, cron_expr=cron_expr, mode=mode)
        except ValueError as exc:
            return f"Could not schedule: {exc}"

        when = f"cron '{sched['cron_expr']}'" if sched["cron_expr"] else f"{sched['run_at']} UTC"
        return f"Scheduled #{sched['id']} ({sched['mode']}) for {when}: {sched['prompt']}"

    def list_schedules(self) -> list[dict[str, Any]]:
        """List all active scheduled reminders and recurring check-ins."""
        return self.memory.get_active_schedules()

    def cancel_schedule(self, schedule_id_or_keyword: str) -> str:
        """Cancel an active reminder or recurring schedule by ID or keyword match.

        Args:
            schedule_id_or_keyword: Numeric schedule ID (e.g., '2') or keyword match.
        """
        removed = self.memory.delete_schedule(schedule_id_or_keyword)
        if not removed:
            return f"No active schedule matched '{schedule_id_or_keyword}'."
        desc = "; ".join(f"#{r['id']} ({r['prompt']})" for r in removed)
        return f"Cancelled {len(removed)} schedule(s): {desc}"

    # ------------------------------------------------------------------
    # Capability-gap advisor & plugin drafting
    # ------------------------------------------------------------------
    def record_tool_suggestion(
        self,
        topic: str,
        recommended_solution: str,
        status: str,
    ) -> str:
        """Record a capability-gap recommendation status to prevent re-pitching.

        Args:
            topic: Short normalized topic key (e.g., 'weather', 'stocks', 'transit').
            recommended_solution: Name of the recommended REST plugin or MCP server.
            status: One of 'suggested', 'declined', or 'installed'.
        """
        try:
            row = self.memory.upsert_tool_suggestion(topic, recommended_solution, status)
        except ValueError as exc:
            return f"Could not record tool suggestion: {exc}"
        return (
            f"Recorded tool suggestion: topic='{row['topic']}', "
            f"solution='{row['recommended_solution']}', status='{row['status']}'."
        )

    def draft_plugin(
        self,
        plugin_name: str,
        python_code: str,
        summary: str,
        topic: str | None = None,
    ) -> str:
        """Validate and stage a new single-file Python REST API plugin for Telegram approval.

        The generated plugin must:
        - Expose exactly ONE public top-level function (helpers may start with '_').
        - Include full parameter and return type annotations plus a clear docstring.
        - Read any required API keys via os.getenv(...).
        - Avoid forbidden imports (subprocess, shutil, ctypes, importlib, sys, socket, etc.)
          and forbidden calls (eval, exec, compile, __import__, os.system, os.popen, os.remove, os.unlink).

        Args:
            plugin_name: Lowercase snake_case identifier (e.g., 'weather_open_meteo').
            python_code: Complete single-file Python source code for the plugin.
            summary: Plain-English description shown to the user before approval.
            topic: Optional capability-gap topic (e.g., 'weather') to mark 'installed' on approval.
        """
        result = self.plugin_manager.stage_plugin(
            plugin_name=plugin_name,
            python_code=python_code,
            summary=summary,
            topic=topic,
        )
        if not result["ok"]:
            errors_text = "; ".join(result["errors"])
            return (
                f"Plugin '{plugin_name}' failed AST/contract validation and was NOT staged. "
                f"Fix these issues and retry: {errors_text}"
            )

        check = self.plugin_manager.dry_check_plugin(plugin_name)
        if not check["ok"]:
            self.plugin_manager.reject_plugin(plugin_name)
            errors_text = "; ".join(check["errors"])
            return (
                f"Plugin '{plugin_name}' failed dry-check and was NOT staged. "
                f"Fix these issues and retry: {errors_text}"
            )

        self._pending_approvals.append(result)
        warnings: list[str] = []
        if result.get("missing_deps"):
            warnings.append(
                f"missing Python package(s): {', '.join(result['missing_deps'])}"
            )
        if result.get("missing_env_vars"):
            warnings.append(
                f"unset env var(s): {', '.join(result['missing_env_vars'])}"
            )
        warning_suffix = f" Note: {'; '.join(warnings)}." if warnings else ""
        return (
            f"Plugin '{plugin_name}' passed static AST validation and is staged for user approval "
            f"on Telegram (entry function: {result['entry_function']}).{warning_suffix} "
            f"Do not claim it is installed until the user clicks Approve."
        )
