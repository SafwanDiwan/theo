"""Lightweight, SQLite-backed scheduler for reminders and proactive check-ins.

Zero external dependencies: supports one-shot UTC timestamps/delays and standard
5-field cron expressions (``min hour day month weekday``) evaluated in the user's
configured timezone (or system local timezone).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from src.memory import MemoryStore

logger = logging.getLogger("theo.scheduler")


def _parse_cron_field(field: str, min_val: int, max_val: int) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty cron field segment in '{field}'")
        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            step = int(step_str)
            if step <= 0:
                raise ValueError(f"Invalid cron step '{step_str}'")
        else:
            base = part

        if base == "*":
            start, end = min_val, max_val
        elif "-" in base:
            s_str, e_str = base.split("-", 1)
            start, end = int(s_str), int(e_str)
        else:
            val = int(base)
            start = end = val

        if start < min_val or end > max_val or start > end:
            raise ValueError(f"Cron value out of range ({min_val}-{max_val}): '{part}'")
        values.update(range(start, end + 1, step))
    return values


def validate_cron_expr(expr: str) -> str | None:
    parts = expr.strip().split()
    if len(parts) != 5:
        return "Cron expression must have 5 fields: 'minute hour day month weekday' (e.g., '0 8 * * *')."
    try:
        _parse_cron_field(parts[0], 0, 59)
        _parse_cron_field(parts[1], 0, 23)
        _parse_cron_field(parts[2], 1, 31)
        _parse_cron_field(parts[3], 1, 12)
        _parse_cron_field(parts[4], 0, 7)  # 0 or 7 = Sunday
    except Exception as exc:
        return f"Invalid cron expression '{expr}': {exc}"
    return None


def cron_matches(expr: str, dt: datetime) -> bool:
    parts = expr.strip().split()
    if len(parts) != 5:
        return False
    mins = _parse_cron_field(parts[0], 0, 59)
    hours = _parse_cron_field(parts[1], 0, 23)
    days = _parse_cron_field(parts[2], 1, 31)
    months = _parse_cron_field(parts[3], 1, 12)
    weekdays_raw = _parse_cron_field(parts[4], 0, 7)
    # Normalize Sunday (7 -> 0) and match cron weekday (0=Sun..6=Sat)
    weekdays = {0 if d == 7 else d for d in weekdays_raw}
    cron_wd = (dt.weekday() + 1) % 7  # Python Monday=0 -> Cron Sunday=0
    return (
        dt.minute in mins
        and dt.hour in hours
        and dt.day in days
        and dt.month in months
        and cron_wd in weekdays
    )


def _get_tz(tz_name: str) -> Any:
    if tz_name:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo


class TheoScheduler:
    """Async polling scheduler persisted in SQLite."""

    def __init__(
        self,
        memory: MemoryStore,
        on_trigger: Callable[[dict[str, Any]], Awaitable[None]],
        timezone_name: str = "",
        poll_seconds: float = 20.0,
    ) -> None:
        self.memory = memory
        self.on_trigger = on_trigger
        self.timezone_name = timezone_name
        self.poll_seconds = poll_seconds
        self._task: asyncio.Task[None] | None = None
        self._last_cron_minute: dict[int, str] = {}

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())
            logger.info("Theo scheduler started (poll=%.0fs)", self.poll_seconds)

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Scheduler tick error: %s", exc)
            await asyncio.sleep(self.poll_seconds)

    async def tick(self, now_utc: datetime | None = None) -> list[int]:
        """Evaluate all enabled schedules once; returns IDs triggered."""
        now = now_utc or datetime.now(timezone.utc)
        now_local = now.astimezone(_get_tz(self.timezone_name))
        minute_key = now_local.strftime("%Y-%m-%d %H:%M")

        triggered: list[int] = []
        for sched in self.memory.get_active_schedules():
            sid = int(sched["id"])
            run_at = sched.get("run_at")
            cron_expr = sched.get("cron_expr")

            should_fire = False
            disable_after = False

            if run_at:
                try:
                    target = datetime.strptime(str(run_at), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    if now >= target:
                        should_fire = True
                        disable_after = True
                except ValueError:
                    logger.warning("Schedule #%d has invalid run_at=%r", sid, run_at)
                    continue
            elif cron_expr:
                if self._last_cron_minute.get(sid) == minute_key:
                    continue
                if cron_matches(str(cron_expr), now_local):
                    should_fire = True
                    self._last_cron_minute[sid] = minute_key

            if should_fire:
                self.memory.mark_schedule_ran(sid, disable=disable_after)
                triggered.append(sid)
                try:
                    await self.on_trigger(sched)
                except Exception:
                    logger.exception("Scheduled job #%d failed", sid)

        return triggered
