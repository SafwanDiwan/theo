"""Persistent SQLite memory store for Theodore (Theo).

Uses Write-Ahead Logging (WAL) on every connection for power-cut safety on
headless battery-less hardware.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import struct
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

VALID_SUGGESTION_STATUSES = ("suggested", "declined", "installed")
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class MemoryStore:
    """Thread-safe, WAL-backed SQLite helper for Theo's state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fts_enabled = False
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'telegram',
                    timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT UNIQUE NOT NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_text TEXT NOT NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    expires_at DATETIME NULL
                );

                CREATE TABLE IF NOT EXISTS tool_suggestions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT UNIQUE NOT NULL,
                    recommended_solution TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('suggested', 'declined', 'installed')),
                    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_message_id INTEGER NOT NULL,
                    end_message_id INTEGER NOT NULL,
                    period_start DATETIME NOT NULL,
                    period_end DATETIME NOT NULL,
                    summary TEXT NOT NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS embeddings (
                    kind TEXT NOT NULL,
                    item_id INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (kind, item_id)
                );

                CREATE TABLE IF NOT EXISTS schedules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    run_at DATETIME NULL,
                    cron_expr TEXT NULL,
                    mode TEXT NOT NULL DEFAULT 'notify' CHECK(mode IN ('notify', 'agent')),
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at DATETIME NULL,
                    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self.fts_enabled = self._init_fts(conn)

    @staticmethod
    def _init_fts(conn: sqlite3.Connection) -> bool:
        try:
            conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    content,
                    source,
                    timestamp,
                    content='messages',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                    INSERT INTO messages_fts(rowid, content, source, timestamp)
                    VALUES (new.id, new.content, new.source, new.timestamp);
                END;

                CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts, rowid, content, source, timestamp)
                    VALUES ('delete', old.id, old.content, old.source, old.timestamp);
                END;

                CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
                    INSERT INTO messages_fts(messages_fts, rowid, content, source, timestamp)
                    VALUES ('delete', old.id, old.content, old.source, old.timestamp);
                    INSERT INTO messages_fts(rowid, content, source, timestamp)
                    VALUES (new.id, new.content, new.source, new.timestamp);
                END;
                """
            )
            # Backfill index once when upgrading an existing database.
            # Note: COUNT(*) on an external-content FTS5 table reads `messages` directly,
            # so inspect `messages_fts_docsize` to detect unindexed legacy rows.
            msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            indexed_count = conn.execute("SELECT COUNT(*) FROM messages_fts_docsize").fetchone()[0]
            if msg_count > 0 and indexed_count != msg_count:
                conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild');")
            return True
        except sqlite3.OperationalError as exc:
            logger.warning("SQLite FTS5 unavailable (%s); falling back to LIKE search.", exc)
            return False

    def get_journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    # ------------------------------------------------------------------
    # Messages (short-term conversation buffer)
    # ------------------------------------------------------------------
    def add_message(self, role: str, content: str, source: str = "telegram") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (role, content, source) VALUES (?, ?, ?)",
                (role, content, source),
            )
            return int(cur.lastrowid)

    def get_recent_messages(self, limit: int = 20) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, source, timestamp
                FROM messages
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def count_messages(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM messages").fetchone()
            return int(row[0]) if row else 0

    @staticmethod
    def _build_fts_query(query: str) -> str:
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return ""
        # Quote each token safely and join with OR? Use implicit AND for precision
        # when <=3 tokens, or OR when longer natural-language phrasing is passed.
        quoted = [f'"{tok}"*' for tok in tokens]
        joiner = " AND " if len(quoted) <= 3 else " OR "
        return joiner.join(quoted)

    def search_messages(
        self,
        query: str,
        limit: int = 15,
        days: int | None = None,
    ) -> list[dict[str, Any]]:
        """Full-text search across ALL stored messages (months/years)."""
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return []
        limit = min(int(limit), 50)

        cutoff: str | None = None
        if days is not None and days > 0:
            cutoff_dt = datetime.now(timezone.utc) - timedelta(days=int(days))
            cutoff = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            if self.fts_enabled:
                fts_query = self._build_fts_query(cleaned)
                if fts_query:
                    try:
                        if cutoff:
                            rows = conn.execute(
                                """
                                SELECT m.id, m.role, m.content, m.source, m.timestamp
                                FROM messages_fts f
                                JOIN messages m ON m.id = f.rowid
                                WHERE messages_fts MATCH ?
                                  AND m.timestamp >= ?
                                ORDER BY bm25(messages_fts), m.id DESC
                                LIMIT ?
                                """,
                                (fts_query, cutoff, limit),
                            ).fetchall()
                        else:
                            rows = conn.execute(
                                """
                                SELECT m.id, m.role, m.content, m.source, m.timestamp
                                FROM messages_fts f
                                JOIN messages m ON m.id = f.rowid
                                WHERE messages_fts MATCH ?
                                ORDER BY bm25(messages_fts), m.id DESC
                                LIMIT ?
                                """,
                                (fts_query, limit),
                            ).fetchall()
                        if rows:
                            return [dict(row) for row in rows]
                    except sqlite3.OperationalError as exc:
                        logger.warning("FTS5 query failed for %r (%s); falling back to LIKE.", cleaned, exc)

            # Fallback substring search (handles punctuation or non-FTS builds)
            pattern = f"%{cleaned}%"
            if cutoff:
                rows = conn.execute(
                    """
                    SELECT id, role, content, source, timestamp
                    FROM messages
                    WHERE LOWER(content) LIKE LOWER(?)
                      AND timestamp >= ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (pattern, cutoff, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, role, content, source, timestamp
                    FROM messages
                    WHERE LOWER(content) LIKE LOWER(?)
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (pattern, limit),
                ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Rolling conversation summaries (months/years context)
    # ------------------------------------------------------------------
    def get_last_summarized_message_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(end_message_id), 0) FROM summaries").fetchone()
            return int(row[0]) if row else 0

    def get_unsummarized_messages(self, keep_recent: int = 20, limit: int = 40) -> list[dict[str, Any]]:
        """Return oldest unsummarized messages that sit strictly before the recent window."""
        with self._connect() as conn:
            last_id = int(
                conn.execute("SELECT COALESCE(MAX(end_message_id), 0) FROM summaries").fetchone()[0]
            )
            cutoff_row = conn.execute(
                """
                SELECT id FROM messages
                ORDER BY id DESC
                LIMIT 1 OFFSET ?
                """,
                (max(keep_recent - 1, 0),),
            ).fetchone()
            if cutoff_row is None:
                return []
            # Keep the `keep_recent` newest messages live; summarize only strictly older rows
            cutoff_id = int(cutoff_row[0])
            rows = conn.execute(
                """
                SELECT id, role, content, source, timestamp
                FROM messages
                WHERE id > ? AND id < ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (last_id, cutoff_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_summary(
        self,
        start_message_id: int,
        end_message_id: int,
        period_start: str,
        period_end: str,
        summary: str,
    ) -> dict[str, Any]:
        cleaned = summary.strip()
        if not cleaned:
            raise ValueError("summary must not be empty")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO summaries (
                    start_message_id, end_message_id, period_start, period_end, summary
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (int(start_message_id), int(end_message_id), period_start, period_end, cleaned),
            )
            row = conn.execute(
                """
                SELECT id, start_message_id, end_message_id, period_start, period_end, summary, created_at
                FROM summaries
                WHERE id = ?
                """,
                (cur.lastrowid,),
            ).fetchone()
        return dict(row)

    def get_recent_summaries(self, limit: int = 6) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, start_message_id, end_message_id, period_start, period_end, summary, created_at
                FROM summaries
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def count_summaries(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()
            return int(row[0]) if row else 0

    def search_summaries(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return []
        tokens = _FTS_TOKEN_RE.findall(cleaned)
        if not tokens:
            tokens = [cleaned]
        clauses = " OR ".join("LOWER(summary) LIKE LOWER(?)" for _ in tokens)
        params: list[Any] = [f"%{t}%" for t in tokens] + [min(int(limit), 20)]
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, start_message_id, end_message_id, period_start, period_end, summary, created_at
                FROM summaries
                WHERE {clauses}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Semantic vector embeddings (stdlib struct + math, zero numpy)
    # ------------------------------------------------------------------
    @staticmethod
    def _pack_vector(values: list[float]) -> bytes:
        return struct.pack(f"<{len(values)}f", *values)

    @staticmethod
    def _unpack_vector(blob: bytes, dims: int) -> tuple[float, ...]:
        return struct.unpack(f"<{dims}f", blob)

    @staticmethod
    def _cosine_similarity(a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def save_embedding(self, kind: str, item_id: int, vector: list[float], model: str) -> None:
        if not vector:
            return
        norm_kind = kind.strip().lower()
        blob = self._pack_vector(vector)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO embeddings (kind, item_id, model, dims, vector, created_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(kind, item_id) DO UPDATE SET
                    model = excluded.model,
                    dims = excluded.dims,
                    vector = excluded.vector,
                    created_at = CURRENT_TIMESTAMP
                """,
                (norm_kind, int(item_id), model, len(vector), blob),
            )

    def count_embeddings(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
            return int(row[0]) if row else 0

    def search_semantic_messages(
        self,
        query_vector: list[float],
        limit: int = 10,
        min_score: float = 0.35,
        days: int | None = None,
    ) -> list[dict[str, Any]]:
        if not query_vector or limit <= 0:
            return []
        dims = len(query_vector)
        cutoff: str | None = None
        if days is not None and days > 0:
            cutoff_dt = datetime.now(timezone.utc) - timedelta(days=int(days))
            cutoff = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            if cutoff:
                rows = conn.execute(
                    """
                    SELECT m.id, m.role, m.content, m.source, m.timestamp, e.dims, e.vector
                    FROM embeddings e
                    JOIN messages m ON m.id = e.item_id
                    WHERE e.kind = 'message' AND e.dims = ? AND m.timestamp >= ?
                    """,
                    (dims, cutoff),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT m.id, m.role, m.content, m.source, m.timestamp, e.dims, e.vector
                    FROM embeddings e
                    JOIN messages m ON m.id = e.item_id
                    WHERE e.kind = 'message' AND e.dims = ?
                    """,
                    (dims,),
                ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            vec = self._unpack_vector(row["vector"], row["dims"])
            score = self._cosine_similarity(query_vector, vec)
            if score >= min_score:
                scored.append(
                    (
                        score,
                        {
                            "id": row["id"],
                            "role": row["role"],
                            "content": row["content"],
                            "source": row["source"],
                            "timestamp": row["timestamp"],
                            "score": round(score, 3),
                        },
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def get_fact_id_by_text(self, fact: str) -> int | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM facts WHERE fact = ?", (fact.strip(),)).fetchone()
            return int(row[0]) if row else None

    # ------------------------------------------------------------------
    # Scheduled reminders & recurring proactive check-ins
    # ------------------------------------------------------------------
    def save_schedule(
        self,
        prompt: str,
        *,
        run_at: str | None = None,
        cron_expr: str | None = None,
        mode: str = "notify",
    ) -> dict[str, Any]:
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Schedule prompt must not be empty.")
        norm_mode = mode.strip().lower()
        if norm_mode not in ("notify", "agent"):
            raise ValueError("mode must be 'notify' or 'agent'.")
        if not run_at and not cron_expr:
            raise ValueError("Provide either run_at or cron_expr.")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO schedules (prompt, run_at, cron_expr, mode, enabled)
                VALUES (?, ?, ?, ?, 1)
                """,
                (cleaned, run_at, cron_expr.strip() if cron_expr else None, norm_mode),
            )
            row = conn.execute(
                """
                SELECT id, prompt, run_at, cron_expr, mode, enabled, last_run_at, created_at
                FROM schedules WHERE id = ?
                """,
                (cur.lastrowid,),
            ).fetchone()
        return dict(row)

    def get_active_schedules(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, prompt, run_at, cron_expr, mode, enabled, last_run_at, created_at
                FROM schedules
                WHERE enabled = 1
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_schedule_ran(self, schedule_id: int, *, disable: bool = False) -> None:
        with self._connect() as conn:
            if disable:
                conn.execute(
                    "UPDATE schedules SET last_run_at = CURRENT_TIMESTAMP, enabled = 0 WHERE id = ?",
                    (int(schedule_id),),
                )
            else:
                conn.execute(
                    "UPDATE schedules SET last_run_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (int(schedule_id),),
                )

    def delete_schedule(self, schedule_id_or_keyword: str) -> list[dict[str, Any]]:
        cleaned = str(schedule_id_or_keyword).strip()
        if not cleaned:
            return []
        with self._connect() as conn:
            if cleaned.isdigit():
                rows = conn.execute(
                    "SELECT id, prompt, run_at, cron_expr, mode FROM schedules WHERE id = ? AND enabled = 1",
                    (int(cleaned),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, prompt, run_at, cron_expr, mode
                    FROM schedules
                    WHERE enabled = 1 AND LOWER(prompt) LIKE LOWER(?)
                    """,
                    (f"%{cleaned}%",),
                ).fetchall()
            if not rows:
                return []
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM schedules WHERE id IN ({placeholders})", ids)
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Facts (long-term user preferences & context)
    # ------------------------------------------------------------------
    def save_fact(self, fact: str) -> bool:
        cleaned = fact.strip()
        if not cleaned:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO facts (fact) VALUES (?)",
                (cleaned,),
            )
            return cur.rowcount > 0

    def get_facts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, fact, created_at FROM facts ORDER BY id ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def forget_fact(self, keyword: str) -> list[str]:
        cleaned = keyword.strip()
        if not cleaned:
            return []
        pattern = f"%{cleaned}%"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, fact FROM facts WHERE LOWER(fact) LIKE LOWER(?)",
                (pattern,),
            ).fetchall()
            if not rows:
                return []
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM facts WHERE id IN ({placeholders})", ids)
            for fid in ids:
                conn.execute("DELETE FROM embeddings WHERE kind = 'fact' AND item_id = ?", (fid,))
            return [str(row["fact"]) for row in rows]

    def undo_last_fact(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, fact, created_at FROM facts ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM facts WHERE id = ?", (row["id"],))
            conn.execute("DELETE FROM embeddings WHERE kind = 'fact' AND item_id = ?", (row["id"],))
            return dict(row)

    def delete_fact_by_id(self, fact_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, fact, created_at FROM facts WHERE id = ?", (int(fact_id),)
            ).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM facts WHERE id = ?", (row["id"],))
            conn.execute("DELETE FROM embeddings WHERE kind = 'fact' AND item_id = ?", (row["id"],))
            return dict(row)

    # ------------------------------------------------------------------
    # Rules (dynamic plain-English behavioral rules)
    # ------------------------------------------------------------------
    def save_rule(self, rule_text: str, expires_in_hours: float | None = None) -> dict[str, Any]:
        cleaned = rule_text.strip()
        if not cleaned:
            raise ValueError("rule_text must not be empty")

        expires_at: str | None = None
        if expires_in_hours is not None:
            if expires_in_hours <= 0:
                raise ValueError("expires_in_hours must be positive")
            expires_dt = datetime.now(timezone.utc) + timedelta(hours=float(expires_in_hours))
            expires_at = expires_dt.strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO rules (rule_text, expires_at) VALUES (?, ?)",
                (cleaned, expires_at),
            )
            row = conn.execute(
                "SELECT id, rule_text, created_at, expires_at FROM rules WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
        return dict(row)

    def get_active_rules(self, prune: bool = True) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if prune:
                conn.execute(
                    """
                    DELETE FROM rules
                    WHERE expires_at IS NOT NULL AND expires_at < CURRENT_TIMESTAMP
                    """
                )
            rows = conn.execute(
                """
                SELECT id, rule_text, created_at, expires_at
                FROM rules
                WHERE expires_at IS NULL OR expires_at >= CURRENT_TIMESTAMP
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_rule(self, rule_id_or_keyword: str) -> list[dict[str, Any]]:
        cleaned = str(rule_id_or_keyword).strip()
        if not cleaned:
            return []

        with self._connect() as conn:
            if cleaned.isdigit():
                rows = conn.execute(
                    "SELECT id, rule_text, expires_at FROM rules WHERE id = ?",
                    (int(cleaned),),
                ).fetchall()
            else:
                pattern = f"%{cleaned}%"
                rows = conn.execute(
                    """
                    SELECT id, rule_text, expires_at
                    FROM rules
                    WHERE LOWER(rule_text) LIKE LOWER(?)
                    """,
                    (pattern,),
                ).fetchall()

            if not rows:
                return []

            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM rules WHERE id IN ({placeholders})", ids)
            return [dict(row) for row in rows]

    def undo_last_rule(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, rule_text, expires_at FROM rules ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM rules WHERE id = ?", (row["id"],))
            return dict(row)

    def undo_last_exchange(self) -> int:
        """Delete the most recent user/model turn from messages (keeps DB consistent)."""
        with self._connect() as conn:
            last_model = conn.execute(
                "SELECT id FROM messages WHERE role = 'model' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            rows_to_delete: list[int] = []
            if last_model:
                rows_to_delete.append(int(last_model["id"]))
                prev_user = conn.execute(
                    "SELECT id FROM messages WHERE id < ? AND role IN ('user', 'system_event') ORDER BY id DESC LIMIT 1",
                    (last_model["id"],),
                ).fetchone()
                if prev_user:
                    rows_to_delete.append(int(prev_user["id"]))
            else:
                last_any = conn.execute("SELECT id FROM messages ORDER BY id DESC LIMIT 1").fetchone()
                if last_any:
                    rows_to_delete.append(int(last_any["id"]))
            if not rows_to_delete:
                return 0
            placeholders = ",".join("?" for _ in rows_to_delete)
            conn.execute(f"DELETE FROM messages WHERE id IN ({placeholders})", rows_to_delete)
            for mid in rows_to_delete:
                conn.execute("DELETE FROM embeddings WHERE kind = 'message' AND item_id = ?", (mid,))
            return len(rows_to_delete)

    # ------------------------------------------------------------------
    # Tool suggestions (capability-gap advisor anti-nagging tracker)
    # ------------------------------------------------------------------
    def upsert_tool_suggestion(
        self,
        topic: str,
        recommended_solution: str,
        status: str,
    ) -> dict[str, Any]:
        norm_topic = topic.strip().lower()
        norm_status = status.strip().lower()
        norm_solution = recommended_solution.strip()

        if not norm_topic:
            raise ValueError("topic must not be empty")
        if norm_status not in VALID_SUGGESTION_STATUSES:
            raise ValueError(
                f"status must be one of {VALID_SUGGESTION_STATUSES}, got {status!r}"
            )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tool_suggestions (topic, recommended_solution, status, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(topic) DO UPDATE SET
                    recommended_solution = CASE
                        WHEN excluded.recommended_solution != '' THEN excluded.recommended_solution
                        ELSE tool_suggestions.recommended_solution
                    END,
                    status = excluded.status,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (norm_topic, norm_solution, norm_status),
            )
            row = conn.execute(
                """
                SELECT id, topic, recommended_solution, status, updated_at
                FROM tool_suggestions
                WHERE topic = ?
                """,
                (norm_topic,),
            ).fetchone()
        return dict(row)

    def get_tool_suggestions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, topic, recommended_solution, status, updated_at
                FROM tool_suggestions
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]
