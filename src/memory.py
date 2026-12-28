"""Persistent SQLite memory store for Theodore (Theo).

Uses Write-Ahead Logging (WAL) on every connection for power-cut safety on
headless battery-less hardware.
"""

from __future__ import annotations

import logging
import re
import sqlite3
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
            return [str(row["fact"]) for row in rows]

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
