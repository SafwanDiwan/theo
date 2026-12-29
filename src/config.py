"""Centralized configuration and paths for Theodore (Theo)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)


def reload_env(env_path: Path = ENV_PATH) -> None:
    """Reload environment variables from ``.env`` after the setup wizard runs."""
    load_dotenv(env_path, override=True)


def _resolve_path(raw: str | None, default_relative: str) -> Path:
    if not raw:
        return BASE_DIR / default_relative
    path = Path(raw).expanduser()
    if not path.is_absolute():
        return BASE_DIR / path
    return path


def _parse_int(raw: str | None) -> int | None:
    if not raw or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _parse_csv(raw: str | None, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if raw is None:
        return default
    if not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_triggers(raw: str | None) -> tuple[str, ...]:
    return _parse_csv(raw, default=())


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    db_path: Path = field(default_factory=lambda: _resolve_path(os.getenv("THEO_DB_PATH"), "data/theo.db"))
    plugins_dir: Path = field(default_factory=lambda: BASE_DIR / "plugins")
    plugins_staging_dir: Path = field(default_factory=lambda: BASE_DIR / "plugins_staging")
    plugins_disabled_dir: Path = field(default_factory=lambda: BASE_DIR / "plugins_disabled")
    mcp_config_path: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("THEO_MCP_CONFIG"), "mcp_config.json")
    )

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())
    gemini_fallback_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_FALLBACK_MODELS"),
            default=(
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash-lite",
                "gemma-4-31b-it",
                "gemma-4-26b-a4b-it",
            ),
        )
    )
    gemini_strong_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_STRONG_MODELS"),
            default=("gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash", "gemini-3.6-flash"),
        )
    )
    gemini_embedding_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_EMBEDDING_MODELS"),
            default=("gemini-embedding-2", "gemini-embedding-001"),
        )
    )
    gemini_transcribe_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_TRANSCRIBE_MODELS"),
            default=(
                "gemini-transcribe-1",
                "gemini-3.5-transcribe",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
            ),
        )
    )
    gemini_tts_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_TTS_MODELS"),
            default=("gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"),
        )
    )
    gemini_live_models: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("GEMINI_LIVE_MODELS"),
            default=(
                "gemini-4-live",
                "gemini-3.8-live",
                "gemini-2.5-flash-native-audio-latest",
            ),
        )
    )
    thinking_level: str = field(default_factory=lambda: os.getenv("THEO_THINKING_LEVEL", "MINIMAL").strip().upper())
    voice_host: str = field(default_factory=lambda: os.getenv("THEO_VOICE_HOST", "127.0.0.1").strip())
    voice_port: int = field(default_factory=lambda: _parse_int(os.getenv("THEO_VOICE_PORT")) or 8765)
    enable_voice_server: bool = field(
        default_factory=lambda: os.getenv("THEO_ENABLE_VOICE_SERVER", "true").strip().lower()
        not in ("0", "false", "no", "off")
    )
    webhook_secret: str = field(default_factory=lambda: os.getenv("THEO_WEBHOOK_SECRET", "").strip())

    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip())
    telegram_allowed_user_id: int | None = field(
        default_factory=lambda: _parse_int(os.getenv("TELEGRAM_ALLOWED_USER_ID"))
    )

    timezone: str = field(default_factory=lambda: os.getenv("THEO_TIMEZONE", "").strip())
    history_limit: int = field(default_factory=lambda: _parse_int(os.getenv("THEO_HISTORY_LIMIT")) or 20)
    summary_chunk_size: int = field(
        default_factory=lambda: _parse_int(os.getenv("THEO_SUMMARY_CHUNK_SIZE")) or 30
    )
    max_prompt_summaries: int = field(
        default_factory=lambda: _parse_int(os.getenv("THEO_MAX_SUMMARIES")) or 6
    )
    enable_auto_summary: bool = field(
        default_factory=lambda: os.getenv("THEO_AUTO_SUMMARY", "true").strip().lower()
        not in ("0", "false", "no", "off")
    )
    automation_triggers: tuple[str, ...] = field(
        default_factory=lambda: _parse_triggers(os.getenv("THEO_AUTOMATION_TRIGGERS"))
    )
    max_tool_rounds: int = 8

    def ensure_dirs(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.plugins_staging_dir.mkdir(parents=True, exist_ok=True)
        self.plugins_disabled_dir.mkdir(parents=True, exist_ok=True)
