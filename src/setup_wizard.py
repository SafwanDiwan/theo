"""Interactive first-run setup wizard for Theodore (Theo).

Prompts the user for missing configuration values on startup (or when invoked
with ``--setup``), validates inputs, and writes ``.env`` atomically with
owner-only permissions (``0600``). Safe on headless servers: refuses to hang
when stdin is not a TTY.
"""

from __future__ import annotations

import getpass
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from dotenv import dotenv_values, load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LIGHT_BACKEND = "mock"
DEFAULT_HA_URL = "http://localhost:8123"
DEFAULT_HA_ENTITY = "light.all_lights"
DEFAULT_AUTOMATION_TRIGGERS = "Arrived Home,Left Home"
VALID_LIGHT_BACKENDS = ("mock", "home_assistant", "kasa", "hue")


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 6:
        return "*" * len(value)
    return f"{value[:3]}...{value[-3:]}"


def get_missing_required_keys(env: dict[str, str], mode: str = "telegram") -> list[str]:
    """Return required env var names that are empty or missing for the given mode."""
    required = ["GEMINI_API_KEY"]
    if mode == "telegram":
        required.extend(["TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED_USER_ID"])

    missing: list[str] = []
    for key in required:
        val = (env.get(key) or "").strip()
        if not val:
            missing.append(key)
        elif key == "TELEGRAM_ALLOWED_USER_ID":
            try:
                int(val)
            except ValueError:
                missing.append(key)
    return missing


def load_existing_env(env_path: Path) -> dict[str, str]:
    """Load current values from .env without mutating process env."""
    if not env_path.exists():
        return {}
    raw = dotenv_values(env_path)
    return {str(k): str(v) for k, v in raw.items() if k is not None and v is not None}


def _collect_effective_env(env_path: Path) -> dict[str, str]:
    """Merge .env file values with live os.environ (env vars take precedence)."""
    merged = load_existing_env(env_path)
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_USER_ID",
        "LIGHT_BACKEND",
        "HOME_ASSISTANT_URL",
        "HOME_ASSISTANT_TOKEN",
        "HOME_ASSISTANT_LIGHT_ENTITY",
        "THEO_TIMEZONE",
        "THEO_AUTOMATION_TRIGGERS",
    ):
        if key in os.environ and os.environ[key].strip():
            merged[key] = os.environ[key].strip()
    return merged


def _prompt_value(
    label: str,
    *,
    default: str = "",
    secret: bool = False,
    required: bool = True,
    help_text: str | None = None,
    validator: Callable[[str], str | None] | None = None,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    output_fn: Callable[[str], None] = print,
) -> str:
    if help_text:
        output_fn(f"  {help_text}")

    reader = secret_fn if secret else input_fn
    if default:
        hint = mask_secret(default) if secret else default
        prompt = f"{label} [{hint}]: "
    else:
        prompt = f"{label}: "

    while True:
        raw = reader(prompt).strip()
        value = raw if raw else default
        if not value:
            if required:
                output_fn("  This value is required. Please try again.")
                continue
            return ""
        if validator is not None:
            err = validator(value)
            if err:
                output_fn(f"  {err}")
                continue
        return value


def _validate_int(value: str) -> str | None:
    try:
        parsed = int(value)
        if parsed <= 0:
            return "Please enter a positive numeric Telegram user ID."
        return None
    except ValueError:
        return "Must be a numeric ID (digits only, e.g., 123456789)."


def _validate_light_backend(value: str) -> str | None:
    norm = value.strip().lower()
    if norm not in VALID_LIGHT_BACKENDS:
        return f"Choose one of: {', '.join(VALID_LIGHT_BACKENDS)}."
    return None


def _validate_timezone(value: str) -> str | None:
    try:
        ZoneInfo(value)
        return None
    except Exception:
        return f"Unknown timezone '{value}'. Try e.g. 'America/Chicago', 'America/New_York', or 'UTC'."


def _validate_telegram_token(value: str) -> str | None:
    # Standard BotFather token format is "<digits>:<secret>"
    if ":" not in value or not value.split(":", 1)[0].isdigit():
        return "That doesn't look like a Telegram bot token (expected format: 123456789:ABC...)."
    return None


def format_env_file(values: dict[str, str]) -> str:
    """Render .env contents cleanly, preserving comments and escaping values safely."""
    def _fmt(val: str) -> str:
        needs_quotes = any(ch in val for ch in (" ", "#", "'", '"', "\n", "\t"))
        if not needs_quotes:
            return val
        escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'

    lines = [
        "# Generated by Theodore (Theo) setup wizard",
        f"GEMINI_API_KEY={_fmt(values.get('GEMINI_API_KEY', ''))}",
        f"GEMINI_MODEL={_fmt(values.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL))}",
        "",
        "# Telegram Bot",
        f"TELEGRAM_BOT_TOKEN={_fmt(values.get('TELEGRAM_BOT_TOKEN', ''))}",
        f"TELEGRAM_ALLOWED_USER_ID={_fmt(values.get('TELEGRAM_ALLOWED_USER_ID', ''))}",
        "",
        "# Smart-home lights adapter: mock | home_assistant | kasa | hue",
        f"LIGHT_BACKEND={_fmt(values.get('LIGHT_BACKEND', DEFAULT_LIGHT_BACKEND))}",
    ]

    if values.get("LIGHT_BACKEND", DEFAULT_LIGHT_BACKEND) == "home_assistant" or values.get(
        "HOME_ASSISTANT_URL"
    ):
        lines.extend(
            [
                f"HOME_ASSISTANT_URL={_fmt(values.get('HOME_ASSISTANT_URL', ''))}",
                f"HOME_ASSISTANT_TOKEN={_fmt(values.get('HOME_ASSISTANT_TOKEN', ''))}",
                f"HOME_ASSISTANT_LIGHT_ENTITY={_fmt(values.get('HOME_ASSISTANT_LIGHT_ENTITY', DEFAULT_HA_ENTITY))}",
            ]
        )

    lines.extend(
        [
            "",
            "# Optional settings",
        ]
    )
    if values.get("THEO_TIMEZONE"):
        lines.append(f"THEO_TIMEZONE={_fmt(values['THEO_TIMEZONE'])}")
    lines.append(
        f"THEO_AUTOMATION_TRIGGERS={_fmt(values.get('THEO_AUTOMATION_TRIGGERS', DEFAULT_AUTOMATION_TRIGGERS))}"
    )

    # Preserve any extra custom keys the user manually added
    known = {
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_USER_ID",
        "LIGHT_BACKEND",
        "HOME_ASSISTANT_URL",
        "HOME_ASSISTANT_TOKEN",
        "HOME_ASSISTANT_LIGHT_ENTITY",
        "THEO_TIMEZONE",
        "THEO_AUTOMATION_TRIGGERS",
    }
    extras = {k: v for k, v in values.items() if k not in known}
    if extras:
        lines.append("")
        lines.append("# Custom variables")
        for k, v in sorted(extras.items()):
            lines.append(f"{k}={_fmt(v)}")

    return "\n".join(lines) + "\n"


def write_env_secure(env_path: Path, values: dict[str, str]) -> None:
    """Atomically write .env with 0600 permissions (owner read/write only)."""
    env_path.parent.mkdir(parents=True, exist_ok=True)
    content = format_env_file(values)

    fd, tmp_name = tempfile.mkstemp(prefix=".env.tmp.", dir=str(env_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp_path, env_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _ensure_git_repo_hint(base_dir: Path, output_fn: Callable[[str], None]) -> None:
    if (base_dir / ".git").exists():
        return
    output_fn("\nNote: No .git directory found here (needed for automatic plugin rollback).")
    try:
        res = subprocess.run(
            ["git", "init"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            output_fn("  Initialized a local git repository for plugin rollback tracking.")
        else:
            output_fn("  Install git later if you want automatic plugin rollback commits.")
    except FileNotFoundError:
        output_fn("  git is not installed; plugins will still work without rollback commits.")


def verify_gemini_api_key(api_key: str, timeout: float = 6.0) -> tuple[bool | None, str]:
    """Check Gemini API key against AI Studio without putting the key in the URL.

    Returns (True, message) on success, (False, message) on definitive auth error,
    or (None, message) when offline / network unavailable.
    """
    try:
        import httpx

        resp = httpx.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            params={"pageSize": 1},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return True, "Gemini API key verified."
        if resp.status_code in (400, 401, 403):
            return False, f"Gemini API rejected that key (HTTP {resp.status_code})."
        return None, f"Could not verify Gemini key (HTTP {resp.status_code})."
    except Exception as exc:
        return None, f"Skipped live check (offline or unreachable: {type(exc).__name__})."


def verify_telegram_token(token: str, timeout: float = 6.0) -> tuple[bool | None, str]:
    """Check Telegram bot token via getMe.

    Returns (True, message) on success, (False, message) on definitive auth error,
    or (None, message) when offline / network unavailable.
    """
    try:
        import httpx

        resp = httpx.get(f"https://api.telegram.org/bot{token}/getMe", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            username = (data.get("result") or {}).get("username")
            if username:
                return True, f"Telegram bot verified (@{username})."
            return True, "Telegram bot token verified."
        if resp.status_code in (401, 404):
            return False, f"Telegram rejected that bot token (HTTP {resp.status_code})."
        return None, f"Could not verify Telegram token (HTTP {resp.status_code})."
    except Exception as exc:
        return None, f"Skipped live check (offline or unreachable: {type(exc).__name__})."


def run_setup_wizard(
    env_path: Path,
    *,
    base_dir: Path | None = None,
    mode: str = "telegram",
    full: bool = True,
    verify_live: bool = True,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    output_fn: Callable[[str], None] = print,
) -> dict[str, str]:
    """Run the interactive setup wizard, save .env, and reload env vars."""
    values = _collect_effective_env(env_path)
    missing = get_missing_required_keys(values, mode=mode)

    output_fn("")
    output_fn("=== Theodore (Theo) First-Run Setup ===")
    if full:
        output_fn("Press Enter to keep any default or existing value shown in [brackets].")
        output_fn("Secrets are hidden while typing.\n")
    else:
        output_fn(f"Missing required setting(s) for {mode} mode: {', '.join(missing)}\n")

    def need(key: str) -> bool:
        return full or key in missing

    if need("GEMINI_API_KEY"):
        while True:
            api_key = _prompt_value(
                "Gemini API key",
                default=values.get("GEMINI_API_KEY", ""),
                secret=True,
                required=True,
                help_text="Get a free key at https://aistudio.google.com/apikey",
                input_fn=input_fn,
                secret_fn=secret_fn,
                output_fn=output_fn,
            )
            if not verify_live:
                values["GEMINI_API_KEY"] = api_key
                break
            ok, msg = verify_gemini_api_key(api_key)
            output_fn(f"  {msg}")
            if ok is False:
                retry = input_fn("  Re-enter Gemini API key? [Y/n]: ").strip().lower()
                if retry in ("n", "no"):
                    values["GEMINI_API_KEY"] = api_key
                    break
                continue
            values["GEMINI_API_KEY"] = api_key
            break

    if need("GEMINI_MODEL"):
        values["GEMINI_MODEL"] = _prompt_value(
            "Gemini model",
            default=values.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            required=True,
            help_text="Recommended: gemini-3.5-flash-lite (fast, free-tier friendly).",
            input_fn=input_fn,
            secret_fn=secret_fn,
            output_fn=output_fn,
        )

    if (mode == "telegram" or full) and need("TELEGRAM_BOT_TOKEN"):
        while True:
            bot_token = _prompt_value(
                "Telegram bot token",
                default=values.get("TELEGRAM_BOT_TOKEN", ""),
                secret=True,
                required=(mode == "telegram"),
                help_text="Create a bot by messaging @BotFather on Telegram and running /newbot.",
                validator=_validate_telegram_token,
                input_fn=input_fn,
                secret_fn=secret_fn,
                output_fn=output_fn,
            )
            if not bot_token or not verify_live:
                values["TELEGRAM_BOT_TOKEN"] = bot_token
                break
            ok, msg = verify_telegram_token(bot_token)
            output_fn(f"  {msg}")
            if ok is False:
                retry = input_fn("  Re-enter Telegram bot token? [Y/n]: ").strip().lower()
                if retry in ("n", "no"):
                    values["TELEGRAM_BOT_TOKEN"] = bot_token
                    break
                continue
            values["TELEGRAM_BOT_TOKEN"] = bot_token
            break

    if (mode == "telegram" or full) and need("TELEGRAM_ALLOWED_USER_ID"):
        values["TELEGRAM_ALLOWED_USER_ID"] = _prompt_value(
            "Your numeric Telegram user ID",
            default=values.get("TELEGRAM_ALLOWED_USER_ID", ""),
            required=(mode == "telegram"),
            help_text="Message @userinfobot on Telegram to find your numeric ID (security allowlist).",
            validator=_validate_int,
            input_fn=input_fn,
            secret_fn=secret_fn,
            output_fn=output_fn,
        )

    if full:
        backend = _prompt_value(
            "Smart-light backend (mock/home_assistant/kasa/hue)",
            default=values.get("LIGHT_BACKEND", DEFAULT_LIGHT_BACKEND),
            required=True,
            help_text="Use 'mock' to test safely without smart lights configured yet.",
            validator=_validate_light_backend,
            input_fn=input_fn,
            secret_fn=secret_fn,
            output_fn=output_fn,
        ).lower()
        values["LIGHT_BACKEND"] = backend

        if backend == "home_assistant":
            values["HOME_ASSISTANT_URL"] = _prompt_value(
                "Home Assistant URL",
                default=values.get("HOME_ASSISTANT_URL", DEFAULT_HA_URL),
                required=True,
                input_fn=input_fn,
                secret_fn=secret_fn,
                output_fn=output_fn,
            ).rstrip("/")
            values["HOME_ASSISTANT_TOKEN"] = _prompt_value(
                "Home Assistant long-lived access token",
                default=values.get("HOME_ASSISTANT_TOKEN", ""),
                secret=True,
                required=True,
                input_fn=input_fn,
                secret_fn=secret_fn,
                output_fn=output_fn,
            )
            values["HOME_ASSISTANT_LIGHT_ENTITY"] = _prompt_value(
                "Home Assistant default light entity",
                default=values.get("HOME_ASSISTANT_LIGHT_ENTITY", DEFAULT_HA_ENTITY),
                required=True,
                input_fn=input_fn,
                secret_fn=secret_fn,
                output_fn=output_fn,
            )

        tz = _prompt_value(
            "Timezone (optional, blank for system local)",
            default=values.get("THEO_TIMEZONE", ""),
            required=False,
            help_text="Examples: America/Chicago, America/New_York, Europe/London, UTC",
            validator=_validate_timezone,
            input_fn=input_fn,
            secret_fn=secret_fn,
            output_fn=output_fn,
        )
        if tz:
            values["THEO_TIMEZONE"] = tz
        else:
            values.pop("THEO_TIMEZONE", None)

        values["THEO_AUTOMATION_TRIGGERS"] = _prompt_value(
            "Apple Shortcuts automation triggers (comma-separated)",
            default=values.get("THEO_AUTOMATION_TRIGGERS", DEFAULT_AUTOMATION_TRIGGERS),
            required=False,
            input_fn=input_fn,
            secret_fn=secret_fn,
            output_fn=output_fn,
        ) or DEFAULT_AUTOMATION_TRIGGERS

    write_env_secure(env_path, values)
    load_dotenv(env_path, override=True)
    output_fn(f"\nSaved configuration to {env_path} (permissions: 0600).")

    if base_dir is not None:
        _ensure_git_repo_hint(base_dir, output_fn)

    output_fn("Setup complete!\n")
    return values


def ensure_configured(
    env_path: Path,
    *,
    base_dir: Path | None = None,
    mode: str = "telegram",
) -> bool:
    """Ensure required config exists, prompting interactively if on a TTY.

    Returns True if the setup wizard ran (so caller should rebuild Settings).
    """
    effective = _collect_effective_env(env_path)
    missing = get_missing_required_keys(effective, mode=mode)
    if not missing:
        return False

    if not sys.stdin.isatty():
        raise SystemExit(
            f"Missing required configuration for {mode} mode: {', '.join(missing)}.\n"
            "Run `python -m src.main --setup` interactively (or copy .env.example to .env) "
            "before starting Theo as a background service."
        )

    # First-time setup (no .env file yet) runs the full wizard; otherwise just fills missing keys.
    is_first_run = not env_path.exists()
    run_setup_wizard(env_path, base_dir=base_dir, mode=mode, full=is_first_run)
    return True
