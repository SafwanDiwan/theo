# Theodore (Theo) — Personal Assistant

Always-on personal assistant powered by the **Google Gemini API** (`google-genai`), **Telegram**, **SQLite (WAL)**, a **safe self-extending plugin system** (AST validation + Telegram approval + git rollback), a **proactive capability-gap advisor**, and **MCP (Model Context Protocol)** client support.

---

## Project Layout

```text
theo/
├── .venv/                   # Dedicated Python virtual environment
├── .env                     # Secrets (copy from .env.example)
├── mcp_config.json          # Declarative list of MCP servers
├── theo.service             # systemd unit template for Debian
├── requirements.txt
├── data/
│   └── theo.db              # SQLite database (WAL mode for power-cut safety)
├── plugins/                 # Approved, active self-generated plugins
├── plugins_staging/         # Drafts awaiting Telegram Approve/Reject
├── plugins_disabled/        # Archived / rolled-back plugins
├── src/
│   ├── config.py            # Paths, env vars, and Settings
│   ├── memory.py            # SQLite helpers (messages, facts, rules, tool_suggestions)
│   ├── plugin_manager.py    # AST validator, staging, hot-loader, git rollback
│   ├── mcp_client.py        # MCP client manager (stdio, SSE, Streamable HTTP)
│   ├── tools.py             # Core built-in tools
│   ├── brain.py             # Gemini API client, dynamic prompt builder, unified tool loop
│   └── main.py              # Telegram polling bot + Apple Shortcuts trigger router + CLI
└── tests/
    └── test_theo.py         # Automated verification suite
```

---

## Quick Start (Standalone)

Clone or copy this folder anywhere and run:

```bash
./start.sh
```
*(On Windows PowerShell, use `.\start.ps1`.)*

On first run, `./start.sh` creates `.venv`, installs dependencies, and launches a minimal **interactive setup wizard** that asks only for your Gemini API key, model, Telegram bot token, Telegram user ID, and optional timezone — saving everything securely to `.env` (`0600`). Secrets are hidden while typing. Integrations (smart lights, weather, APIs, MCP servers) are added on demand via plugins or `mcp_config.json`.

Useful flags:
```bash
./start.sh --cli      # Run locally in terminal mode (only prompts for Gemini API key)
./start.sh --voice    # Run Gemini Live real-time voice UI at http://127.0.0.1:8765
./start.sh --doctor   # Run local diagnostics (env, SQLite/FTS5, git, plugins, MCP)
./start.sh --setup    # Re-run the setup wizard anytime to update settings
```

Or run manually with your existing virtualenv:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.main          # Prompts for missing config on TTY, then starts Telegram bot
python -m src.main --cli    # Terminal mode (only needs GEMINI_API_KEY)
python -m src.main --setup  # Re-run interactive setup wizard
```

> **Headless / systemd note:** If required config is missing when stdin is *not* an interactive terminal (e.g., under `systemd`), Theo will exit immediately with a clear error instructing you to run `python -m src.main --setup` first instead of hanging.

Run automated tests (no API key required):
```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## Deploying to Debian (Headless Dell Inspiron)

### 1. Disable Lid-Close Sleep
Edit `/etc/systemd/logind.conf` and set:
```ini
HandleLidSwitch=ignore
HandleLidSwitchExternalPower=ignore
HandleLidSwitchDocked=ignore
```
Apply with:
```bash
sudo systemctl restart systemd-logind
```

### 2. Install Prerequisites & Set Up Directory
```bash
sudo apt update && sudo apt install -y openssh-server git python3-venv python3-pip
mkdir -p ~/services/theo
```
Copy/clone this project into `/home/<your-user>/services/theo`, create `.venv`, install `requirements.txt`, and configure `.env`.

### 3. Enable the systemd Service
```bash
sudo cp theo.service /etc/systemd/system/theo.service
# Replace <your-user> with your actual Debian username
sudo nano /etc/systemd/system/theo.service
sudo systemctl daemon-reload
sudo systemctl enable --now theo
journalctl -u theo -f
```

---

## Telegram Commands & Automation Events

- `/start` — Greeting and command summary.
- `/plugins` — List active and staged plugins.
- `/disable_plugin <name>` — Unload, archive, and git-commit removal of a plugin.
- `/revert_plugin <name>` — Restore the latest archived copy of a disabled plugin.
- `/reload_mcp` — Reconnect and refresh tools from `mcp_config.json`.
- `/rules` — Show active plain-English behavioral rules.
- `/facts` — Show saved long-term facts.
- `/memories` — Full memory dashboard (facts, rules, schedules, plugins, suggestions, latest summary).
- `/undo` — One-tap buttons to undo the last fact, rule, or chat turn.
- `/schedules` — List active reminders and recurring cron check-ins.
- `/suggestions` — Show capability-gap suggestion history (`suggested` / `declined` / `installed`).
- `/voice` — Get the local Live Voice UI, `/event` webhook, and `/health` links.
- `/voice_reply [on|off]` — toggle spoken audio replies on Telegram (uses Gemini TTS quota; off by default).
- `/status` — Show model, DB journal mode, memory counts, and MCP status.

**Also built in:**
- **Vision / photos on Telegram:** Send any photo, receipt, whiteboard, or screenshot (with an optional caption) and Theo analyzes it directly via Gemini.
- **Persistent reminders & check-ins:** Tell Theo *"Remind me in 30 minutes to..."* or *"Every morning at 8am, check the weather and message me"* (stored in SQLite `schedules`, survives restarts).
- **Single-process Live Voice + Webhook:** Running `./start.sh` starts **both** the Telegram bot and the local Gemini Live UI + `POST /event` automation webhook (`GET /health`) together. Set `THEO_WEBHOOK_SECRET` when exposing `/event` over Tailscale.
- **In-UI plugin approvals + dry-check:** Both Telegram and the Live Voice browser UI support `Approve`, `Install & Approve`, `Dry-Check`, and `Reject` buttons.

**Voice & free-tier upgrades:**
- **Telegram voice notes** work automatically — send any voice memo and Theo transcribes it via `GEMINI_TRANSCRIBE_MODELS` (`gemini-transcribe-1` → `gemini-3.5-transcribe` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`), echoes what it heard, and replies normally. Toggle `/voice_reply on` for spoken replies back.
- **Gemini Live real-time voice** (`./start.sh --voice`) opens a local browser call UI at `http://127.0.0.1:8765` backed by `GEMINI_LIVE_MODELS` (`gemini-4-live` → `gemini-3.8-live` → `gemini-2.5-flash-native-audio-latest`) with barge-in interruption, typed chat input, live transcripts saved to SQLite memory, and full access to Theo's tools. Set `THEO_VOICE_HOST` to your Tailscale IP to use it from your phone.
- **Max free model pools:** Everyday chat fails over automatically (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-2.5-flash-lite` → `gemma-4-31b-it` → `gemma-4-26b-a4b-it`), heavy coding escalates via `ask_strong_model` (`gemini-4-hydrogen` → `gemini-helium` → `gemini-3.8-flash` → `gemini-3.6-flash`), and memory search combines SQLite FTS5 with free semantic embeddings (`gemini-embedding-2` → `gemini-embedding-001`).
- **Free web toolkit:** `web_search` combines Google Search grounding (when available) with keyless DuckDuckGo Instant Answer + DuckDuckGo Lite/HTML (up to 8 results), and `fetch_url` safely reads full public webpages/API docs with SSRF protection.

**Automation events (optional):**
Any shortcut or webhook (e.g., iOS Shortcuts) can send `[AUTOMATION] <event>` to your Telegram bot — or just normal natural language. Theo routes it through Gemini with your active rules so nothing is hardcoded.
