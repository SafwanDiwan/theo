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

On first run, `./start.sh` creates `.venv`, installs dependencies, and launches an **interactive setup wizard** that asks for your Gemini API key, Telegram bot token, Telegram user ID, smart-light backend, and optional timezone/automation triggers—saving everything securely to `.env` (`0600`). Secrets are hidden while typing.

Useful flags:
```bash
./start.sh --cli      # Run locally in terminal mode (only prompts for Gemini API key)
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

## Telegram Commands & Apple Shortcuts Triggers

- `/start` — Greeting and command summary.
- `/plugins` — List active and staged plugins.
- `/disable_plugin <name>` — Unload, archive, and git-commit removal of a plugin.
- `/revert_plugin <name>` — Restore the latest archived copy of a disabled plugin.
- `/reload_mcp` — Reconnect and refresh tools from `mcp_config.json`.
- `/rules` — Show active plain-English behavioral rules.
- `/facts` — Show saved long-term facts.
- `/suggestions` — Show capability-gap suggestion history (`suggested` / `declined` / `installed`).
- `/status` — Show model, DB journal mode, light backend, counts, and MCP status.

**Apple Shortcuts GPS Trigger:**
In iOS Shortcuts, create a Personal Automation on **Arrive** / **Leave** that sends a Telegram message to your bot containing `Arrived Home` or `Left Home` (or anything prefixed with `[AUTOMATION]`). Theo routes these through Gemini as `[AUTOMATION EVENT]` so active rules like *Guest Mode* always override automatic smart-home actions.
