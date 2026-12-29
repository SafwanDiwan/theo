"""Automated verification tests for Theodore (Theo)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google import genai
from google.genai import types

from src.brain import TheoBrain
from src.config import Settings
from src.main import _is_automation_trigger, _strip_automation_prefix
from src.mcp_client import MCPClientManager, build_function_declaration, make_namespaced_tool_name
from src.memory import MemoryStore
from src.plugin_manager import PluginManager
from src.setup_wizard import (
    ensure_configured,
    get_missing_required_keys,
    load_existing_env,
    mask_secret,
    run_setup_wizard,
)
from src.tools import CoreTools

VALID_WEATHER_PLUGIN = '''
import os


def _format_temp(value: float) -> str:
    return f"{value:.1f}F"


def get_weather(city: str) -> str:
    """Return a mock current weather reading for a city."""
    api_key = os.getenv("OPTIONAL_WEATHER_KEY", "")
    suffix = " (auth)" if api_key else ""
    return f"{city}: {_format_temp(68.5)}, clear{suffix}"
'''

CRASHING_PLUGIN = '''
def boom(x: str) -> str:
    """Always raises to test runtime isolation."""
    raise RuntimeError(f"exploded on {x}")
'''


class TestMemoryStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "theo.db"
        self.mem = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_wal_mode_and_persistence_across_restarts(self) -> None:
        self.assertEqual(self.mem.get_journal_mode(), "wal")
        self.assertTrue(self.mem.save_fact("I live in Minnesota."))
        self.assertFalse(self.mem.save_fact("I live in Minnesota."))  # duplicate ignored
        self.mem.add_message("user", "Remember that I live in Minnesota.", source="telegram")
        self.mem.add_message("model", "Got it, I'll remember that.", source="telegram")

        # Simulate restart with a fresh MemoryStore instance
        restarted = MemoryStore(self.db_path)
        facts = restarted.get_facts()
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["fact"], "I live in Minnesota.")

        msgs = restarted.get_recent_messages(limit=20)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "model")

        removed = restarted.forget_fact("minnesota")
        self.assertEqual(removed, ["I live in Minnesota."])
        self.assertEqual(restarted.get_facts(), [])

    def test_rules_expiry_and_deletion(self) -> None:
        r1 = self.mem.save_rule("Guest mode: do not run automatic light triggers.")
        self.mem.save_rule("Temp rule that already expired.", expires_in_hours=1.0)

        # Force the second rule to be in the past
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "UPDATE rules SET expires_at = '2000-01-01 00:00:00' WHERE rule_text LIKE 'Temp%'"
            )
            conn.commit()

        active = self.mem.get_active_rules(prune=True)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["id"], r1["id"])

        deleted = self.mem.delete_rule("guest")
        self.assertEqual(len(deleted), 1)
        self.assertEqual(self.mem.get_active_rules(), [])

    def test_tool_suggestions_tracker(self) -> None:
        self.mem.upsert_tool_suggestion("Weather", "Open-Meteo REST plugin", "suggested")
        self.mem.upsert_tool_suggestion("stocks", "Alpha Vantage plugin", "declined")
        self.mem.upsert_tool_suggestion("weather", "weather_open_meteo plugin", "installed")

        rows = {r["topic"]: r for r in self.mem.get_tool_suggestions()}
        self.assertEqual(rows["weather"]["status"], "installed")
        self.assertEqual(rows["stocks"]["status"], "declined")

        with self.assertRaises(ValueError):
            self.mem.upsert_tool_suggestion("transit", "Metro API", "maybe")

    def test_fts5_search_and_legacy_db_backfill(self) -> None:
        # Simulate upgrading a pre-FTS5 database containing an old message
        legacy_path = Path(self.tmp.name) / "legacy.db"
        with sqlite3.connect(str(legacy_path)) as conn:
            conn.execute(
                """
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'telegram',
                    timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "INSERT INTO messages (role, content, source, timestamp) "
                "VALUES ('user', 'My dentist appointment is with Dr. Rivera.', 'telegram', '2025-01-15 10:00:00')"
            )
            conn.commit()

        upgraded = MemoryStore(legacy_path)
        self.assertTrue(upgraded.fts_enabled)
        hits = upgraded.search_messages("dentist Rivera")
        self.assertEqual(len(hits), 1)
        self.assertIn("Dr. Rivera", hits[0]["content"])

        # Add a newer message and verify days filter + punctuation safety
        upgraded.add_message("user", "Wait, what's the C++ compiler flag?", source="telegram")
        recent_only = upgraded.search_messages("dentist", days=30)
        self.assertEqual(recent_only, [])
        punct_hits = upgraded.search_messages("C++ compiler")
        self.assertEqual(len(punct_hits), 1)

    def test_rolling_summaries_and_search_history_tool(self) -> None:
        for i in range(10):
            self.mem.add_message("user", f"Project Apollo note {i}: battery pack testing.", source="telegram")

        # Keep newest 3 live -> 7 older unsummarized messages available
        unsummarized = self.mem.get_unsummarized_messages(keep_recent=3, limit=5)
        self.assertEqual(len(unsummarized), 5)
        self.assertEqual(unsummarized[0]["content"], "Project Apollo note 0: battery pack testing.")

        saved = self.mem.save_summary(
            start_message_id=unsummarized[0]["id"],
            end_message_id=unsummarized[-1]["id"],
            period_start=unsummarized[0]["timestamp"],
            period_end=unsummarized[-1]["timestamp"],
            summary="- User tested battery packs for Project Apollo.",
        )
        self.assertEqual(self.mem.get_last_summarized_message_id(), saved["end_message_id"])
        self.assertEqual(len(self.mem.get_recent_summaries(limit=6)), 1)

        # Verify CoreTools.search_history returns both message and summary matches
        settings = Settings(base_dir=Path(self.tmp.name), db_path=self.db_path)
        pm = PluginManager(
            base_dir=Path(self.tmp.name),
            plugins_dir=Path(self.tmp.name) / "plugins",
            staging_dir=Path(self.tmp.name) / "plugins_staging",
            disabled_dir=Path(self.tmp.name) / "plugins_disabled",
            memory=self.mem,
        )
        tools = CoreTools(settings, self.mem, pm)
        res = tools.search_history("Apollo")
        self.assertGreaterEqual(len(res["message_matches"]), 1)
        self.assertEqual(len(res["summary_matches"]), 1)

    def test_semantic_embeddings_and_hybrid_search(self) -> None:
        m1 = self.mem.add_message("user", "Loved the ramen spot downtown.", source="telegram")
        m2 = self.mem.add_message("user", "Need to renew my car registration.", source="telegram")
        # Orthogonal unit vectors: query matches ramen (m1), NOT registration (m2)
        self.mem.save_embedding("message", m1, [1.0, 0.0, 0.0], "gemini-embedding-2")
        self.mem.save_embedding("message", m2, [0.0, 1.0, 0.0], "gemini-embedding-2")
        self.assertEqual(self.mem.count_embeddings(), 2)

        # FTS5 keyword miss ("restaurant") is caught semantically!
        sem_hits = self.mem.search_semantic_messages([0.95, 0.05, 0.0], limit=5, min_score=0.5)
        self.assertEqual(len(sem_hits), 1)
        self.assertEqual(sem_hits[0]["id"], m1)
        self.assertIn("ramen", sem_hits[0]["content"])

        # Hybrid search merges semantic match even when FTS5 returns nothing
        settings = Settings(base_dir=Path(self.tmp.name), db_path=self.db_path, gemini_api_key="dummy")
        pm = PluginManager(
            base_dir=Path(self.tmp.name),
            plugins_dir=Path(self.tmp.name) / "plugins",
            staging_dir=Path(self.tmp.name) / "plugins_staging",
            disabled_dir=Path(self.tmp.name) / "plugins_disabled",
            memory=self.mem,
        )
        mcp = MCPClientManager(Path(self.tmp.name) / "mcp_config.json")
        brain = TheoBrain(settings, self.mem, pm, mcp, client=MagicMock(spec=genai.Client))
        with patch.object(brain, "embed_text", return_value=([0.98, 0.02, 0.0], "gemini-embedding-2")):
            hybrid = asyncio.run(brain._hybrid_search_history("restaurant"))
        self.assertEqual([m["id"] for m in hybrid["message_matches"]], [m1])

    def test_undo_helpers_and_scheduler(self) -> None:
        from datetime import datetime, timezone
        from src.scheduler import TheoScheduler, cron_matches, validate_cron_expr

        # Undo fact, rule, and exchange
        self.mem.save_fact("First fact")
        self.mem.save_fact("Second fact")
        undone_fact = self.mem.undo_last_fact()
        self.assertEqual(undone_fact["fact"], "Second fact")
        self.assertEqual([f["fact"] for f in self.mem.get_facts()], ["First fact"])

        self.mem.save_rule("Rule A")
        self.mem.save_rule("Rule B")
        undone_rule = self.mem.undo_last_rule()
        self.assertEqual(undone_rule["rule_text"], "Rule B")
        self.assertEqual(len(self.mem.get_active_rules()), 1)

        self.mem.add_message("user", "hello", source="telegram")
        self.mem.add_message("model", "hi there", source="telegram")
        self.assertEqual(self.mem.undo_last_exchange(), 2)
        self.assertEqual(self.mem.count_messages(), 0)

        # Cron validation & matching
        self.assertIsNone(validate_cron_expr("0 8 * * *"))
        self.assertIsNone(validate_cron_expr("*/15 9-17 * * 1-5"))
        self.assertIsNotNone(validate_cron_expr("bad cron"))
        dt = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc)  # Tuesday
        self.assertTrue(cron_matches("0 8 * * 2", dt))
        self.assertFalse(cron_matches("0 9 * * 2", dt))

        # One-shot + recurring firing & dedup
        one_shot = self.mem.save_schedule("Take out trash", run_at="2026-12-29 07:59:00", mode="notify")
        recurring = self.mem.save_schedule("Morning brief", cron_expr="0 8 * * *", mode="agent")

        fired: list[int] = []

        async def on_trigger(sched: dict) -> None:
            fired.append(int(sched["id"]))

        scheduler = TheoScheduler(self.mem, on_trigger=on_trigger, timezone_name="UTC")
        t1 = asyncio.run(scheduler.tick(now_utc=dt))
        t2 = asyncio.run(scheduler.tick(now_utc=dt))  # same minute -> must not double-fire
        self.assertEqual(t1, [one_shot["id"], recurring["id"]])
        self.assertEqual(t2, [])
        self.assertEqual(fired, [one_shot["id"], recurring["id"]])
        # One-shot disabled after firing; recurring stays enabled
        remaining = [s["id"] for s in self.mem.get_active_schedules()]
        self.assertEqual(remaining, [recurring["id"]])


class TestPluginManager(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        subprocess.run(["git", "init"], cwd=str(self.base), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(self.base), check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(self.base), check=True)

        self.mem = MemoryStore(self.base / "data" / "theo.db")
        self.pm = PluginManager(
            base_dir=self.base,
            plugins_dir=self.base / "plugins",
            staging_dir=self.base / "plugins_staging",
            disabled_dir=self.base / "plugins_disabled",
            memory=self.mem,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ast_blocks_dangerous_code_and_contract_violations(self) -> None:
        bad_snippets = [
            ('os_system', 'import os\ndef bad(x: str) -> str:\n    """d"""\n    os.system("rm -rf /")\n    return x\n'),
            ('os_alias', 'import os as _o\ndef bad(x: str) -> str:\n    """d"""\n    _o.popen("id")\n    return x\n'),
            ('os_from_import', 'from os import unlink\ndef bad(x: str) -> str:\n    """d"""\n    unlink("/tmp/x")\n    return x\n'),
            ('eval_call', 'def bad(x: str) -> str:\n    """d"""\n    return str(eval(x))\n'),
            ('exec_call', 'def bad(x: str) -> str:\n    """d"""\n    exec(x)\n    return x\n'),
            ('compile_call', 'def bad(x: str) -> str:\n    """d"""\n    compile(x, "a", "exec")\n    return x\n'),
            ('dunder_import', 'def bad(x: str) -> str:\n    """d"""\n    __import__("os")\n    return x\n'),
            ('subprocess_import', 'import subprocess\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('shutil_import', 'from shutil import rmtree\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('ctypes_import', 'import ctypes\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('importlib_import', 'import importlib\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('sys_import', 'import sys\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('socket_import', 'import socket\ndef bad(x: str) -> str:\n    """d"""\n    return x\n'),
            ('pathlib_import', 'from pathlib import Path\ndef bad(x: str) -> str:\n    """d"""\n    return str(Path(x))\n'),
            ('open_call', 'def bad(x: str) -> str:\n    """d"""\n    return open(x).read()\n'),
            ('getattr_call', 'def bad(x: str) -> str:\n    """d"""\n    return str(getattr(str, x))\n'),
            ('os_assign_alias', 'import os\ndef bad(x: str) -> str:\n    """d"""\n    m = os\n    m.system(x)\n    return x\n'),
            ('os_replace', 'import os\ndef bad(x: str) -> str:\n    """d"""\n    os.replace(x, "y")\n    return x\n'),
            ('eval_assign_alias', 'def bad(x: str) -> str:\n    """d"""\n    f = eval\n    return str(f(x))\n'),
            ('syntax_err', 'def bad(:\n    pass\n'),
            ('no_docstring', 'def bad(x: str) -> str:\n    return x\n'),
            ('no_hints', 'def bad(x):\n    """d"""\n    return x\n'),
            ('two_public_funcs', 'def a(x: str) -> str:\n    """d"""\n    return x\ndef b(x: str) -> str:\n    """d"""\n    return x\n'),
        ]
        for label, code in bad_snippets:
            with self.subTest(label=label):
                res = self.pm.stage_plugin("bad_plugin", code, "should fail")
                self.assertFalse(res["ok"], f"Expected rejection for {label}")
                self.assertFalse((self.base / "plugins_staging" / "bad_plugin.py").exists())

    def test_stage_approve_hotload_git_commit_and_disable(self) -> None:
        self.mem.upsert_tool_suggestion("weather", "Open-Meteo REST plugin", "suggested")

        staged = self.pm.stage_plugin(
            plugin_name="weather_mock",
            python_code=VALID_WEATHER_PLUGIN,
            summary="Fetches mock weather.",
            topic="weather",
        )
        self.assertTrue(staged["ok"], staged)
        self.assertEqual(staged["entry_function"], "get_weather")

        approved = self.pm.approve_plugin("weather_mock")
        self.assertTrue(approved["ok"], approved)
        self.assertEqual(approved["git"], "committed")

        # Verify topic marked installed
        suggestions = {r["topic"]: r["status"] for r in self.mem.get_tool_suggestions()}
        self.assertEqual(suggestions["weather"], "installed")

        # Verify git commit created
        log = subprocess.run(
            ["git", "log", "-n", "1", "--pretty=%s"],
            cwd=str(self.base),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Approve plugin: weather_mock", log.stdout)

        # Verify safe execution
        out = asyncio.run(self.pm.call_plugin_safe("get_weather", {"city": "Minneapolis"}))
        self.assertEqual(out, "Minneapolis: 68.5F, clear")

        # Verify disable/rollback
        disabled = self.pm.disable_plugin("weather_mock")
        self.assertTrue(disabled["ok"], disabled)
        self.assertEqual(disabled["git"], "committed removal")
        self.assertIsNone(self.pm.find_plugin_by_function("get_weather"))

        # Verify restore/revert brings it back and hot-loads it
        restored = self.pm.restore_plugin("weather_mock")
        self.assertTrue(restored["ok"], restored)
        self.assertEqual(restored["git"], "committed")
        self.assertIsNotNone(self.pm.find_plugin_by_function("get_weather"))

    def test_detects_missing_deps_and_env_vars(self) -> None:
        code = '''
import os
import nonexistent_theo_pkg_xyz


def fetch_stock(symbol: str) -> str:
    """Fetch a quote using an API key."""
    key = os.getenv("THEO_TEST_MISSING_STOCK_KEY")
    return f"{symbol}:{key}"
'''
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("THEO_TEST_MISSING_STOCK_KEY", None)
            staged = self.pm.stage_plugin("stock_demo", code, "Demo stock plugin", topic="stocks")
        self.assertTrue(staged["ok"], staged)
        self.assertIn("nonexistent_theo_pkg_xyz", staged["missing_deps"])
        self.assertIn("THEO_TEST_MISSING_STOCK_KEY", staged["missing_env_vars"])

        # Failed import keeps draft staged with a pip install hint
        failed = self.pm.approve_plugin("stock_demo")
        self.assertFalse(failed["ok"])
        self.assertTrue(failed.get("kept_staged"))
        self.assertIn("pip install nonexistent_theo_pkg_xyz", failed["error"])
        self.assertTrue((self.base / "plugins_staging" / "stock_demo.py").exists())
        self.assertTrue((self.base / "plugins_staging" / "stock_demo.meta.json").exists())

    def test_pypi_mapping_and_safe_package_installer(self) -> None:
        self.assertEqual(PluginManager.resolve_pypi_package("kasa"), "python-kasa")
        self.assertEqual(PluginManager.resolve_pypi_package("bs4"), "beautifulsoup4")
        self.assertEqual(PluginManager.resolve_pypi_package("requests"), "requests")

        # Reject flags / shell injection attempts
        bad = PluginManager.install_packages(["--index-url=https://evil.example"])
        self.assertFalse(bad["ok"])
        bad2 = PluginManager.install_packages(["pkg; rm -rf /"])
        self.assertFalse(bad2["ok"])

        # Reject unsupported *args in plugin signature at approval time
        varargs_plugin = '''
def bad_sig(*args: str) -> str:
    """Uses unsupported varargs."""
    return ",".join(args)
'''
        staged = self.pm.stage_plugin("varargs_bad", varargs_plugin, "bad sig")
        self.assertTrue(staged["ok"])
        res = self.pm.approve_plugin("varargs_bad")
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("kept_staged"))
        self.assertIn("*args", res["error"])

        # Mock successful dep install + approval
        with (
            patch.object(
                PluginManager,
                "install_packages",
                return_value={"ok": True, "installed": ["python-kasa"], "output": ""},
            ) as mock_install,
        ):
            code = '''
def greet(name: str) -> str:
    """Say hi."""
    return f"hi {name}"
'''
            self.pm.stage_plugin("greet_ok", code, "Greets user")
            meta_path = self.base / "plugins_staging" / "greet_ok.meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["missing_deps"] = ["kasa"]
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            approved = self.pm.approve_plugin_with_deps("greet_ok")
            self.assertTrue(approved["ok"], approved)
            self.assertEqual(approved["installed_packages"], ["python-kasa"])
            mock_install.assert_called_once_with(["kasa"])

    def test_runtime_plugin_crash_is_contained(self) -> None:
        self.pm.stage_plugin("crash_test", CRASHING_PLUGIN, "Crashes intentionally")
        approved = self.pm.approve_plugin("crash_test")
        self.assertTrue(approved["ok"])
        out = asyncio.run(self.pm.call_plugin_safe("boom", {"x": "hi"}))
        self.assertIsInstance(out, dict)
        self.assertIn("RuntimeError", out["error"])
        self.assertIn("/disable_plugin crash_test", out["error"])


class TestMCPAndBrain(unittest.TestCase):
    def test_mcp_schema_declaration_and_namespacing(self) -> None:
        name = make_namespaced_tool_name("home-assistant", "turn on")
        self.assertEqual(name, "mcp__home-assistant__turn_on")
        decl = build_function_declaration(
            name,
            "Toggle a light",
            {"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]},
        )
        self.assertEqual(decl.name, name)
        self.assertIsNotNone(decl.parameters_json_schema)

    def test_mcp_stdio_roundtrip_and_fault_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            server_script = tmp_path / "dummy_mcp_server.py"
            server_script.write_text(
                """
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("dummy")

@mcp.tool()
def ping(label: str) -> str:
    \"\"\"Return pong with label.\"\"\"
    return f"pong:{label}"

if __name__ == "__main__":
    mcp.run(transport="stdio")
""",
                encoding="utf-8",
            )
            cfg_path = tmp_path / "mcp_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "dummy": {
                                "enabled": True,
                                "transport": "stdio",
                                "command": sys.executable,
                                "args": [str(server_script)],
                            },
                            "broken": {
                                "enabled": True,
                                "transport": "stdio",
                                "command": "/nonexistent/binary/that/fails",
                                "args": [],
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            async def _exercise() -> tuple[dict, str, dict]:
                mgr = MCPClientManager(cfg_path)
                try:
                    info = await mgr.connect_all()
                    decls = mgr.get_function_declarations()
                    schema = decls[0].parameters_json_schema if decls else {}
                    res = await mgr.call_tool("mcp__dummy__ping", {"label": "theo"})
                    return info, res, schema
                finally:
                    await mgr.close()

            info, res, schema = asyncio.run(_exercise())
            self.assertIn("dummy", info["connected"])
            self.assertIn("broken", info["errors"])
            self.assertIn("label", schema.get("properties", {}))
            self.assertEqual(res, "pong:theo")

    def test_brain_prompt_tool_schemas_and_automation_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                base_dir=base,
                db_path=base / "data" / "theo.db",
                plugins_dir=base / "plugins",
                plugins_staging_dir=base / "plugins_staging",
                plugins_disabled_dir=base / "plugins_disabled",
                mcp_config_path=base / "mcp_config.json",
                gemini_api_key="dummy-key",
                gemini_model="gemini-3.5-flash-lite",
                gemini_fallback_models=(),
            )
            settings.ensure_dirs()
            mem = MemoryStore(settings.db_path)
            mem.save_fact("Lives in Minnesota")
            mem.save_rule("Guest mode: no automatic lights")
            mem.upsert_tool_suggestion("stocks", "Alpha Vantage", "declined")

            pm = PluginManager(
                base_dir=base,
                plugins_dir=settings.plugins_dir,
                staging_dir=settings.plugins_staging_dir,
                disabled_dir=settings.plugins_disabled_dir,
                memory=mem,
            )
            pm.stage_plugin("weather_mock", VALID_WEATHER_PLUGIN, "Mock weather", topic="weather")
            pm.approve_plugin("weather_mock")

            mcp = MCPClientManager(settings.mcp_config_path)
            tools = CoreTools(settings, mem, pm)

            # Build a fake Gemini client whose async generate_content first calls save_rule,
            # then returns a final reply.
            call_count = {"n": 0}

            async def fake_generate_content(model, contents, config):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    fc = types.FunctionCall(
                        name="save_rule",
                        args={"rule_text": "Keep notifications quiet after 10pm."},
                    )
                    part = types.Part(function_call=fc)
                    content = types.Content(role="model", parts=[part])
                    return SimpleNamespace(
                        function_calls=[fc],
                        candidates=[SimpleNamespace(content=content)],
                        text="",
                    )
                return SimpleNamespace(
                    function_calls=[],
                    candidates=[],
                    text="Got it, I'll keep notifications quiet after 10pm.",
                )

            fake_client = MagicMock(spec=genai.Client)
            fake_client.aio.models.generate_content = fake_generate_content
            # Keep real _api_client=None compatible with FunctionDeclaration.from_callable
            fake_client.vertexai = False

            brain = TheoBrain(
                settings=settings,
                memory=mem,
                plugin_manager=pm,
                mcp_client=mcp,
                core_tools=tools,
                client=fake_client,
            )

            prompt = brain.build_system_instruction()
            self.assertIn("Theodore", prompt)
            self.assertIn("Theo", prompt)
            self.assertIn("Lives in Minnesota", prompt)
            self.assertIn("Guest mode: no automatic lights", prompt)
            self.assertIn("topic='stocks' | status='declined'", prompt)
            # Confirm plugin tool is exposed via declarations rather than repeated in prompt text
            decls, _ = brain._build_unified_tools()
            decl_names = [d.name for d in decls]
            self.assertIn("get_weather", decl_names)
            self.assertIn("search_history", decl_names)
            self.assertIn("ask_strong_model", decl_names)

            turn = asyncio.run(brain.process_input("Quiet hours after 10pm", is_automation_event=True))
            self.assertEqual(turn.reply, "Got it, I'll keep notifications quiet after 10pm.")
            self.assertEqual(len(turn.tool_calls), 1)
            self.assertEqual(turn.tool_calls[0]["name"], "save_rule")
            self.assertIn("Saved rule", turn.tool_calls[0]["response"]["result"])

            recent = mem.get_recent_messages(limit=5)
            self.assertEqual(recent[0]["role"], "system_event")
            self.assertIn("[AUTOMATION EVENT]", recent[0]["content"])

    def test_web_search_and_retry_backoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                base_dir=base,
                db_path=base / "data" / "theo.db",
                plugins_dir=base / "plugins",
                plugins_staging_dir=base / "plugins_staging",
                plugins_disabled_dir=base / "plugins_disabled",
                mcp_config_path=base / "mcp_config.json",
                gemini_api_key="dummy-key",
                gemini_model="gemini-3.5-flash-lite",
                gemini_fallback_models=(),
            )
            settings.ensure_dirs()
            mem = MemoryStore(settings.db_path)
            pm = PluginManager(
                base_dir=base,
                plugins_dir=settings.plugins_dir,
                staging_dir=settings.plugins_staging_dir,
                disabled_dir=settings.plugins_disabled_dir,
                memory=mem,
            )
            mcp = MCPClientManager(settings.mcp_config_path)

            attempts = {"n": 0}
            seen_tools = {}

            async def fake_grounded_ok(model, contents, config):
                attempts["n"] += 1
                seen_tools["has_google_search"] = bool(
                    config.tools and any(getattr(t, "google_search", None) for t in config.tools)
                )
                chunk = SimpleNamespace(
                    web=SimpleNamespace(title="Example Weather", uri="https://example.com/weather")
                )
                cand = SimpleNamespace(
                    grounding_metadata=SimpleNamespace(grounding_chunks=[chunk])
                )
                return SimpleNamespace(text="It is 42F and sunny.", candidates=[cand])

            fake_client = MagicMock(spec=genai.Client)
            fake_client.aio.models.generate_content = fake_grounded_ok
            fake_client.vertexai = False

            brain = TheoBrain(
                settings=settings,
                memory=mem,
                plugin_manager=pm,
                mcp_client=mcp,
                client=fake_client,
            )

            # 1. Grounded Gemini Google Search path
            out = asyncio.run(brain.web_search("Minneapolis weather"))
            self.assertEqual(attempts["n"], 1)
            self.assertTrue(seen_tools["has_google_search"])
            self.assertIn("42F and sunny", out)
            self.assertIn("Example Weather (https://example.com/weather)", out)

            # 2. Grounding 429 -> instant DuckDuckGo Lite fallback + cooldown skips grounding next time
            grounding_calls = {"n": 0}

            async def fake_429(model, contents, config):
                grounding_calls["n"] += 1
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

            fake_client.aio.models.generate_content = fake_429
            fake_ddg = [
                {
                    "title": "Minneapolis Weather",
                    "url": "https://weather.example/mpls",
                    "snippet": "Clear and 42F.",
                }
            ]
            with (
                patch("src.brain.ddg_instant_answer", return_value="Minneapolis is the largest city in Minnesota."),
                patch.object(TheoBrain, "_ddg_lite_search", return_value=fake_ddg),
            ):
                fb1 = asyncio.run(brain.web_search("Minneapolis weather"))
                fb2 = asyncio.run(brain.web_search("St Paul weather"))

            self.assertEqual(grounding_calls["n"], 1)  # cooled down on second call
            self.assertIn("Instant answer: Minneapolis is the largest city", fb1)
            self.assertIn("Minneapolis Weather (https://weather.example/mpls)", fb1)
            self.assertIn("Clear and 42F.", fb2)

            # 3. Verify DuckDuckGo Lite HTML parser, redirect decoding, text extraction & SSRF guard
            from src.brain import _DDGLiteParser
            from src.web_tools import _clean_ddg_url, extract_html_text, validate_public_url

            self.assertEqual(
                _clean_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs"),
                "https://example.com/docs",
            )
            cleaned_text = extract_html_text(
                "<html><head><style>body{color:red}</style></head><body><script>evil()</script><h1>Docs</h1><p>Hello world.</p></body></html>"
            )
            self.assertEqual(cleaned_text, "Docs\nHello world.")
            self.assertIsNotNone(validate_public_url("file:///etc/passwd"))
            self.assertIsNotNone(validate_public_url("http://localhost:8080/"))
            self.assertIsNotNone(validate_public_url("http://127.0.0.1/secret"))
            self.assertIsNotNone(validate_public_url("http://192.168.1.1/admin"))
            self.assertIsNotNone(validate_public_url("http://169.254.169.254/latest/meta-data"))

            sample_html = (
                '<table><tr><td><a class="result-link" href="https://example.com/a">Title A</a></td></tr>'
                '<tr><td class="result-snippet">Snippet <b>text</b> here.</td></tr></table>'
            )
            parser = _DDGLiteParser()
            parser.feed(sample_html)
            self.assertEqual(
                parser.results,
                [{"title": "Title A", "url": "https://example.com/a", "snippet": "Snippet text here."}],
            )

    def test_model_failover_and_ask_strong_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                base_dir=base,
                db_path=base / "data" / "theo.db",
                plugins_dir=base / "plugins",
                plugins_staging_dir=base / "plugins_staging",
                plugins_disabled_dir=base / "plugins_disabled",
                mcp_config_path=base / "mcp_config.json",
                gemini_api_key="dummy-key",
                gemini_model="gemini-3.5-flash-lite",
                gemini_fallback_models=("gemini-3.1-flash-lite",),
                gemini_strong_models=("gemini-4-hydrogen", "gemini-helium"),
            )
            settings.ensure_dirs()
            mem = MemoryStore(settings.db_path)
            pm = PluginManager(
                base_dir=base,
                plugins_dir=settings.plugins_dir,
                staging_dir=settings.plugins_staging_dir,
                disabled_dir=settings.plugins_disabled_dir,
                memory=mem,
            )
            mcp = MCPClientManager(settings.mcp_config_path)

            called_models: list[str] = []

            async def fake_generate(model, contents, config):
                called_models.append(model)
                if model == "gemini-3.5-flash-lite":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: daily quota hit")
                if model == "gemini-4-hydrogen":
                    raise RuntimeError("503 UNAVAILABLE: high demand")
                return SimpleNamespace(text=f"reply from {model}", candidates=[])

            fake_client = MagicMock(spec=genai.Client)
            fake_client.aio.models.generate_content = fake_generate
            fake_client.vertexai = False

            brain = TheoBrain(
                settings=settings,
                memory=mem,
                plugin_manager=pm,
                mcp_client=mcp,
                client=fake_client,
            )

            # 1. Primary 429 fails over immediately to gemini-3.1-flash-lite
            resp, used = asyncio.run(
                brain._generate_with_models(
                    models=brain._primary_model_chain(),
                    contents="hi",
                    config=types.GenerateContentConfig(),
                )
            )
            self.assertEqual(used, "gemini-3.1-flash-lite")
            self.assertEqual(resp.text, "reply from gemini-3.1-flash-lite")

            # 2. ask_strong_model rotates past 503 on gemini-4-hydrogen to gemini-helium
            strong_out = asyncio.run(brain.ask_strong_model("Write a tricky parser", "Python 3.12"))
            self.assertIn("[Generated by gemini-helium]", strong_out)
            self.assertIn("reply from gemini-helium", strong_out)
            self.assertEqual(
                called_models,
                ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen", "gemini-helium"],
            )

            # 3. Graceful degradation when all strong models fail
            async def always_fail(model, contents, config):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

            fake_client.aio.models.generate_content = always_fail
            fallback_msg = asyncio.run(brain.ask_strong_model("Hard task"))
            self.assertIn("Proceed directly", fallback_msg)

    def test_voice_transcribe_tts_and_live_ui(self) -> None:
        from starlette.testclient import TestClient
        from src.voice_live import _build_live_config, create_voice_app

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                base_dir=base,
                db_path=base / "data" / "theo.db",
                plugins_dir=base / "plugins",
                plugins_staging_dir=base / "plugins_staging",
                plugins_disabled_dir=base / "plugins_disabled",
                mcp_config_path=base / "mcp_config.json",
                gemini_api_key="dummy-key",
                gemini_transcribe_models=("gemini-transcribe-1", "gemini-3.5-flash-lite"),
                gemini_tts_models=("gemini-3.8-flash-lite-tts",),
            )
            settings.ensure_dirs()
            mem = MemoryStore(settings.db_path)
            pm = PluginManager(
                base_dir=base,
                plugins_dir=settings.plugins_dir,
                staging_dir=settings.plugins_staging_dir,
                disabled_dir=settings.plugins_disabled_dir,
                memory=mem,
            )
            mcp = MCPClientManager(settings.mcp_config_path)

            fake_beta = MagicMock(spec=genai.Client)
            tr_calls: list[str] = []

            async def fake_beta_generate(model, contents, config):
                tr_calls.append(model)
                if model == "gemini-transcribe-1":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                if model == "gemini-3.5-flash-lite":
                    return SimpleNamespace(text="Turn on the porch light.", candidates=[])
                # TTS returns raw 16-bit PCM bytes -> should be wrapped in RIFF/WAV
                inline = SimpleNamespace(data=b"\x00\x00" * 240, mime_type="audio/pcm;rate=24000")
                cand = SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(inline_data=inline)]))
                return SimpleNamespace(candidates=[cand], text="")

            fake_beta.aio.models.generate_content = fake_beta_generate
            fake_client = MagicMock(spec=genai.Client)
            fake_client.vertexai = False

            brain = TheoBrain(
                settings=settings,
                memory=mem,
                plugin_manager=pm,
                mcp_client=mcp,
                client=fake_client,
            )
            brain._beta_client = fake_beta

            # 1. Transcribe fails over cleanly across models
            transcript, used = asyncio.run(brain.transcribe_audio(b"fake-ogg-bytes", mime_type="audio/ogg"))
            self.assertEqual(transcript, "Turn on the porch light.")
            self.assertEqual(used, "gemini-3.5-flash-lite")
            self.assertEqual(tr_calls, ["gemini-transcribe-1", "gemini-3.5-flash-lite"])

            # 2. TTS wraps raw PCM bytes into a valid WAV container
            wav_bytes, tts_model = asyncio.run(brain.synthesize_speech("Hello there."))
            self.assertEqual(tts_model, "gemini-3.8-flash-lite-tts")
            self.assertTrue(wav_bytes.startswith(b"RIFF"))
            self.assertIn(b"WAVE", wav_bytes[:16])

            # 3. Live config validates cleanly with Theo's unified tool declarations
            decls, _ = brain._build_unified_tools()
            live_cfg = _build_live_config(brain, decls)
            self.assertIn(types.Modality.AUDIO, live_cfg.response_modalities)
            self.assertEqual(len(live_cfg.tools[0].function_declarations), len(decls))

            # 4. Voice Live web UI serves cleanly (with typed input bar)
            app = create_voice_app(brain)
            client = TestClient(app)
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("Start Live Call", resp.text)
            self.assertIn('id="textForm"', resp.text)
            self.assertIn("renderPluginCard", resp.text)

            # 5. /health and authenticated /event webhook work cleanly
            notified: list[str] = []

            async def fake_notify(text: str) -> None:
                notified.append(text)

            async def fake_webhook_generate(model, contents, config):
                return SimpleNamespace(function_calls=[], candidates=[], text="Event handled!")

            fake_client.aio.models.generate_content = fake_webhook_generate
            authed_app = create_voice_app(
                brain,
                webhook_secret="top-secret-123",
                notify_callback=fake_notify,
            )
            ac = TestClient(authed_app)
            self.assertTrue(ac.get("/health").json()["ok"])
            self.assertEqual(ac.post("/event", json={"event": "Arrived"}).status_code, 401)
            ok_resp = ac.post(
                "/event",
                json={"event": "Door unlocked", "source": "shortcut", "notify": True},
                headers={"Authorization": "Bearer top-secret-123"},
            )
            self.assertEqual(ok_resp.status_code, 200)
            self.assertEqual(ok_resp.json()["reply"], "Event handled!")
            self.assertEqual(notified, ["Event handled!"])

            # 6. Vision media_parts are forwarded to Gemini while SQLite stores compact text
            seen_mime: list[str] = []

            async def fake_vision_generate(model, contents, config):
                for c in contents:
                    for p in getattr(c, "parts", []) or []:
                        inline = getattr(p, "inline_data", None)
                        if inline and getattr(inline, "mime_type", None):
                            seen_mime.append(inline.mime_type)
                return SimpleNamespace(function_calls=[], candidates=[], text="Looks like a cat.")

            fake_client.aio.models.generate_content = fake_vision_generate
            img_part = types.Part.from_bytes(data=b"\xff\xd8\xff\xe0fakejpeg", mime_type="image/jpeg")
            v_turn = asyncio.run(
                brain.process_input("What is this?", source="telegram_photo", media_parts=[img_part])
            )
            self.assertEqual(v_turn.reply, "Looks like a cat.")
            self.assertIn("image/jpeg", seen_mime)
            stored_msgs = mem.get_recent_messages(limit=2)
            self.assertTrue(any("[Image attached]" in m["content"] for m in stored_msgs))

    def test_brain_auto_summarizes_and_injects_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                base_dir=base,
                db_path=base / "data" / "theo.db",
                plugins_dir=base / "plugins",
                plugins_staging_dir=base / "plugins_staging",
                plugins_disabled_dir=base / "plugins_disabled",
                mcp_config_path=base / "mcp_config.json",
                gemini_api_key="dummy-key",
                history_limit=3,
                summary_chunk_size=4,
                max_prompt_summaries=5,
                enable_auto_summary=True,
            )
            settings.ensure_dirs()
            mem = MemoryStore(settings.db_path)
            for i in range(8):
                mem.add_message("user", f"Older message {i} about greenhouse sensors.", source="telegram")

            pm = PluginManager(
                base_dir=base,
                plugins_dir=settings.plugins_dir,
                staging_dir=settings.plugins_staging_dir,
                disabled_dir=settings.plugins_disabled_dir,
                memory=mem,
            )
            mcp = MCPClientManager(settings.mcp_config_path)

            async def fake_generate(model, contents, config):
                return SimpleNamespace(text="- User is setting up greenhouse sensors.", candidates=[])

            fake_client = MagicMock(spec=genai.Client)
            fake_client.aio.models.generate_content = fake_generate
            fake_client.vertexai = False

            brain = TheoBrain(
                settings=settings,
                memory=mem,
                plugin_manager=pm,
                mcp_client=mcp,
                client=fake_client,
            )
            saved = asyncio.run(brain.maybe_summarize_older_messages())
            self.assertIsNotNone(saved)
            prompt = brain.build_system_instruction()
            self.assertIn("greenhouse sensors", prompt)

    def test_automation_trigger_helpers(self) -> None:
        self.assertTrue(_is_automation_trigger("arrived home", ("Arrived Home", "Left Home")))
        self.assertTrue(_is_automation_trigger("[AUTOMATION] Garage opened", ("Arrived Home",)))
        self.assertFalse(_is_automation_trigger("What is the weather?", ("Arrived Home", "Left Home")))
        self.assertEqual(_strip_automation_prefix("[AUTOMATION] Garage opened"), "Garage opened")


class TestSetupWizard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.env_path = self.base / ".env"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_missing_keys_by_mode(self) -> None:
        self.assertEqual(
            get_missing_required_keys({}, mode="telegram"),
            ["GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED_USER_ID"],
        )
        self.assertEqual(get_missing_required_keys({}, mode="cli"), ["GEMINI_API_KEY"])
        self.assertEqual(
            get_missing_required_keys(
                {
                    "GEMINI_API_KEY": "k",
                    "TELEGRAM_BOT_TOKEN": "123:abc",
                    "TELEGRAM_ALLOWED_USER_ID": "not-a-number",
                },
                mode="telegram",
            ),
            ["TELEGRAM_ALLOWED_USER_ID"],
        )
        self.assertEqual(mask_secret("AIzaSy1234567890"), "AIz...890")

    def test_full_wizard_writes_secure_env_and_validates_inputs(self) -> None:
        # Simulate user entering invalid values first, then valid minimal essentials
        secret_inputs = iter(["gem-test-key-123", "bad-token", "123456:real-bot-token"])
        plain_inputs = iter(
            [
                "",  # default gemini-3.5-flash-lite
                "abc",  # invalid user ID -> re-prompt
                "987654321",  # valid user ID
                "Not/A_Zone",  # invalid timezone -> re-prompt
                "America/Chicago",
            ]
        )
        messages: list[str] = []

        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "GEMINI_API_KEY",
                "GEMINI_MODEL",
                "TELEGRAM_BOT_TOKEN",
                "TELEGRAM_ALLOWED_USER_ID",
                "THEO_TIMEZONE",
            ):
                os.environ.pop(k, None)

            run_setup_wizard(
                self.env_path,
                base_dir=self.base,
                mode="telegram",
                full=True,
                verify_live=False,
                input_fn=lambda _: next(plain_inputs),
                secret_fn=lambda _: next(secret_inputs),
                output_fn=messages.append,
            )

        self.assertTrue(self.env_path.exists())
        mode = stat.S_IMODE(self.env_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

        saved = load_existing_env(self.env_path)
        self.assertEqual(saved["GEMINI_API_KEY"], "gem-test-key-123")
        self.assertEqual(saved["GEMINI_MODEL"], "gemini-3.5-flash-lite")
        self.assertEqual(saved["TELEGRAM_BOT_TOKEN"], "123456:real-bot-token")
        self.assertEqual(saved["TELEGRAM_ALLOWED_USER_ID"], "987654321")
        self.assertEqual(saved["THEO_TIMEZONE"], "America/Chicago")
        self.assertNotIn("LIGHT_BACKEND", saved)
        self.assertNotIn("THEO_AUTOMATION_TRIGGERS", saved)
        self.assertTrue((self.base / ".git").exists())

    def test_rerun_preserves_existing_values_and_custom_keys(self) -> None:
        self.env_path.write_text(
            "GEMINI_API_KEY=existing-key\n"
            "TELEGRAM_BOT_TOKEN=111:existing\n"
            "TELEGRAM_ALLOWED_USER_ID=555\n"
            "MY_CUSTOM_FLAG=hello\n",
            encoding="utf-8",
        )
        # Pressing Enter everywhere preserves existing values
        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "GEMINI_API_KEY",
                "GEMINI_MODEL",
                "TELEGRAM_BOT_TOKEN",
                "TELEGRAM_ALLOWED_USER_ID",
                "THEO_TIMEZONE",
            ):
                os.environ.pop(k, None)

            run_setup_wizard(
                self.env_path,
                mode="telegram",
                full=True,
                verify_live=False,
                input_fn=lambda _: "",
                secret_fn=lambda _: "",
                output_fn=lambda _: None,
            )

        saved = load_existing_env(self.env_path)
        self.assertEqual(saved["GEMINI_API_KEY"], "existing-key")
        self.assertEqual(saved["TELEGRAM_BOT_TOKEN"], "111:existing")
        self.assertEqual(saved["TELEGRAM_ALLOWED_USER_ID"], "555")
        self.assertEqual(saved["MY_CUSTOM_FLAG"], "hello")

    def test_wizard_live_verification_reprompts_on_auth_failure(self) -> None:
        secret_inputs = iter(["bad-gem-key", "good-gem-key"])
        plain_inputs = iter(["y", ""])  # retry=y, default model
        outputs: list[str] = []

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "src.setup_wizard.verify_gemini_api_key",
                side_effect=[(False, "Gemini API rejected that key (HTTP 401)."), (True, "Gemini API key verified.")],
            ),
        ):
            for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
                os.environ.pop(k, None)
            run_setup_wizard(
                self.env_path,
                mode="cli",
                full=False,
                verify_live=True,
                input_fn=lambda _: next(plain_inputs),
                secret_fn=lambda _: next(secret_inputs),
                output_fn=outputs.append,
            )

        saved = load_existing_env(self.env_path)
        self.assertEqual(saved["GEMINI_API_KEY"], "good-gem-key")
        self.assertTrue(any("rejected" in line for line in outputs))
        self.assertTrue(any("verified" in line for line in outputs))

    def test_non_tty_fails_cleanly_without_hanging(self) -> None:
        fake_stdin = MagicMock()
        fake_stdin.isatty.return_value = False
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("sys.stdin", fake_stdin),
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("TELEGRAM_BOT_TOKEN", None)
            os.environ.pop("TELEGRAM_ALLOWED_USER_ID", None)
            with self.assertRaises(SystemExit) as ctx:
                ensure_configured(self.env_path, mode="telegram")
            self.assertIn("--setup", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
