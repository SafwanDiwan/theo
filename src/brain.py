"""Gemini brain & unified tool router for Theodore (Theo)."""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types

from src.config import Settings
from src.mcp_client import MCPClientManager
from src.memory import MemoryStore
from src.plugin_manager import PluginManager
from src.tools import CoreTools

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)


class TheoBrain:
    """Orchestrates prompt building, unified tool routing, and Gemini API turns."""

    def __init__(
        self,
        settings: Settings,
        memory: MemoryStore,
        plugin_manager: PluginManager,
        mcp_client: MCPClientManager,
        core_tools: CoreTools | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.plugin_manager = plugin_manager
        self.mcp_client = mcp_client
        self.core_tools = core_tools or CoreTools(settings, memory, plugin_manager)
        self._client = client

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env before running Theo.")
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def _current_timestamp_label(self) -> str:
        if self.settings.timezone:
            try:
                now = datetime.now(ZoneInfo(self.settings.timezone))
                return now.strftime("%A, %B %d, %Y %I:%M %p %Z")
            except Exception:
                logger.warning("Invalid THEO_TIMEZONE '%s', falling back to local time", self.settings.timezone)
        now = datetime.now().astimezone()
        return now.strftime("%A, %B %d, %Y %I:%M %p %Z")

    def build_system_instruction(self) -> str:
        facts = self.memory.get_facts()
        rules = self.memory.get_active_rules(prune=True)
        summaries = self.memory.get_recent_summaries(limit=self.settings.max_prompt_summaries)
        suggestions = self.memory.get_tool_suggestions()

        sections = [
            'You are Theodore ("Theo"), a calm, concise personal assistant on a private home server.',
            f"Now: {self._current_timestamp_label()}",
        ]

        if facts:
            sections.append("Facts:\n" + "\n".join(f"- {f['fact']}" for f in facts))

        if summaries:
            sections.append(
                "Summaries:\n"
                + "\n".join(f"- [{s['period_start']} to {s['period_end']}] {s['summary']}" for s in summaries)
            )

        if rules:
            rule_lines = [
                f"- [#{r['id']}] {r['rule_text']}"
                + (f" (expires {r['expires_at']} UTC)" if r["expires_at"] else "")
                for r in rules
            ]
            sections.append("Active rules (respect before acting):\n" + "\n".join(rule_lines))

        if suggestions:
            sug_lines = [
                f"- topic='{s['topic']}' | status='{s['status']}' | solution='{s['recommended_solution']}'"
                for s in suggestions
            ]
            sections.append(
                "Tool suggestions (don't re-pitch declined/installed):\n" + "\n".join(sug_lines)
            )

        sections.append(
            "Use your own judgment with your tools. Messages prefixed with `[AUTOMATION EVENT]` "
            "are real-world triggers—check active rules before acting. When a dedicated API plugin "
            "would beat a fallback like `web_search`, briefly mention it once if not already listed "
            "above; if the user says yes, draft it right away."
        )

        return "\n\n".join(sections)

    def _build_unified_tools(self) -> tuple[list[types.FunctionDeclaration], dict[str, Callable[..., Any]]]:
        declarations: list[types.FunctionDeclaration] = []
        core_dispatch: dict[str, Callable[..., Any]] = {}

        for fn in [*self.core_tools.get_tool_functions(), self.web_search]:
            decl = types.FunctionDeclaration.from_callable(
                client=self.client, callable=fn, use_json_schema=True
            )
            declarations.append(decl)
            core_dispatch[decl.name] = fn

        for fn in self.plugin_manager.get_tool_functions():
            try:
                decl = types.FunctionDeclaration.from_callable(
                    client=self.client, callable=fn, use_json_schema=True
                )
                if decl.name in core_dispatch:
                    logger.warning(
                        "Skipping plugin function '%s' because it collides with a core tool.",
                        decl.name,
                    )
                    continue
                declarations.append(decl)
            except Exception as exc:
                logger.warning("Failed to build tool schema for plugin function %r: %s", fn, exc)

        declarations.extend(self.mcp_client.get_function_declarations())
        return declarations, core_dispatch

    async def web_search(self, query: str) -> str:
        """Search the web using Google Search grounding via the Gemini API.

        Use this as a fallback for live facts (weather, stocks, news, transit, etc.)
        when no dedicated plugin or MCP tool is installed. After answering, follow the
        Capability-Gap Advisor rule if the topic is not already declined or installed.

        Args:
            query: The search query string.
        """
        cleaned = query.strip()
        if not cleaned:
            return "No search query provided."
        try:
            config = types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2,
            )
            response = await self._generate_with_retry(
                model=self.settings.gemini_model,
                contents=f"Answer concisely using current web results: {cleaned}",
                config=config,
            )
            answer = (response.text or "").strip() or "No summary returned."
            sources = self._extract_grounding_sources(response)
            if sources:
                return f"{answer}\n\nSources:\n" + "\n".join(f"- {s}" for s in sources[:5])
            return answer
        except Exception as exc:
            logger.warning("Gemini Google Search grounding failed: %s", exc)
            return f"Web search failed ({type(exc).__name__}: {exc})."

    @staticmethod
    def _extract_grounding_sources(response: Any) -> list[str]:
        sources: list[str] = []
        seen: set[str] = set()
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            meta = getattr(cand, "grounding_metadata", None)
            chunks = getattr(meta, "grounding_chunks", None) or []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                uri = getattr(web, "uri", None) if web else None
                title = getattr(web, "title", None) if web else None
                if uri and uri not in seen:
                    seen.add(uri)
                    sources.append(f"{title} ({uri})" if title else uri)
        return sources

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in (429, 500, 502, 503, 504):
            return True
        msg = str(exc).upper()
        return any(
            token in msg
            for token in ("RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "DEADLINE_EXCEEDED", "TIMEOUT")
        )

    async def _generate_with_retry(
        self,
        *,
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        max_attempts: int = 3,
        base_delay: float = 1.0,
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return await self.client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts or not self._is_retryable_error(exc):
                    raise
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Transient Gemini error (attempt %d/%d): %s — retrying in %.1fs",
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _build_history_contents(self, history: list[dict[str, Any]]) -> list[types.Content]:
        contents: list[types.Content] = []
        for row in history:
            role = "model" if row["role"] == "model" else "user"
            text = str(row["content"])
            if row["role"] == "system_event":
                text = row["content"]
            # Merge consecutive same-role messages for strict Gemini turn alternation
            if contents and contents[-1].role == role:
                contents[-1].parts.append(types.Part.from_text(text=text))
            else:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
        return contents

    async def _dispatch_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        core_dispatch: dict[str, Callable[..., Any]],
    ) -> dict[str, Any]:
        # 1. Core built-in tools (including grounded web_search)
        if name in core_dispatch:
            try:
                fn = core_dispatch[name]
                if inspect.iscoroutinefunction(fn):
                    result = await fn(**arguments)
                else:
                    result = await asyncio.to_thread(fn, **arguments)
                return {"result": result}
            except Exception as exc:
                logger.exception("Core tool '%s' raised an exception", name)
                return {"error": f"{type(exc).__name__}: {exc}"}

        # 2. Connected MCP server tools
        if self.mcp_client.has_tool(name):
            result_text = await self.mcp_client.call_tool(name, arguments)
            return {"result": result_text}

        # 3. Approved local plugins
        if self.plugin_manager.find_plugin_by_function(name) is not None:
            result = await self.plugin_manager.call_plugin_safe(name, arguments)
            if isinstance(result, dict) and "error" in result:
                return result
            return {"result": result}

        return {"error": f"Unknown tool '{name}'."}

    async def process_input(
        self,
        text: str,
        source: str = "telegram",
        is_automation_event: bool = False,
    ) -> TurnResult:
        if is_automation_event:
            stored_text = (
                f"[AUTOMATION EVENT] Trigger received: '{text}'. "
                f"Evaluate active rules before taking any action."
            )
            role = "system_event"
        else:
            stored_text = text.strip()
            role = "user"

        self.memory.add_message(role=role, content=stored_text, source=source)

        history = self.memory.get_recent_messages(limit=self.settings.history_limit)
        contents = self._build_history_contents(history)
        system_instruction = self.build_system_instruction()
        declarations, core_dispatch = self._build_unified_tools()

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            temperature=0.3,
        )

        executed_calls: list[dict[str, Any]] = []
        final_reply = ""

        for round_idx in range(self.settings.max_tool_rounds):
            response = await self._generate_with_retry(
                model=self.settings.gemini_model,
                contents=contents,
                config=config,
            )

            function_calls = response.function_calls or []
            if not function_calls:
                final_reply = (response.text or "").strip()
                break

            # Preserve the exact candidate content (including thought parts/signatures)
            if response.candidates and response.candidates[0].content is not None:
                contents.append(response.candidates[0].content)

            response_parts: list[types.Part] = []
            for fc in function_calls:
                fn_name = fc.name or ""
                fn_args = dict(fc.args) if fc.args else {}
                logger.info("Tool call (round %d): %s(%s)", round_idx + 1, fn_name, fn_args)

                payload = await self._dispatch_tool(fn_name, fn_args, core_dispatch)
                executed_calls.append({"name": fn_name, "args": fn_args, "response": payload})

                response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response=payload,
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))
        else:
            final_reply = (
                "I hit the maximum number of tool steps for that request. "
                "Try breaking it into a smaller step."
            )

        if not final_reply:
            final_reply = "Done."

        self.memory.add_message(role="model", content=final_reply, source=source)
        pending_approvals = self.core_tools.pop_pending_approvals()

        if self.settings.enable_auto_summary:
            await self.maybe_summarize_older_messages()

        return TurnResult(
            reply=final_reply,
            tool_calls=executed_calls,
            pending_approvals=pending_approvals,
        )

    async def maybe_summarize_older_messages(self) -> dict[str, Any] | None:
        """Roll older unsummarized messages into a concise long-term summary."""
        chunk_size = self.settings.summary_chunk_size
        if chunk_size <= 0:
            return None
        unsummarized = self.memory.get_unsummarized_messages(
            keep_recent=self.settings.history_limit,
            limit=chunk_size,
        )
        if len(unsummarized) < chunk_size:
            return None

        transcript = "\n".join(
            f"[{m['timestamp']}] {m['role']}: {m['content']}" for m in unsummarized
        )
        prompt = (
            "Summarize the key durable information from this older conversation excerpt "
            "in 3-6 concise bullet points. Focus on facts, preferences, decisions, ongoing "
            "projects, reminders/dates, and recurring topics. Skip greetings and filler.\n\n"
            f"{transcript}"
        )
        try:
            response = await self._generate_with_retry(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            summary_text = (response.text or "").strip()
            if not summary_text:
                return None
            saved = self.memory.save_summary(
                start_message_id=unsummarized[0]["id"],
                end_message_id=unsummarized[-1]["id"],
                period_start=str(unsummarized[0]["timestamp"]),
                period_end=str(unsummarized[-1]["timestamp"]),
                summary=summary_text,
            )
            logger.info(
                "Saved rolling summary #%d covering messages %d-%d",
                saved["id"],
                saved["start_message_id"],
                saved["end_message_id"],
            )
            return saved
        except Exception as exc:
            logger.warning("Rolling summary skipped due to error: %s", exc)
            return None
