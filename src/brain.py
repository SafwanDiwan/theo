"""Gemini brain & unified tool router for Theodore (Theo)."""

from __future__ import annotations

import asyncio
import inspect
import io
import logging
import time
import wave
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
from src.web_tools import (
    DDGLiteParser as _DDGLiteParser,
    ddg_instant_answer,
    ddg_lite_search,
    fetch_public_url,
)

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
        self._beta_client: genai.Client | None = None
        self._grounding_cooldown_until: float = 0.0
        self._embed_cooldown_until: float = 0.0

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env before running Theo.")
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    @property
    def beta_client(self) -> genai.Client:
        """Gemini v1beta client used for Live API, transcribe, and TTS models."""
        if self._beta_client is None:
            if self._client is not None and not self.settings.gemini_api_key:
                return self._client
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env before running Theo.")
            self._beta_client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._beta_client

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

        for fn in [
            *self.core_tools.get_tool_functions(),
            self.web_search,
            self.fetch_url,
            self.ask_strong_model,
        ]:
            decl = types.FunctionDeclaration.from_callable(
                client=self.client, callable=fn, use_json_schema=True
            )
            declarations.append(decl)
            core_dispatch[decl.name] = fn

        # Override core search_history with hybrid FTS5 + semantic embedding search
        core_dispatch["search_history"] = self._hybrid_search_history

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

    async def ask_strong_model(self, task: str, context: str = "") -> str:
        """Delegate a complex task to a stronger reasoning/coding model when warranted.

        Choose this yourself for tricky code, plugin architecture, deep debugging, or hard
        multi-step reasoning—skip it for everyday chat, memory, rules, or simple lookups
        since stronger models have much tighter daily free-tier quotas.

        Args:
            task: Exact question, design, or coding task for the stronger model to solve.
            context: Relevant facts, code snippets, constraints, or error details.
        """
        strong_models = list(self.settings.gemini_strong_models)
        if not strong_models:
            return "No stronger models configured; handle this directly with your own best effort."

        cleaned_task = task.strip()
        if not cleaned_task:
            return "No task provided."

        prompt = cleaned_task if not context.strip() else f"{cleaned_task}\n\nContext:\n{context.strip()}"
        try:
            response, used_model = await self._generate_with_models(
                models=strong_models,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
                max_attempts_per_model=1,
                timeout_seconds=45.0,
            )
            text = (response.text or "").strip() or "(Empty response from stronger model.)"
            return f"[Generated by {used_model}]\n{text}"
        except Exception as exc:
            logger.warning("All strong models unavailable (%s)", exc)
            return (
                f"Stronger models are currently unavailable ({type(exc).__name__}: {exc}). "
                "Proceed directly with your own best effort."
            )

    def _primary_model_chain(self) -> list[str]:
        chain = [self.settings.gemini_model]
        for m in self.settings.gemini_fallback_models:
            if m and m not in chain:
                chain.append(m)
        return chain

    @staticmethod
    def _is_fallback_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in (404, 429, 500, 502, 503, 504):
            return True
        msg = str(exc).upper()
        return any(
            token in msg
            for token in ("NOT_FOUND", "404", "RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "DEADLINE_EXCEEDED")
        )

    def _build_thinking_config(self) -> types.ThinkingConfig | None:
        level = self.settings.thinking_level
        if not level or level in ("OFF", "NONE", "DEFAULT"):
            return None
        try:
            return types.ThinkingConfig(thinking_level=level)
        except Exception:
            return None

    async def _generate_with_models(
        self,
        *,
        models: list[str],
        contents: Any,
        config: types.GenerateContentConfig,
        api_client: genai.Client | None = None,
        max_attempts_per_model: int = 2,
        base_delay: float = 1.0,
        timeout_seconds: float = 25.0,
    ) -> tuple[Any, str]:
        target_client = api_client or self.client
        last_exc: Exception | None = None
        for idx, model_name in enumerate(models):
            cur_config = config
            for attempt in range(1, max_attempts_per_model + 1):
                try:
                    response = await asyncio.wait_for(
                        target_client.aio.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=cur_config,
                        ),
                        timeout=timeout_seconds,
                    )
                    if idx > 0:
                        logger.info("Fell back to model '%s'", model_name)
                    return response, model_name
                except Exception as exc:
                    last_exc = exc
                    msg_upper = str(exc).upper()
                    # Some models reject thinking_level; retry once without it on the same model
                    if (
                        cur_config.thinking_config is not None
                        and "INVALID_ARGUMENT" in msg_upper
                        and attempt == 1
                    ):
                        cur_config = cur_config.model_copy(update={"thinking_config": None})
                        continue
                    has_next_model = idx < len(models) - 1
                    is_quota_or_missing = any(
                        tok in msg_upper for tok in ("RESOURCE_EXHAUSTED", "429", "NOT_FOUND", "404")
                    ) or (getattr(exc, "code", None) in (404, 429))

                    # On quota/404/timeout when another model exists, fail over immediately
                    if has_next_model and (is_quota_or_missing or isinstance(exc, TimeoutError)):
                        logger.warning(
                            "Model '%s' unavailable (%s); trying next model '%s'",
                            model_name,
                            f"timeout" if isinstance(exc, TimeoutError) else exc,
                            models[idx + 1],
                        )
                        break

                    if attempt < max_attempts_per_model and self._is_retryable_error(exc):
                        delay = base_delay * (2 ** (attempt - 1))
                        logger.warning(
                            "Transient error on '%s' (attempt %d/%d): %s — retrying in %.1fs",
                            model_name,
                            attempt,
                            max_attempts_per_model,
                            exc,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue

                    if has_next_model and self._is_fallback_error(exc):
                        logger.warning(
                            "Model '%s' failed (%s); trying next model '%s'",
                            model_name,
                            exc,
                            models[idx + 1],
                        )
                        break

                    raise
        assert last_exc is not None
        raise last_exc

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/ogg",
    ) -> tuple[str, str]:
        """Transcribe voice-note audio bytes with automatic failover across models."""
        if not audio_bytes:
            raise ValueError("Audio payload is empty.")
        models = list(self.settings.gemini_transcribe_models) or self._primary_model_chain()
        response, used_model = await self._generate_with_models(
            models=models,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                "Transcribe the speech verbatim. Return only the spoken text with no extra commentary.",
            ],
            config=types.GenerateContentConfig(temperature=0.0),
            api_client=self.beta_client,
            max_attempts_per_model=1,
        )
        return (response.text or "").strip(), used_model

    async def synthesize_speech(
        self,
        text: str,
        voice_name: str = "Puck",
    ) -> tuple[bytes, str]:
        """Synthesize spoken WAV bytes for a short reply using Gemini TTS models."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot synthesize empty text.")
        models = list(self.settings.gemini_tts_models)
        if not models:
            raise RuntimeError("No TTS models configured (GEMINI_TTS_MODELS).")
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        )
        response, used_model = await self._generate_with_models(
            models=models,
            contents=cleaned,
            config=config,
            api_client=self.beta_client,
            max_attempts_per_model=1,
        )
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw_audio = bytes(inline.data)
                    mime = (getattr(inline, "mime_type", "") or "").lower()
                    if "wav" in mime or "ogg" in mime or "mp3" in mime:
                        return raw_audio, used_model
                    return self._pcm_to_wav(raw_audio, sample_rate=24000), used_model
        raise RuntimeError(f"TTS model '{used_model}' returned no audio data.")

    @staticmethod
    def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # 16-bit signed PCM
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()

    async def embed_text(self, text: str) -> tuple[list[float], str] | None:
        """Compute an embedding vector via free-tier Gemini embedding models."""
        cleaned = (text or "").strip()
        if not cleaned or not self.settings.gemini_embedding_models:
            return None
        now = time.monotonic()
        if now < self._embed_cooldown_until:
            return None
        for model_name in self.settings.gemini_embedding_models:
            try:
                resp = await asyncio.wait_for(
                    self.client.aio.models.embed_content(model=model_name, contents=cleaned[:4000]),
                    timeout=4.0,
                )
                embeddings = getattr(resp, "embeddings", None) or []
                if embeddings and getattr(embeddings[0], "values", None):
                    return list(embeddings[0].values), model_name
            except Exception as exc:
                msg_upper = str(exc).upper()
                if "429" in msg_upper or "RESOURCE_EXHAUSTED" in msg_upper:
                    continue
                logger.warning("Embedding error on '%s': %s", model_name, exc)
                return None
        # Cool down 10 minutes if every embedding model hit quota
        self._embed_cooldown_until = now + 600.0
        return None

    async def _index_message_embedding(self, message_id: int, content: str) -> None:
        if len(content.strip()) < 8:
            return
        res = await self.embed_text(content)
        if res is not None:
            vec, model_name = res
            await asyncio.to_thread(self.memory.save_embedding, "message", message_id, vec, model_name)

    async def _hybrid_search_history(
        self,
        query: str,
        limit: int = 15,
        days: int | None = None,
    ) -> dict[str, Any]:
        """Combine SQLite FTS5 keyword search with free Gemini semantic vector search."""
        fts_matches = await asyncio.to_thread(self.memory.search_messages, query, limit, days)
        summaries = await asyncio.to_thread(self.memory.search_summaries, query, 5)

        merged: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for row in fts_matches:
            merged.append(row)
            seen_ids.add(int(row["id"]))

        emb = await self.embed_text(query)
        if emb is not None:
            query_vec, _ = emb
            semantic_matches = await asyncio.to_thread(
                self.memory.search_semantic_messages, query_vec, min(limit, 10), 0.35, days
            )
            for row in semantic_matches:
                rid = int(row["id"])
                if rid not in seen_ids:
                    merged.append(row)
                    seen_ids.add(rid)

        return {
            "query": query,
            "message_matches": merged[: min(int(limit), 50)],
            "summary_matches": summaries,
        }

    @staticmethod
    def _ddg_lite_search(query: str, max_results: int = 8) -> list[dict[str, str]]:
        return ddg_lite_search(query, max_results=max_results)

    async def fetch_url(self, url: str) -> str:
        """Fetch and read the clean text of a public webpage, article, or API documentation URL.

        Args:
            url: Full http:// or https:// URL (local/private network addresses are blocked).
        """
        return await asyncio.to_thread(fetch_public_url, url)

    async def web_search(self, query: str) -> str:
        """Search the web for current information.

        Uses Gemini Google Search grounding when quota is available and automatically
        falls back to keyless DuckDuckGo Instant Answer + DuckDuckGo Lite/HTML search.
        Use `fetch_url` afterward to read full pages or API documentation.

        Args:
            query: The search query string.
        """
        cleaned = query.strip()
        if not cleaned:
            return "No search query provided."

        # Try Gemini Google Search grounding first unless it recently hit quota/429
        now = time.monotonic()
        if now >= self._grounding_cooldown_until:
            try:
                config = types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2,
                )
                response, _ = await self._generate_with_models(
                    models=self._primary_model_chain(),
                    contents=f"Answer concisely using current web results: {cleaned}",
                    config=config,
                    max_attempts_per_model=1,
                    timeout_seconds=12.0,
                )
                answer = (response.text or "").strip() or "No summary returned."
                sources = self._extract_grounding_sources(response)
                if sources:
                    return f"{answer}\n\nSources:\n" + "\n".join(f"- {s}" for s in sources[:5])
                return answer
            except Exception as exc:
                msg_upper = str(exc).upper()
                if "429" in msg_upper or "RESOURCE_EXHAUSTED" in msg_upper:
                    # Free-tier AI Studio keys commonly have 0/low grounding quota;
                    # cool down for 30 minutes so searches stay fast via fallback.
                    self._grounding_cooldown_until = now + 1800.0
                    logger.info(
                        "Gemini Google Search grounding quota hit (429); switching to DuckDuckGo fallback for 30m."
                    )
                else:
                    logger.warning("Gemini Google Search grounding failed (%s); falling back to DuckDuckGo.", exc)

        instant_task = asyncio.to_thread(ddg_instant_answer, cleaned)
        search_task = asyncio.to_thread(self._ddg_lite_search, cleaned, 8)
        instant: str | None = None
        results: list[dict[str, str]] = []
        try:
            instant_res, search_res = await asyncio.gather(instant_task, search_task, return_exceptions=True)
            if isinstance(instant_res, str):
                instant = instant_res
            if isinstance(search_res, list):
                results = search_res
            elif isinstance(search_res, Exception):
                logger.warning("DuckDuckGo fallback search failed: %s", search_res)
                if not instant:
                    return f"Web search unavailable ({type(search_res).__name__}: {search_res})."
        except Exception as exc:
            logger.warning("Web search fallback failed: %s", exc)
            return f"Web search unavailable ({type(exc).__name__}: {exc})."

        if not instant and not results:
            return f"No web results found for '{cleaned}'."

        lines: list[str] = []
        if instant:
            lines.append(f"Instant answer: {instant}")
        if results:
            lines.append(f"Web search results for '{cleaned}':")
            for idx, item in enumerate(results, 1):
                snippet = f" — {item['snippet']}" if item["snippet"] else ""
                lines.append(f"{idx}. {item['title']} ({item['url']}){snippet}")
        return "\n".join(lines)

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
        on_status: Callable[[str], Any] | None = None,
        media_parts: list[types.Part] | None = None,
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

        db_text = f"[Image attached] {stored_text}" if media_parts else stored_text
        user_msg_id = self.memory.add_message(role=role, content=db_text, source=source)

        history = self.memory.get_recent_messages(limit=self.settings.history_limit)
        contents = self._build_history_contents(history)
        if media_parts and contents and contents[-1].role == "user":
            contents[-1].parts.extend(media_parts)
        system_instruction = self.build_system_instruction()
        declarations, core_dispatch = self._build_unified_tools()

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            temperature=0.3,
            thinking_config=self._build_thinking_config(),
        )

        executed_calls: list[dict[str, Any]] = []
        final_reply = ""

        for round_idx in range(self.settings.max_tool_rounds):
            response, _ = await self._generate_with_models(
                models=self._primary_model_chain(),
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
                if on_status is not None:
                    res = on_status(f"using {fn_name}...")
                    if inspect.isawaitable(res):
                        await res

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

        model_msg_id = self.memory.add_message(role="model", content=final_reply, source=source)
        pending_approvals = self.core_tools.pop_pending_approvals()

        # Index message embeddings opportunistically for semantic memory recall (free 2K RPD)
        try:
            await asyncio.gather(
                self._index_message_embedding(user_msg_id, stored_text),
                self._index_message_embedding(model_msg_id, final_reply),
                return_exceptions=True,
            )
        except Exception:
            pass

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
            response, _ = await self._generate_with_models(
                models=self._primary_model_chain(),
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
