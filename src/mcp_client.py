"""MCP (Model Context Protocol) client manager for Theodore (Theo).

Connects to enabled servers defined in `mcp_config.json` over stdio, SSE,
or Streamable HTTP, discovers tools, bridges their JSON Schemas to Gemini
FunctionDeclarations, and routes calls with full per-server fault tolerance.
"""

from __future__ import annotations

import json
import logging
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types

logger = logging.getLogger(__name__)

_INVALID_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_.-]")


@dataclass
class MCPToolBinding:
    namespaced_name: str
    server_name: str
    tool_name: str
    description: str
    input_schema: dict[str, Any]
    declaration: types.FunctionDeclaration


def sanitize_identifier(value: str) -> str:
    cleaned = _INVALID_NAME_CHARS.sub("_", value.strip())
    return cleaned.strip("_") or "tool"


def make_namespaced_tool_name(server_name: str, tool_name: str) -> str:
    name = f"mcp__{sanitize_identifier(server_name)}__{sanitize_identifier(tool_name)}"
    if len(name) <= 64:
        return name
    # Preserve suffix uniqueness while respecting Gemini's 64-char limit
    return name[:64]


def _normalize_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict) or not schema:
        return {"type": "object", "properties": {}}
    normalized = dict(schema)
    normalized.setdefault("type", "object")
    if normalized.get("type") == "object" and "properties" not in normalized:
        normalized["properties"] = {}
    return normalized


def build_function_declaration(
    namespaced_name: str,
    description: str,
    input_schema: dict[str, Any],
) -> types.FunctionDeclaration:
    clean_schema = _normalize_schema(input_schema)
    clean_desc = (description or f"MCP tool {namespaced_name}").strip()
    return types.FunctionDeclaration(
        name=namespaced_name,
        description=clean_desc,
        parameters_json_schema=clean_schema,
    )


class MCPClientManager:
    """Manages connections and tool routing across configured MCP servers."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = Path(config_path)
        self._exit_stack: AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self._tools: dict[str, MCPToolBinding] = {}
        self._server_errors: dict[str, str] = {}

    def _load_config(self) -> dict[str, dict[str, Any]]:
        if not self.config_path.exists():
            logger.info("MCP config not found at %s; skipping MCP connections.", self.config_path)
            return {}
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", self.config_path, exc)
            return {}
        servers = raw.get("mcpServers", {})
        return servers if isinstance(servers, dict) else {}

    async def connect_all(self) -> dict[str, Any]:
        """Close existing sessions and connect to all enabled MCP servers."""
        await self.close()

        servers = self._load_config()
        if not servers:
            return {"connected": [], "errors": {}, "tools": 0}

        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()

        connected: list[str] = []
        for server_name, cfg in servers.items():
            if not isinstance(cfg, dict) or not cfg.get("enabled", False):
                continue
            try:
                await self._connect_server(server_name, cfg)
                connected.append(server_name)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                self._server_errors[server_name] = msg
                logger.warning("MCP server '%s' failed to connect: %s", server_name, msg)

        return {
            "connected": connected,
            "errors": dict(self._server_errors),
            "tools": len(self._tools),
        }

    async def _connect_server(self, server_name: str, cfg: dict[str, Any]) -> None:
        from mcp import ClientSession

        assert self._exit_stack is not None
        transport = str(cfg.get("transport", "stdio")).strip().lower()

        # Isolate each server inside its own sub-stack so one failure doesn't tear down others
        sub_stack = AsyncExitStack()
        await sub_stack.__aenter__()
        try:
            if transport == "stdio":
                from mcp import StdioServerParameters
                from mcp.client.stdio import stdio_client

                command = cfg.get("command")
                if not command:
                    raise ValueError("stdio transport requires 'command'")
                params = StdioServerParameters(
                    command=str(command),
                    args=[str(a) for a in cfg.get("args", [])],
                    env=cfg.get("env"),
                )
                read, write = await sub_stack.enter_async_context(stdio_client(params))
                session = await sub_stack.enter_async_context(ClientSession(read, write))

            elif transport == "sse":
                from mcp.client.sse import sse_client

                url = cfg.get("url")
                if not url:
                    raise ValueError("sse transport requires 'url'")
                read, write = await sub_stack.enter_async_context(
                    sse_client(url=str(url), headers=cfg.get("headers"))
                )
                session = await sub_stack.enter_async_context(ClientSession(read, write))

            elif transport in ("http", "streamable_http", "streamable-http"):
                url = cfg.get("url")
                if not url:
                    raise ValueError("http transport requires 'url'")
                headers = cfg.get("headers")
                try:
                    # mcp 2.x API
                    from mcp.client.streamable_http import streamable_http_client

                    http_client = None
                    if headers:
                        import httpx2

                        http_client = await sub_stack.enter_async_context(
                            httpx2.AsyncClient(headers=headers)
                        )
                    streams = await sub_stack.enter_async_context(
                        streamable_http_client(url=str(url), http_client=http_client)
                    )
                except ImportError:
                    # mcp 1.x fallback
                    from mcp.client.streamable_http import streamablehttp_client

                    streams = await sub_stack.enter_async_context(
                        streamablehttp_client(url=str(url), headers=headers)
                    )
                read, write = streams[0], streams[1]
                session = await sub_stack.enter_async_context(ClientSession(read, write))

            else:
                raise ValueError(f"Unsupported MCP transport: {transport!r}")

            await session.initialize()
            listed = await session.list_tools()

            self._sessions[server_name] = session
            self._exit_stack.push_async_callback(sub_stack.aclose)

            tool_count = 0
            for tool in listed.tools:
                namespaced = make_namespaced_tool_name(server_name, tool.name)
                if namespaced in self._tools:
                    # Handle rare truncation collision
                    suffix = f"_{tool_count}"
                    namespaced = namespaced[: 64 - len(suffix)] + suffix
                raw_schema = getattr(tool, "input_schema", None)
                if raw_schema is None:
                    raw_schema = getattr(tool, "inputSchema", None)
                input_schema = _normalize_schema(raw_schema)
                description = f"[MCP:{server_name}] {tool.description or tool.name}"
                decl = build_function_declaration(namespaced, description, input_schema)
                self._tools[namespaced] = MCPToolBinding(
                    namespaced_name=namespaced,
                    server_name=server_name,
                    tool_name=tool.name,
                    description=description,
                    input_schema=input_schema,
                    declaration=decl,
                )
                tool_count += 1

            logger.info("Connected MCP server '%s' (%d tool(s))", server_name, tool_count)
        except Exception:
            await sub_stack.aclose()
            raise

    async def reload(self) -> dict[str, Any]:
        return await self.connect_all()

    async def close(self) -> None:
        self._sessions.clear()
        self._tools.clear()
        self._server_errors.clear()
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                logger.warning("Error closing MCP exit stack: %s", exc)
            finally:
                self._exit_stack = None

    def has_tool(self, namespaced_name: str) -> bool:
        return namespaced_name in self._tools

    def get_function_declarations(self) -> list[types.FunctionDeclaration]:
        return [binding.declaration for binding in self._tools.values()]

    def list_status(self) -> dict[str, Any]:
        return {
            "connected_servers": sorted(self._sessions.keys()),
            "server_errors": dict(self._server_errors),
            "tools": [
                {
                    "name": b.namespaced_name,
                    "server": b.server_name,
                    "tool": b.tool_name,
                }
                for b in sorted(self._tools.values(), key=lambda x: x.namespaced_name)
            ],
        }

    async def call_tool(self, namespaced_name: str, arguments: dict[str, Any]) -> str:
        binding = self._tools.get(namespaced_name)
        if binding is None:
            return f"Error: unknown MCP tool '{namespaced_name}'."
        session = self._sessions.get(binding.server_name)
        if session is None:
            return f"Error: MCP server '{binding.server_name}' is not connected."
        try:
            result = await session.call_tool(binding.tool_name, arguments or {})
        except Exception as exc:
            logger.exception("MCP tool call failed: %s", namespaced_name)
            return f"Error calling MCP tool '{namespaced_name}': {type(exc).__name__}: {exc}"

        parts: list[str] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(str(text))
            else:
                parts.append(str(item))

        is_error = getattr(result, "is_error", None)
        if is_error is None:
            is_error = getattr(result, "isError", False)
        if is_error:
            return "MCP tool error: " + ("\n".join(parts) or "unknown error")
        return "\n".join(parts) if parts else "OK (empty MCP response)"
