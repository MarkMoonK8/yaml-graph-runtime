"""MCP client (optional dependency ``mcp``).

Each call opens a session, does its work and closes it. Nothing is kept between calls,
which suits Lambda: no long-lived server to operate.

Server config (one file per server under ``mcp/``)::

    command: my-mcp-server       # stdio transport (default when 'command' is set);
                                 # 'python' runs the current interpreter, e.g. args: [-m, pkg.main]
    args: [...]
    env: {...}
    allow: [query]               # tools exposed to the model; omit to expose all
    stderr: false                # show the server's own stderr

    url: https://host/mcp        # http transport (Streamable HTTP)
    headers: {...}
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ToolError


@dataclass(frozen=True)
class McpToolInfo:
    name: str
    description: str
    input_schema: dict


def _require_mcp() -> None:
    try:
        import mcp  # noqa: F401
    except ImportError:  # pragma: no cover
        raise ToolError("MCP tools need the 'mcp' package: pip install 'yaml-graph-runtime[mcp]'") from None


def _resolve_command(cmd: str) -> str:
    """``python`` is the running interpreter. Otherwise use PATH, else the directory of the
    running interpreter (virtualenv)."""
    if cmd in ("python", "python3"):
        return sys.executable
    if shutil.which(cmd):
        return cmd
    local = Path(sys.executable).parent / cmd
    return str(local) if local.exists() else cmd


def _decode(content: Any) -> Any:
    """Turn JSON text into data; leave anything else as is."""
    if isinstance(content, dict) and list(content) == ["result"] and isinstance(content["result"], str):
        content = content["result"]          # some servers wrap JSON text as {"result": "<json>"}
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


class McpServer:
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self.transport = config.get("transport") or ("http" if "url" in config else "stdio")
        self.allow: list[str] | None = config.get("allow")
        self._tools: list[McpToolInfo] | None = None

    @asynccontextmanager
    async def _session(self):
        _require_mcp()
        from mcp import ClientSession, StdioServerParameters, stdio_client

        if self.transport == "stdio":
            env = {k: str(v) for k, v in (self.config.get("env") or {}).items() if v not in (None, "")}
            env.setdefault("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))   # same packages (Lambda)
            params = StdioServerParameters(command=_resolve_command(self.config["command"]),
                                           args=list(self.config.get("args", [])), env=env or None)
            with open(os.devnull, "w") as devnull:
                errlog = sys.stderr if self.config.get("stderr") else devnull
                async with stdio_client(params, errlog=errlog) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        yield session
        else:
            import httpx2
            from mcp.client.streamable_http import streamable_http_client

            async with httpx2.AsyncClient(headers=self.config.get("headers") or {}) as http:
                async with streamable_http_client(self.config["url"], http_client=http) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        yield session

    def tools(self) -> list[McpToolInfo]:
        """Tools the server exposes, filtered by ``allow``. Cached per instance."""
        if self._tools is None:
            async def run():
                async with self._session() as s:
                    return (await s.list_tools()).tools
            found = asyncio.run(run())
            self._tools = [McpToolInfo(t.name, t.description or t.name, t.input_schema or {"type": "object"})
                           for t in found if self.allow is None or t.name in self.allow]
        return self._tools

    def call(self, tool: str, args: dict) -> Any:
        if self.allow is not None and tool not in self.allow:
            raise ToolError(f"MCP tool '{self.name}.{tool}' is not in 'allow'")

        async def run():
            async with self._session() as s:
                return await s.call_tool(tool, args)
        res = asyncio.run(run())
        if res.structured_content is not None:
            out = _decode(res.structured_content)
        else:
            out = _decode("\n".join(getattr(c, "text", None) or json.dumps(c.model_dump(), default=str)
                                    for c in res.content))
        if res.is_error:
            raise ToolError(f"MCP tool '{self.name}.{tool}' failed: {out}")
        return out
