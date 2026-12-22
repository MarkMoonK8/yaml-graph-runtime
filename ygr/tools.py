"""Tools the model can call.

They live on MCP servers and are exposed to the model as ``<server>__<tool>``.

An agent node only ever sees a ``Toolset`` built from its own ``tools:`` list. Anything else the
model asks for is refused at call time, regardless of what the prompt says.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from .errors import ToolError
from .llm import ToolSpec
from .mcp_client import McpServer


class Tool(ABC):
    name: str

    @abstractmethod
    def spec(self) -> ToolSpec: ...

    @abstractmethod
    def call(self, args: dict) -> Any: ...


class McpTool(Tool):
    def __init__(self, server: McpServer, tool: str):
        self.server = server
        self.tool = tool
        self.name = f"{server.name}__{tool}"

    def spec(self) -> ToolSpec:
        info = next((t for t in self.server.tools() if t.name == self.tool), None)
        if info is None:
            raise ToolError(f"MCP server '{self.server.name}' has no tool '{self.tool}' (or it is not in 'allow')")
        return ToolSpec(self.name, info.description[:1000], info.input_schema)

    def call(self, args: dict) -> Any:
        return self.server.call(self.tool, args)


class Toolset:
    """The tools one agent node may use. Calls to anything else are refused."""

    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def call(self, name: str, args: dict | None) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"tool '{name}' is not permitted for this node")
        return tool.call(args or {})


def bound_result(result: Any, limit: int) -> tuple[Any, bool]:
    """Cap a tool result before it goes back to the model. Returns (content, truncated)."""
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return result, False
    return text[:limit] + f"\n...[truncated: first {limit} of {len(text)} chars]", True
