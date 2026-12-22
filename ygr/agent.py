"""The agent loop behind an ``agent`` node: the model calls tools until it produces a final answer.

The loop is provider-neutral (see ygr.llm) and knows nothing about what the graph does.
Optional extras, all declared on the node:

conversation   earlier turns (a ``messages`` channel) are replayed before the new input
memory         the model gets ``memory_get`` / ``memory_put`` over the long-term store,
               under a namespace (LangGraph's Store)
streaming      answer text is passed to ``on_text`` as it arrives

Engine prompt fragments are English defaults and can be overridden in ygr.yaml::

    prompts:
      output_format: "..."
      step_limit: "..."
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import AgentError, YgrError

from .llm import LLM, Message, StopReason, Text, ToolResult, ToolSpec, Usage
from .project import AgentNode
from .stores import Store
from .tools import Tool, Toolset, bound_result

log = logging.getLogger("ygr.agent")

DEFAULT_PROMPTS = {
    "output_format": ("Respond with exactly one JSON object that conforms to the JSON Schema below. "
                      "Do not add prose or code fences."),
    "step_limit": ("You have reached the tool-call limit. Do not call more tools; "
                   "produce your final answer now from what you have."),
    "correction": ("Your answer could not be used: {problem}\nAnswer again with the same content as one valid "
                   "JSON object that conforms to the JSON Schema."),
}


@dataclass
class ToolTrace:
    step: int
    tool: str
    input: dict
    ok: bool
    error: str | None = None
    truncated: bool = False


@dataclass
class AgentResult:
    text: str
    usage: Usage
    turns: int
    trace: list[ToolTrace] = field(default_factory=list)
    output: Any = None             # the parsed answer, when the node has an output schema


class MemoryTool(Tool):
    """Long-term memory: one JSON value per key, under ``memory/<namespace>/``."""

    def __init__(self, store: Store, namespace: str, write: bool):
        self.store, self.namespace, self.write = store, namespace.strip("/"), write
        self.name = "memory_put" if write else "memory_get"

    def spec(self) -> ToolSpec:
        if self.write:
            return ToolSpec("memory_put", "Remember a value under a key, across runs and threads. "
                            "Overwrites the key.",
                            {"type": "object", "required": ["key", "value"],
                             "properties": {"key": {"type": "string"}, "value": {}}})
        return ToolSpec("memory_get", "Recall values remembered earlier with memory_put. "
                        "Returns {key: value} for the keys that exist.",
                        {"type": "object", "required": ["keys"],
                         "properties": {"keys": {"type": "array", "items": {"type": "string"}}}})

    def _key(self, key: str) -> str:
        return f"memory/{self.namespace}/{key}"

    def call(self, args: dict) -> Any:
        if self.write:
            self.store.put({self._key(str(args["key"])): args.get("value")}, ttl=MEMORY_TTL)
            return {"ok": True}
        keys = [str(k) for k in args.get("keys") or []]
        found = self.store.get([self._key(k) for k in keys])
        return {k: found[self._key(k)] for k in keys if self._key(k) in found}


MEMORY_TTL = 10 * 365 * 86400


def build_system_prompt(node: AgentNode, prompts: dict | None = None) -> str:
    p = {**DEFAULT_PROMPTS, **(prompts or {})}
    parts: list[str] = []
    for rule in node.rules:
        if rule.source == "inline" or rule.source.endswith((".md", ".txt")):
            parts.append(rule.text.strip())
        else:
            ext = rule.source.rsplit(".", 1)[-1]
            parts.append(f"## Reference: {rule.source}\n```{ext}\n{rule.text.strip()}\n```")
    if node.output:
        if node.output.instructions:
            parts.append(node.output.instructions)
        parts.append(f"{p['output_format']}\n```json\n{json.dumps(node.output.schema, ensure_ascii=False, indent=1)}\n```")
    return "\n\n".join(parts)


def run_agent(node: AgentNode, llm: LLM, tools: Toolset, user_input: str, prompts: dict | None = None, *,
              history: list[dict] | None = None, memory: tuple[Store, str] | None = None,
              on_text: Callable[[str], None] | None = None,
              parse: Callable[[str], Any] | None = None) -> AgentResult:
    """``parse`` turns the final answer into the node's output; an answer it rejects is asked for once more."""
    p = {**DEFAULT_PROMPTS, **(prompts or {})}
    system = build_system_prompt(node, prompts)
    if memory is not None:
        tools = Toolset(list(tools._tools.values()) + [MemoryTool(*memory, write=False), MemoryTool(*memory, write=True)])
    specs = tools.specs()
    messages: list[Message] = [Message(m["role"], [Text(str(m.get("content", "")))]) for m in history or []
                               if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    messages.append(Message("user", [Text(user_input)]))
    usage = Usage()
    trace: list[ToolTrace] = []

    for step in range(1, node.max_turns + 1):
        resp = llm.complete(system, messages, specs, on_text=on_text)
        usage = usage + resp.usage
        messages.append(resp.message)
        if resp.stop is StopReason.REFUSAL:
            raise AgentError(f"[{node.id}] the model refused to answer")
        calls = resp.message.tool_calls
        if not calls:
            if resp.stop is StopReason.MAX_TOKENS:
                raise AgentError(f"[{node.id}] final answer was cut off by max_tokens; raise it in the model config")
            if parse is None:
                return AgentResult(resp.message.text, usage, step, trace)
            try:
                return AgentResult(resp.message.text, usage, step, trace, parse(resp.message.text))
            except AgentError as e:
                log.warning("  %s: %s; asking again", node.id, str(e)[:200])
                messages.append(Message("user", [Text(p["correction"].replace("{problem}", str(e)))]))
            resp = llm.complete(system, messages, specs, on_text=on_text)
            return AgentResult(resp.message.text, usage + resp.usage, step + 1, trace, parse(resp.message.text))

        results: list = []
        for call in calls:
            try:
                out = tools.call(call.name, call.input)
                content, truncated = bound_result(out, node.max_tool_result_chars)
                results.append(ToolResult(call.id, content))
                trace.append(ToolTrace(step, call.name, call.input, True, truncated=truncated))
                log.info("  tool %s%s", call.name, " (result truncated)" if truncated else "")
            except YgrError as e:
                results.append(ToolResult(call.id, f"{type(e).__name__}: {e}", is_error=True))
                trace.append(ToolTrace(step, call.name, call.input, False, error=str(e)))
                log.warning("  tool %s failed: %s", call.name, e)
            except Exception as e:  # a bug in a user tool must not kill the run; the model sees the error
                results.append(ToolResult(call.id, f"{type(e).__name__}: {e}", is_error=True))
                trace.append(ToolTrace(step, call.name, call.input, False, error=f"{type(e).__name__}: {e}"))
                log.warning("  tool %s raised %s: %s", call.name, type(e).__name__, e)
        if step == node.max_turns - 1:
            results.append(Text(p["step_limit"]))
        messages.append(Message("user", results))

    raise AgentError(f"[{node.id}] no final answer within max_turns={node.max_turns}")
