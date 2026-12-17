"""Scripted provider for offline runs and tests. Tools are still executed for real.

Config: ``script`` — YAML file (relative to the project root): graph -> agent node -> turns::

    my-graph:
      analyze:
        - tool_use: {name: db__query, input: {sql: "SELECT 1"}}
        - text: {ok: true}            # a mapping/list is sent as JSON text

For a node that runs more than once (a loop), give one list of turns per visit; the last
list is reused for any further visits::

    my-graph:
      draft:
        - [{text: "first draft"}]
        - [{text: "second draft"}]
"""
from __future__ import annotations

import json

import yaml

from ..errors import LLMError
from .base import LLM, Message, Response, StopReason, Text, ToolCall, ToolSpec


class MockLLM(LLM):
    provider = "mock"
    streams = True

    def __init__(self, config, context):
        super().__init__(config, context)
        path = context.base_dir / self.require("script")
        script = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        turns = list((script.get(context.graph) or {}).get(context.node, []))
        if turns and all(isinstance(t, list) for t in turns):        # one list per visit
            turns = turns[min(context.visit, len(turns)) - 1]
        self.turns = turns
        self.calls: list[dict] = []   # what the runtime sent, for assertions

    def _complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        self.calls.append({"system": system, "messages": list(messages), "tools": list(tools)})
        n = len(self.calls)
        if n > len(self.turns):
            raise LLMError(f"mock script for {self.context.graph}.{self.context.node} has only {len(self.turns)} turn(s)")
        turn = self.turns[n - 1]
        if "tool_use" in turn:
            tu = turn["tool_use"]
            msg = Message("assistant", [ToolCall(f"mock-{n}", tu["name"], tu.get("input") or {})], provider=self.provider)
            return Response(msg, StopReason.TOOL_USE)
        text = turn["text"] if isinstance(turn["text"], str) else json.dumps(turn["text"], ensure_ascii=False)
        return Response(Message("assistant", [Text(text)], provider=self.provider), StopReason.END)

    def _stream(self, system, messages, tools, on_text):
        resp = self._complete(system, messages, tools)
        text = resp.message.text
        for i in range(0, len(text), 24):            # deliver the answer in small pieces
            on_text(text[i:i + 24])
        return resp
