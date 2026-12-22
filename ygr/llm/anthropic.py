"""Anthropic Messages API over HTTPS (no SDK dependency).

Config: ``id`` (model, required), ``api_key`` (required), ``base_url``
(default https://api.anthropic.com), ``api_version`` (default 2023-06-01), ``max_tokens``, ``temperature``,
``prompt_cache`` (5m | 1h).
"""
from __future__ import annotations

from typing import Any, Callable

import json

from ._http import post_json, post_sse
from ..errors import RetryableLLMError
from .base import (LLM, Message, Response, StopReason, Text, ToolCall, ToolResult, ToolSpec, Usage,
                   tool_result_text)

_STOP = {"tool_use": StopReason.TOOL_USE, "max_tokens": StopReason.MAX_TOKENS, "refusal": StopReason.REFUSAL}


class AnthropicLLM(LLM):
    provider = "anthropic"
    streams = True

    def __init__(self, config, context):
        super().__init__(config, context)
        self.model = self.require("id")
        self.api_key = self.require("api_key")
        self.url = (self.config.get("base_url") or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        self.api_version = self.config.get("api_version", "2023-06-01")

    def _content(self, m: Message) -> list[dict]:
        native = self.native_of(m)
        if native is not None:
            return native
        out: list[dict] = []
        for b in m.blocks:
            if isinstance(b, Text):
                out.append({"type": "text", "text": b.text})
            elif isinstance(b, ToolCall):
                out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            elif isinstance(b, ToolResult):
                out.append({"type": "tool_result", "tool_use_id": b.call_id, "content": tool_result_text(b.content),
                            **({"is_error": True} if b.is_error else {})})
        return out

    def _body(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral", "ttl": self.prompt_cache}}] if self.prompt_cache else system,
            "messages": [{"role": m.role, "content": self._content(m)} for m in messages],
        }
        if "temperature" in self.config:
            body["temperature"] = float(self.config["temperature"])
        if tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                             for t in tools]
        return body

    @property
    def _headers(self) -> dict:
        return {"x-api-key": self.api_key, "anthropic-version": self.api_version}

    def _response(self, raw: list[dict], stop: str, usage: dict) -> Response:
        blocks: list = []
        for b in raw:
            if b.get("type") == "text":
                blocks.append(Text(b["text"]))
            elif b.get("type") == "tool_use":
                blocks.append(ToolCall(b["id"], b["name"], b.get("input") or {}))
        return Response(
            message=Message("assistant", blocks, native=raw, provider=self.provider),
            stop=_STOP.get(stop or "", StopReason.END),
            usage=Usage(usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                        usage.get("cache_read_input_tokens") or 0, usage.get("cache_creation_input_tokens") or 0),
        )

    def _complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        r = post_json(self.url, self._body(system, messages, tools), self._headers, self.timeout)
        return self._response(r.get("content", []), r.get("stop_reason", ""), r.get("usage", {}))

    def _stream(self, system: str, messages: list[Message], tools: list[ToolSpec],
                on_text: Callable[[str], None]) -> Response:
        body = {**self._body(system, messages, tools), "stream": True}
        blocks: dict[int, dict] = {}
        partial: dict[int, str] = {}
        stop, usage = "", {}
        for event, data in post_sse(self.url, body, self._headers, self.timeout):
            if event == "message_start":
                usage.update(data["message"].get("usage") or {})
            elif event == "content_block_start":
                blocks[data["index"]] = dict(data["content_block"])
            elif event == "content_block_delta":
                d, i = data["delta"], data["index"]
                if d.get("type") == "text_delta":
                    blocks[i]["text"] = blocks[i].get("text", "") + d["text"]
                    on_text(d["text"])
                elif d.get("type") in ("thinking_delta", "signature_delta"):      # sent back unchanged next turn
                    key = d["type"].removesuffix("_delta")
                    blocks[i][key] = blocks[i].get(key, "") + d.get(key, "")
                elif d.get("type") == "input_json_delta":
                    partial[i] = partial.get(i, "") + d.get("partial_json", "")
            elif event == "message_delta":
                stop = data.get("delta", {}).get("stop_reason") or stop
                usage.update(data.get("usage") or {})
            elif event == "error":
                raise RetryableLLMError(f"anthropic stream error: {data.get('error')}")
        for i, text in partial.items():
            blocks[i]["input"] = json.loads(text) if text.strip() else {}
        raw = [b for _, b in sorted(blocks.items()) if b.get("type") in ("text", "tool_use", "thinking", "redacted_thinking")]
        return self._response(raw, stop, usage)
