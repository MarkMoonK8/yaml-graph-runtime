"""OpenAI Chat Completions and compatible servers (Ollama, vLLM, LiteLLM, ...).

Config: ``id`` (model, required), ``api_key`` (optional for local servers),
``base_url`` (default https://api.openai.com/v1), ``max_tokens``, ``temperature``,
``max_tokens_param`` (``max_completion_tokens`` by default; some compatible servers
still expect ``max_tokens``).
"""
from __future__ import annotations

import json
from typing import Any, Callable

from ._http import post_json, post_sse
from .base import (LLM, Message, Response, StopReason, Text, ToolCall, ToolResult, ToolSpec, Usage,
                   tool_result_text)


class OpenAILLM(LLM):
    provider = "openai"
    streams = True

    def __init__(self, config, context):
        super().__init__(config, context)
        self.model = self.require("id")
        self.api_key = self.config.get("api_key")
        self.url = (self.config.get("base_url") or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.token_param = self.config.get("max_tokens_param", "max_completion_tokens")

    def _messages(self, system: str, messages: list[Message]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            native = self.native_of(m)
            if native is not None:
                out.append(native)
                continue
            if m.role == "assistant":
                calls = [{"id": c.id, "type": "function",
                          "function": {"name": c.name, "arguments": json.dumps(c.input, ensure_ascii=False)}}
                         for c in m.tool_calls]
                out.append({"role": "assistant", "content": m.text or None, **({"tool_calls": calls} if calls else {})})
                continue
            # user turn: tool results become separate "tool" messages, text stays a user message
            texts = []
            for b in m.blocks:
                if isinstance(b, ToolResult):
                    prefix = "[error] " if b.is_error else ""
                    out.append({"role": "tool", "tool_call_id": b.call_id, "content": prefix + tool_result_text(b.content)})
                elif isinstance(b, Text):
                    texts.append(b.text)
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        return out

    def _body(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": self._messages(system, messages),
                                self.token_param: self.max_tokens}
        if "temperature" in self.config:
            body["temperature"] = float(self.config["temperature"])
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.input_schema}} for t in tools]
        return body

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _response(self, msg: dict, finish: str | None, u: dict) -> Response:
        blocks: list = [Text(msg["content"])] if msg.get("content") else []
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed_arguments": tc["function"].get("arguments")}
            blocks.append(ToolCall(tc["id"], tc["function"]["name"], args))
        native = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
        stop = (StopReason.TOOL_USE if msg.get("tool_calls") else
                StopReason.MAX_TOKENS if finish == "length" else
                StopReason.REFUSAL if finish == "content_filter" else StopReason.END)
        return Response(
            message=Message("assistant", blocks, native=native, provider=self.provider),
            stop=stop,
            usage=Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)),
        )

    def _complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        r = post_json(self.url, self._body(system, messages, tools), self._headers, self.timeout)
        choice = r["choices"][0]
        return self._response(choice["message"], choice.get("finish_reason"), r.get("usage", {}))

    def _stream(self, system: str, messages: list[Message], tools: list[ToolSpec],
                on_text: Callable[[str], None]) -> Response:
        body = {**self._body(system, messages, tools), "stream": True, "stream_options": {"include_usage": True}}
        text, calls, finish, usage = "", {}, None, {}
        for _, chunk in post_sse(self.url, body, self._headers, self.timeout):
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                d = choice.get("delta") or {}
                if d.get("content"):
                    text += d["content"]
                    on_text(d["content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                              "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["function"]["name"] += f.get("name") or ""
                    c["function"]["arguments"] += f.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
        msg: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            msg["tool_calls"] = [c for _, c in sorted(calls.items())]
        return self._response(msg, finish, usage)
