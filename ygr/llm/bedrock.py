"""AWS Bedrock (Converse API). Works with any Bedrock model that supports tool use.

Config: ``id`` (model id or inference profile ARN, required), ``region``, ``profile``,
``max_tokens``, ``temperature``, ``prompt_cache`` (5m | 1h). Authentication is IAM; no API key.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from ..errors import LLMError, RetryableLLMError
from .base import (LLM, Message, Response, StopReason, Text, ToolCall, ToolResult, ToolSpec, Usage)

_RETRY_CODES = {"ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException",
                "InternalServerException", "ModelTimeoutException"}
_STOP = {"tool_use": StopReason.TOOL_USE, "max_tokens": StopReason.MAX_TOKENS,
         "guardrail_intervened": StopReason.REFUSAL, "content_filtered": StopReason.REFUSAL}


class BedrockLLM(LLM):
    provider = "bedrock"
    streams = True

    def __init__(self, config, context):
        super().__init__(config, context)
        import boto3
        from botocore.config import Config

        self.model_id = self.require("id")
        session = boto3.Session(profile_name=self.config["profile"]) if self.config.get("profile") else boto3.Session()
        self.client = session.client(
            "bedrock-runtime", region_name=self.config.get("region") or None,
            config=Config(read_timeout=self.timeout, retries={"max_attempts": 1}),
        )

    # -------- neutral -> Converse
    def _content(self, m: Message) -> list[dict]:
        native = self.native_of(m)
        if native is not None:
            return native
        out: list[dict] = []
        for b in m.blocks:
            if isinstance(b, Text):
                out.append({"text": b.text})
            elif isinstance(b, ToolCall):
                out.append({"toolUse": {"toolUseId": b.id, "name": b.name, "input": b.input}})
            elif isinstance(b, ToolResult):
                c = b.content
                if isinstance(c, list):           # json blocks must be objects
                    c = {"result": c}
                block = {"json": c} if isinstance(c, dict) else {"text": str(c)}
                out.append({"toolResult": {"toolUseId": b.call_id, "content": [block],
                                           **({"status": "error"} if b.is_error else {})}})
        return out

    def _request(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict:
        inference: dict[str, Any] = {"maxTokens": self.max_tokens}
        if "temperature" in self.config:
            inference["temperature"] = float(self.config["temperature"])
        req: dict[str, Any] = {
            "modelId": self.model_id,
            "system": [{"text": system}] + ([{"cachePoint": {"type": "default", "ttl": self.prompt_cache}}]
                                            if self.prompt_cache else []),
            "messages": [{"role": m.role, "content": self._content(m)} for m in messages],
            "inferenceConfig": inference,
        }
        if tools:
            req["toolConfig"] = {"tools": [{"toolSpec": {"name": t.name, "description": t.description,
                                                         "inputSchema": {"json": t.input_schema}}} for t in tools]}
        return req

    def _call(self, fn, req: dict):
        from botocore.exceptions import ClientError, ConnectionError as BotoConnectionError, ReadTimeoutError
        try:
            return fn(**req)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            raise (RetryableLLMError if code in _RETRY_CODES else LLMError)(f"bedrock {code}: {e}") from None
        except (ReadTimeoutError, BotoConnectionError) as e:
            raise RetryableLLMError(f"bedrock network error: {e}") from None

    def _complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        resp = self._call(self.client.converse, self._request(system, messages, tools))
        return self._response(resp["output"]["message"]["content"], resp.get("stopReason", ""), resp.get("usage", {}))

    def _stream(self, system: str, messages: list[Message], tools: list[ToolSpec],
                on_text: Callable[[str], None]) -> Response:
        from botocore.exceptions import EventStreamError
        resp = self._call(self.client.converse_stream, self._request(system, messages, tools))
        blocks: dict[int, dict] = {}
        partial: dict[int, str] = {}
        stop, usage = "", {}
        try:
            for ev in resp["stream"]:
                if "contentBlockStart" in ev:
                    start = ev["contentBlockStart"]
                    tu = start.get("start", {}).get("toolUse")
                    if tu:
                        blocks[start["contentBlockIndex"]] = {"toolUse": {"toolUseId": tu["toolUseId"],
                                                                          "name": tu["name"]}}
                elif "contentBlockDelta" in ev:
                    d, i = ev["contentBlockDelta"]["delta"], ev["contentBlockDelta"]["contentBlockIndex"]
                    if "text" in d:
                        blocks.setdefault(i, {"text": ""})["text"] += d["text"]
                        on_text(d["text"])
                    elif "toolUse" in d:
                        partial[i] = partial.get(i, "") + d["toolUse"].get("input", "")
                    elif "reasoningContent" in d:              # the model's thinking: sent back unchanged next turn
                        part, block = d["reasoningContent"], blocks.setdefault(i, {"reasoningContent": {}})["reasoningContent"]
                        if "redactedContent" in part:
                            block["redactedContent"] = block.get("redactedContent", b"") + part["redactedContent"]
                        else:
                            thought = block.setdefault("reasoningText", {"text": ""})
                            for key in ("text", "signature"):
                                if key in part:
                                    thought[key] = thought.get(key, "") + part[key]
                elif "messageStop" in ev:
                    stop = ev["messageStop"].get("stopReason", "")
                elif "metadata" in ev:
                    usage = ev["metadata"].get("usage", {})
        except EventStreamError as e:
            raise RetryableLLMError(f"bedrock stream error: {e}") from None
        for i, text in partial.items():
            blocks[i]["toolUse"]["input"] = json.loads(text) if text.strip() else {}
        return self._response([b for _, b in sorted(blocks.items())], stop, usage)

    def _response(self, raw: list[dict], stop: str, u: dict) -> Response:
        blocks: list = []
        for c in raw:
            if "text" in c:
                blocks.append(Text(c["text"]))
            elif "toolUse" in c:
                tu = c["toolUse"]
                blocks.append(ToolCall(tu["toolUseId"], tu["name"], tu.get("input") or {}))
        return Response(
            message=Message("assistant", blocks, native=raw, provider=self.provider),
            stop=_STOP.get(stop or "", StopReason.END),
            usage=Usage(u.get("inputTokens", 0), u.get("outputTokens", 0),
                        u.get("cacheReadInputTokens", 0), u.get("cacheWriteInputTokens", 0)),
        )
