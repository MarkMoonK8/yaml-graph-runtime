"""Provider adapters: request/response conversion and the shared retry logic. No network."""
from pathlib import Path

import pytest

from ygr import llm
from ygr.errors import DefinitionError, LLMError, RetryableLLMError
from ygr.llm import (LLM, LLMContext, Message, Response, StopReason, Text, ToolCall, ToolResult,
                           ToolSpec, Usage)

CTX = LLMContext(base_dir=Path("."), graph="g", node="n")
TOOLS = [ToolSpec("load", "Load data.", {"type": "object"})]
HISTORY = [
    Message("user", [Text("check")]),
    Message("assistant", [ToolCall("t1", "load", {"w": 10})]),
    Message("user", [ToolResult("t1", {"x": 1}), ToolResult("t2", "boom", is_error=True)]),
]


def capture(monkeypatch, module, response):
    sent = {}

    def fake(url, body, headers, timeout):
        sent.update(url=url, body=body, headers=headers)
        return response
    monkeypatch.setattr(module, "post_json", fake)
    return sent


# ---------------------------------------------------------------- registry
def test_unknown_provider():
    with pytest.raises(DefinitionError, match="unknown LLM provider"):
        llm.create({"provider": "nope"}, CTX)


class Echo(LLM):
    provider = "echo"

    def _complete(self, system, messages, tools):
        return Response(Message("assistant", [Text(system)]), StopReason.END)


def test_custom_provider_by_reference_and_registration():
    assert llm.create({"provider": "test_llm:Echo"}, CTX).complete("hi", [], []).message.text == "hi"
    llm.register("echo", Echo)
    assert isinstance(llm.create({"provider": "echo"}, CTX), Echo)
    with pytest.raises(DefinitionError, match="not a .*LLM subclass"):
        llm.create({"provider": "pathlib:Path"}, CTX)


def test_retry_then_give_up(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    class Flaky(LLM):
        provider = "flaky"
        calls = 0

        def _complete(self, system, messages, tools):
            Flaky.calls += 1
            if Flaky.calls < 3:
                raise RetryableLLMError("429")
            return Response(Message("assistant", [Text("ok")]), StopReason.END)

    assert Flaky({"max_retries": 3}, CTX).complete("", [], []).message.text == "ok"
    Flaky.calls = -10
    with pytest.raises(LLMError, match="giving up"):
        Flaky({"max_retries": 1}, CTX).complete("", [], [])


# ---------------------------------------------------------------- anthropic
def test_anthropic_conversion(monkeypatch):
    from ygr.llm import anthropic
    sent = capture(monkeypatch, anthropic, {
        "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t9", "name": "load", "input": {}}],
        "stop_reason": "tool_use", "usage": {"input_tokens": 5, "output_tokens": 3}})
    m = llm.create({"provider": "anthropic", "id": "claude-x", "api_key": "k"}, CTX)
    r = m.complete("sys", HISTORY, TOOLS)
    b = sent["body"]
    assert sent["headers"]["x-api-key"] == "k" and b["system"] == "sys"
    assert b["tools"] == [{"name": "load", "description": "Load data.", "input_schema": {"type": "object"}}]
    assert b["messages"][1]["content"] == [{"type": "tool_use", "id": "t1", "name": "load", "input": {"w": 10}}]
    assert b["messages"][2]["content"][1] == {"type": "tool_result", "tool_use_id": "t2", "content": "boom", "is_error": True}
    assert r.stop is StopReason.TOOL_USE and r.usage == Usage(5, 3)
    assert r.message.tool_calls == [ToolCall("t9", "load", {})]
    m.complete("sys", HISTORY + [r.message], TOOLS)             # native content round-trips unchanged
    assert sent["body"]["messages"][-1]["content"][0] == {"type": "text", "text": "ok"}


def test_anthropic_needs_key():
    with pytest.raises(LLMError, match="api_key"):
        llm.create({"provider": "anthropic", "id": "x"}, CTX)


# ---------------------------------------------------------------- openai-compatible
def test_openai_compatible_conversion(monkeypatch):
    from ygr.llm import openai
    sent = capture(monkeypatch, openai, {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "load", "arguments": "{\"w\": 5}"}}]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2}})
    m = llm.create({"provider": "openai", "id": "llama", "base_url": "http://localhost:11434/v1"}, CTX)
    r = m.complete("sys", HISTORY, TOOLS)
    b = sent["body"]
    assert sent["url"] == "http://localhost:11434/v1/chat/completions" and "Authorization" not in sent["headers"]
    assert b["messages"][0] == {"role": "system", "content": "sys"}
    assert b["messages"][2]["tool_calls"][0]["function"] == {"name": "load", "arguments": "{\"w\": 10}"}
    assert b["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": "{\"x\": 1}"}
    assert b["messages"][4]["content"].startswith("[error] ")
    assert r.stop is StopReason.TOOL_USE and r.message.tool_calls == [ToolCall("c1", "load", {"w": 5})]


# ---------------------------------------------------------------- bedrock
def test_bedrock_conversion(monkeypatch):
    from ygr.llm import bedrock

    class FakeClient:
        def converse(self, **req):
            self.req = req
            return {"output": {"message": {"role": "assistant", "content": [{"text": "done"}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 11, "outputTokens": 4}}

    client = FakeClient()
    monkeypatch.setattr(bedrock.BedrockLLM, "__init__", lambda self, c, ctx: (
        LLM.__init__(self, c, ctx), setattr(self, "model_id", "m"), setattr(self, "client", client))[0])
    r = llm.create({"provider": "bedrock", "id": "m"}, CTX).complete("sys", HISTORY, TOOLS)
    req = client.req
    assert req["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"] == {"json": {"type": "object"}}
    results = req["messages"][2]["content"]
    assert results[0] == {"toolResult": {"toolUseId": "t1", "content": [{"json": {"x": 1}}]}}
    assert results[1]["toolResult"]["status"] == "error"
    assert r.message.text == "done" and r.stop is StopReason.END and r.usage == Usage(11, 4)


# ---------------------------------------------------------------- streaming
def sse(monkeypatch, module, events):
    sent = {}

    def fake(url, body, headers, timeout):
        sent.update(body=body)
        yield from events
    monkeypatch.setattr(module, "post_sse", fake)
    return sent


def test_anthropic_stream(monkeypatch):
    from ygr.llm import anthropic
    sent = sse(monkeypatch, anthropic, [
        ("message_start", {"message": {"usage": {"input_tokens": 7}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        ("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "id": "t9", "name": "load", "input": {}}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"w": '}}),
        ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": "5}"}}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}}),
    ])
    chunks = []
    r = llm.create({"provider": "anthropic", "id": "m", "api_key": "k"}, CTX).complete(
        "sys", HISTORY, TOOLS, on_text=chunks.append)
    assert sent["body"]["stream"] is True and chunks == ["Hel", "lo"]
    assert r.message.text == "Hello" and r.message.tool_calls[0].input == {"w": 5}
    assert r.stop is StopReason.TOOL_USE and (r.usage.input_tokens, r.usage.output_tokens) == (7, 3)


def test_anthropic_stream_keeps_thinking_for_the_next_turn(monkeypatch):
    from ygr.llm import anthropic
    sent = sse(monkeypatch, anthropic, [
        ("content_block_start", {"index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        ("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "id": "t9", "name": "load", "input": {}}}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}}),
    ])
    chunks = []
    m = llm.create({"provider": "anthropic", "id": "m", "api_key": "k"}, CTX)
    r = m.complete("sys", HISTORY, TOOLS, on_text=chunks.append)
    assert chunks == [] and r.message.text == ""                          # thinking is not shown as text
    m.complete("sys", HISTORY + [r.message], TOOLS, on_text=chunks.append)
    assert sent["body"]["messages"][-1]["content"] == [
        {"type": "thinking", "thinking": "hm", "signature": "sig"},
        {"type": "tool_use", "id": "t9", "name": "load", "input": {}}]


def test_openai_stream(monkeypatch):
    from ygr.llm import openai
    sse(monkeypatch, openai, [
        ("message", {"choices": [{"delta": {"content": "Hi "}}]}),
        ("message", {"choices": [{"delta": {"content": "there", "tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "load", "arguments": '{"w"'}}]}}]}),
        ("message", {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 2}"}}]},
                                  "finish_reason": "tool_calls"}]}),
        ("message", {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}),
    ])
    chunks = []
    r = llm.create({"provider": "openai", "id": "m"}, CTX).complete("sys", HISTORY, TOOLS, on_text=chunks.append)
    assert "".join(chunks) == "Hi there" and r.message.tool_calls[0].input == {"w": 2}
    assert r.stop is StopReason.TOOL_USE and r.usage.output_tokens == 2


def test_bedrock_stream(monkeypatch):
    from ygr.llm import bedrock

    class FakeClient:
        def converse_stream(self, **req):
            return {"stream": [
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok "}}},
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}},
                {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "u1", "name": "load"}}}},
                {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"w": 1}'}}}},
                {"messageStop": {"stopReason": "tool_use"}},
                {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 6}}},
            ]}
    monkeypatch.setattr(bedrock.BedrockLLM, "__init__", lambda self, c, ctx: (
        LLM.__init__(self, c, ctx), setattr(self, "model_id", "m"), setattr(self, "client", FakeClient()))[0])
    chunks = []
    r = llm.create({"provider": "bedrock", "id": "m"}, CTX).complete("sys", HISTORY, TOOLS, on_text=chunks.append)
    assert chunks == ["ok ", "done"] and r.message.text == "ok done"
    assert r.message.tool_calls[0].input == {"w": 1} and r.stop is StopReason.TOOL_USE and r.usage.total == 11
    assert r.message.native[1] == {"toolUse": {"toolUseId": "u1", "name": "load", "input": {"w": 1}}}


def test_bedrock_stream_keeps_thinking_for_the_next_turn(monkeypatch):
    from ygr.llm import bedrock
    sent = []

    def delta(i, part):
        return {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"reasoningContent": part}}}

    class FakeClient:
        def converse_stream(self, **req):
            sent.append(req)
            return {"stream": [delta(0, {"text": "h"}), delta(0, {"text": "m"}), delta(0, {"signature": "sig"}),
                               delta(1, {"signature": "only"}), delta(2, {"redactedContent": b"x"}),
                               {"messageStop": {"stopReason": "end_turn"}}]}
    monkeypatch.setattr(bedrock.BedrockLLM, "__init__", lambda self, c, ctx: (
        LLM.__init__(self, c, ctx), setattr(self, "model_id", "m"), setattr(self, "client", FakeClient()))[0])
    chunks = []
    m = llm.create({"provider": "bedrock", "id": "m"}, CTX)
    r = m.complete("sys", HISTORY, TOOLS, on_text=chunks.append)
    assert chunks == [] and r.message.text == ""                          # thinking is not shown as text
    m.complete("sys", HISTORY + [r.message], TOOLS, on_text=chunks.append)
    assert sent[1]["messages"][-1]["content"] == [
        {"reasoningContent": {"reasoningText": {"text": "hm", "signature": "sig"}}},
        {"reasoningContent": {"reasoningText": {"text": "", "signature": "only"}}},
        {"reasoningContent": {"redactedContent": b"x"}}]


def test_non_streaming_provider_delivers_text_once():
    class Plain(LLM):
        provider = "plain"

        def _complete(self, system, messages, tools):
            return Response(Message("assistant", [Text("whole")]), StopReason.END)
    chunks = []
    Plain({}, CTX).complete("s", [], [], on_text=chunks.append)
    assert chunks == ["whole"]


# ---------------------------------------------------------------- prompt cache
def test_anthropic_prompt_cache(monkeypatch):
    from ygr.llm import anthropic
    sent = capture(monkeypatch, anthropic, {"content": [], "usage": {
        "input_tokens": 5, "output_tokens": 3, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 7}})
    r = llm.create({"provider": "anthropic", "id": "c", "api_key": "k", "prompt_cache": "5m"}, CTX).complete("sys", HISTORY, [])
    assert sent["body"]["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]
    assert r.usage == Usage(5, 3, 100, 7) and (r.usage + r.usage).cache_read_tokens == 200


@pytest.mark.parametrize("cache", [None, "1h"])
def test_bedrock_prompt_cache(monkeypatch, cache):
    from ygr.llm import bedrock
    sent = {}

    class FakeClient:
        def converse(self, **req):
            sent.update(req)
            return {"output": {"message": {"content": [{"text": "x"}]}}, "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 2, "cacheReadInputTokens": 30, "cacheWriteInputTokens": 4}}

    monkeypatch.setattr(bedrock.BedrockLLM, "__init__", lambda self, c, ctx: (
        LLM.__init__(self, c, ctx), setattr(self, "model_id", "m"), setattr(self, "client", FakeClient()))[0])
    r = llm.create({"provider": "bedrock", "id": "m", "prompt_cache": cache}, CTX).complete("sys", HISTORY, [])
    assert sent["system"] == [{"text": "sys"}] + ([{"cachePoint": {"type": "default", "ttl": "1h"}}] if cache else [])
    assert r.usage == Usage(1, 2, 30, 4)


def test_prompt_cache_must_be_a_known_period():
    with pytest.raises(LLMError, match="5m or 1h"):
        llm.create({"provider": "anthropic", "id": "c", "api_key": "k", "prompt_cache": "2h"}, CTX)
