"""LLM providers behind one interface.

Built-in providers are imported lazily, so a project that only uses ``openai`` never imports
boto3. A custom provider is any ``LLM`` subclass, referenced from ygr.yaml as
``provider: "my_package.my_module:MyLLM"`` / ``"llm/mine.py:MyLLM"`` or registered with ``register()``.
"""
from __future__ import annotations

from typing import Any, Mapping

from ..errors import LLMError
from ..plugins import Registry
from .base import (LLM, Block, LLMContext, Message, Response, StopReason, Text, ToolCall, ToolResult,
                   ToolSpec, Usage)

__all__ = ["LLM", "LLMContext", "Message", "Text", "ToolCall", "ToolResult", "ToolSpec", "Response",
           "StopReason", "Usage", "Block", "PROVIDERS", "create", "register", "providers"]

PROVIDERS: Registry[LLM] = Registry("LLM provider", LLM, {
    "bedrock": "ygr.llm.bedrock:BedrockLLM",
    "anthropic": "ygr.llm.anthropic:AnthropicLLM",
    "openai": "ygr.llm.openai:OpenAILLM",
    "mock": "ygr.llm.mock:MockLLM",
})


def register(name: str, provider: type[LLM] | str) -> None:
    """Register a provider class (or a lazy ``"module:Class"`` reference) under ``name``."""
    PROVIDERS.register(name, provider)


def providers() -> list[str]:
    return PROVIDERS.names()


def create(config: Mapping[str, Any], context: LLMContext) -> LLM:
    """Instantiate the provider named by ``config['provider']``."""
    name = config.get("provider")
    if not name:
        raise LLMError("model config needs 'provider'")
    return PROVIDERS.resolve(str(name), context.base_dir)(config, context)
