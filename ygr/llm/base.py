"""Provider-neutral conversation types and the LLM base class.

The runtime only speaks these types. Each provider converts them to and from its own wire
format, so adding a provider never touches the runtime.

    Message(role, blocks)          blocks: Text | ToolCall | ToolResult
    ToolSpec(name, description, input_schema)
    Response(message, stop, usage)

An assistant Message may carry ``native``: the provider's raw content. When the same
provider sees that message again it sends ``native`` back unchanged, so provider-specific
data (reasoning blocks, signatures, call ids) survives the round trip.
"""
from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Any, ClassVar, Literal, Mapping, Union

from ..errors import LLMError, RetryableLLMError

log = logging.getLogger("ygr.llm")


# ---------------------------------------------------------------- content blocks
@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: Any               # JSON-serialisable value or text
    is_error: bool = False


Block = Union[Text, ToolCall, ToolResult]


@dataclass
class Message:
    role: Literal["user", "assistant"]
    blocks: list[Block]
    native: Any = None         # provider raw content, see module docstring
    provider: str | None = None

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.blocks if isinstance(b, Text))

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [b for b in self.blocks if isinstance(b, ToolCall)]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class StopReason(str, Enum):
    END = "end"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0     # input read from the prompt cache, not counted in input_tokens
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.cache_read_tokens + other.cache_read_tokens, self.cache_write_tokens + other.cache_write_tokens)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def to_dict(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens}


@dataclass
class Response:
    message: Message
    stop: StopReason
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class LLMContext:
    """Runtime facts a provider may need beyond its own config."""
    base_dir: Path             # project root, for resolving relative paths
    graph: str                 # graph being run
    node: str = ""             # node being run
    visit: int = 1             # how many times this node has been scheduled in the thread, including now


# ---------------------------------------------------------------- base class
class LLM(ABC):
    """Base class for providers.

    Subclasses implement ``_complete``. The public ``complete`` adds retries with
    exponential backoff for ``RetryableLLMError``.

    Common config keys: ``max_tokens`` (4096), ``max_retries`` (3), ``timeout`` (300 s).
    ``prompt_cache`` (5m | 1h; bedrock and anthropic): keep the system prompt (rules, tables, skills)
    in the provider's cache for that long, renewed by every use. Worth it when a graph runs more often than that.
    """

    provider: ClassVar[str] = "base"

    def __init__(self, config: Mapping[str, Any], context: LLMContext):
        self.config = dict(config)
        self.context = context
        self.max_tokens = int(self.config.get("max_tokens", 4096))
        self.max_retries = int(self.config.get("max_retries", 3))
        self.timeout = float(self.config.get("timeout", 300))
        self.prompt_cache = self.config.get("prompt_cache")
        if self.prompt_cache not in (None, "5m", "1h"):
            raise LLMError(f"model config: prompt_cache must be 5m or 1h, got {self.prompt_cache!r}")

    def require(self, key: str) -> Any:
        value = self.config.get(key)
        if value in (None, ""):
            raise LLMError(f"model config for provider '{self.provider}' needs '{key}'")
        return value

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec],
                 on_text: Callable[[str], None] | None = None) -> Response:
        """One model turn. With ``on_text`` the answer text is streamed to it as it arrives
        (providers that cannot stream deliver it in one piece when the turn ends)."""
        attempt = 0
        while True:
            try:
                if on_text is not None and self.streams:
                    return self._stream(system, messages, tools, on_text)
                resp = self._complete(system, messages, tools)
                if on_text is not None and resp.message.text:
                    on_text(resp.message.text)
                return resp
            except RetryableLLMError as e:
                if attempt >= self.max_retries:
                    raise LLMError(f"{self.provider}: giving up after {attempt + 1} attempts: {e}") from e
                delay = min(2 ** attempt, 20) + random.uniform(0, 0.5)
                log.warning("%s: transient error (%s); retry %d/%d in %.1fs",
                            self.provider, e, attempt + 1, self.max_retries, delay)
                time.sleep(delay)
                attempt += 1

    streams: ClassVar[bool] = False

    @abstractmethod
    def _complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        """Send one request. Raise RetryableLLMError for transient failures."""

    def _stream(self, system: str, messages: list[Message], tools: list[ToolSpec],
                on_text: Callable[[str], None]) -> Response:
        """Streaming variant of ``_complete`` (set ``streams = True`` when implemented)."""
        raise NotImplementedError

    # helper for subclasses
    def native_of(self, message: Message) -> Any:
        """The provider's raw content for ``message`` if it came from this provider."""
        if message.role == "assistant" and message.native is not None and message.provider == self.provider:
            return message.native
        return None


def tool_result_text(content: Any) -> str:
    """Serialise a tool result for providers that accept only text."""
    import json

    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
