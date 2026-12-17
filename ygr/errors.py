"""Exception hierarchy. Every error raised by ygr derives from YgrError."""


class YgrError(Exception):
    """Base class for all ygr errors."""


class DefinitionError(YgrError):
    """A definition file is missing, malformed, or inconsistent."""


class ToolError(YgrError):
    """A tool could not be resolved, was not permitted, or failed."""


class AgentError(YgrError):
    """The agent loop did not produce a usable result."""


class LLMError(YgrError):
    """An LLM provider call failed permanently."""


class RetryableLLMError(LLMError):
    """A transient provider failure (throttling, 5xx, timeout). Retried by the base class."""


class NotifyError(YgrError):
    """A notification could not be delivered."""
