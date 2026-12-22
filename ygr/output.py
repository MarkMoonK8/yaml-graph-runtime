"""The JSON answer of an agent node, checked against the node's schema."""
from __future__ import annotations

import json
from typing import Any

from .errors import AgentError
from .project import Output
from .schema import extract_json, validate


def parse_output(expected: Output, text: str) -> Any:
    try:
        output = extract_json(text)
    except json.JSONDecodeError:
        raise AgentError(f"final answer is not JSON: {text[:300]!r}") from None
    problems = validate(output, expected.schema)
    if problems:
        raise AgentError(f"final answer does not match the schema: {problems[:5]}")
    return output
