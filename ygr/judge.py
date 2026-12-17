"""Output contracts and verdicts.

``parse_output``  agent node: final text -> JSON that conforms to the judge's schema.
``evaluate``      judge node: pass condition + cooldown over that output.

A judge is pure definition (judges/<name>.yaml); this module has no opinion about what a
"good" or "bad" output is.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .errors import AgentError
from .expr import check, get_path
from .project import Judge
from .schema import extract_json, validate
from .stores import Store


@dataclass
class Verdict:
    passed: bool
    reason: str
    output: Any
    keys: list[str] = field(default_factory=list)      # fresh cooldown keys, committed on delivery

    def to_dict(self) -> dict:
        return {"passed": self.passed, "reason": self.reason, "output": self.output, "keys": self.keys}


def parse_output(judge: Judge, text: str) -> Any:
    try:
        output = extract_json(text)
    except json.JSONDecodeError:
        raise AgentError(f"final answer is not JSON: {text[:300]!r}") from None
    problems = validate(output, judge.schema)
    if problems:
        raise AgentError(f"final answer does not match the '{judge.name}' schema: {problems[:5]}")
    return output


def cooldown_key(scope: str, key: str) -> str:
    return f"cooldown/{scope}/{key}"


def evaluate(judge: Judge, output: Any, store: Store | None, scope: str) -> Verdict:
    """Apply the judge. ``scope`` namespaces cooldown keys (``<graph>/<node>``)."""
    problems = validate(output, judge.schema)
    if problems:
        raise AgentError(f"output does not match the '{judge.name}' schema: {problems[:5]}")
    if not check(judge.passes, output):
        return Verdict(False, "pass condition not met", output)
    if judge.cooldown:
        raw = get_path(output, judge.cooldown.key)
        keys = [str(k) for k in (raw if isinstance(raw, list) else [raw]) if k is not None]
        if keys:
            if store is None:
                raise AgentError("judge has a cooldown but the graph has no state store")
            seen = store.get([cooldown_key(scope, k) for k in keys])      # value = last-delivered time
            now = time.time()
            fresh = [k for k in keys if now - seen.get(cooldown_key(scope, k), 0) >= judge.cooldown.ttl]
            if not fresh:
                return Verdict(False, f"cooldown: all keys seen within {judge.cooldown.ttl}s", output)
            return Verdict(True, "passed", output, fresh)
    return Verdict(True, "passed", output)
