"""Edges the model decides on, and edges that are taken once per period.

    {from: judge, to: slack, when: someone should look now, once: 30m}

``when`` in words: the agent before the edge reads the condition, together with the instructions of
the skill the edge leads to, and answers which edges to take, about what, and the text to hand over.
``once``: the edge is taken once per period for the same thing (what the agent said it is about; for
other nodes, the edge itself). It counts from when the node after the edge succeeded.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from .project import Edge, Output

if TYPE_CHECKING:
    from .stores import Store

INTRO = """## Next step
Name in `next` every step below whose condition holds, following the rules above. If none holds, leave it empty: the work ends there."""


def answer(options: list[tuple[str, str, str]]) -> Output:
    """The answer of an agent with ``when`` edges. ``options``: (step, condition, instructions of its skill)."""
    text = "\n".join(f"- `{step}`: {when}" for step, when, _ in options)
    text += "".join(f"\n\n### Text for `{step}`\n{how}" for step, _, how in options if how)
    return Output("next step", {
        "type": "object", "required": ["reason", "next", "about", "text"], "additionalProperties": False,
        "properties": {
            "reason": {"type": "string", "description": "why, in one sentence; for the log"},
            "next": {"type": "array", "items": {"type": "string", "enum": [o[0] for o in options]}},
            "about": {"type": "array", "items": {"type": "string"},
                      "description": "a short id for each thing it is about, the same every time; [] if next is empty"},
            "text": {"type": "string", "description": "the finished text for the next step; empty if next is empty"},
        }}, f"{INTRO}\n{text}")


def chosen(e: Edge, result: Any) -> bool:
    return e.when is None or (isinstance(result, dict) and e.targets[0] in (result.get("output") or {}).get("next", []))


def _keys(graph: str, e: Edge, result: Any) -> list[str]:
    things = [""]
    if e.when is not None:                                     # nothing named: never held back
        things = list(dict.fromkeys((result.get("output") or {}).get("about") or []))
    return [f"once/{graph}/{e.source}/{e.targets[0]}/{t}" for t in things]


def fresh(graph: str, e: Edge, result: Any, store: "Store") -> tuple[bool, list[str]]:
    """Whether a ``once`` edge may be taken now, and the keys to remember once it has worked."""
    keys = _keys(graph, e, result)
    seen, now = store.get(keys) if keys else {}, time.time()
    new = [k for k in keys if now - seen.get(k, 0) >= e.once]
    return bool(new) or not keys, new


def remember(keys: list[str], e: Edge, store: "Store") -> None:
    if keys:
        store.put({k: time.time() for k in keys}, ttl=e.once)
