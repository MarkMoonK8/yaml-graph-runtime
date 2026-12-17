"""Reducers: how a write to a state channel combines with the value already there.

LangGraph declares them with ``Annotated[list, operator.add]``; here a graph declares them by
name in ``state:``. Every write in a superstep goes through its channel's reducer, in task
order, so parallel branches writing to one channel never overwrite each other unless the
channel says ``replace``.

    replace    the new value wins (default)
    append     list concatenation; a non-list write is appended as one item
    merge      shallow dict merge
    add        numeric sum
    messages   chat history: append, but a message whose ``id`` already exists replaces it
    file.py:fn custom ``fn(current, update) -> new``
"""
from __future__ import annotations

from typing import Any, Callable

from .errors import DefinitionError


def replace(current: Any, update: Any) -> Any:
    return update


def append(current: Any, update: Any) -> list:
    return list(current or []) + (list(update) if isinstance(update, (list, tuple)) else [update])


def merge(current: Any, update: Any) -> dict:
    if not isinstance(update, dict):
        raise DefinitionError(f"reducer 'merge' needs a mapping, got {type(update).__name__}")
    return {**(current or {}), **update}


def add(current: Any, update: Any) -> Any:
    return (current or 0) + (update or 0)


def messages(current: Any, update: Any) -> list:
    out = list(current or [])
    index = {m.get("id"): i for i, m in enumerate(out) if isinstance(m, dict) and m.get("id")}
    for m in update if isinstance(update, list) else [update]:
        mid = m.get("id") if isinstance(m, dict) else None
        if mid and mid in index:
            out[index[mid]] = m
        else:
            if mid:
                index[mid] = len(out)
            out.append(m)
    return out


BUILTIN: dict[str, Callable[[Any, Any], Any]] = {
    "replace": replace, "append": append, "merge": merge, "add": add, "messages": messages,
}


def resolve(name: str, load: Callable[[str], Callable]) -> Callable[[Any, Any], Any]:
    """The reducer function for a channel; ``load`` imports ``file.py:fn`` references."""
    return BUILTIN.get(name) or load(name)
