"""Paths, templates and conditions used inside definition files.

Path        ``a.b[0].c``; ``items[*].id`` projects over a list.
Template    ``${env.NAME}``, ``${env.NAME|default}``, ``${topic}``, ``${analyze.output.summary}``.
            A string that is exactly one ``${...}`` keeps the referenced value's type.
Condition   ``{path, eq|ne|in|gt|gte|lt|lte|exists}``, ``{all: [...]}``, ``{any: [...]}``, ``{not: {...}}``.
            Conditions are data, never evaluated as code.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

_TOKEN = re.compile(r"([^.\[\]]+)|\[(\*|-?\d+)\]")
_TEMPLATE = re.compile(r"\$\{([^}]+)\}")
_MISSING = object()


def get_path(data: Any, path: str, default: Any = None) -> Any:
    """Read a value by path. Returns ``default`` when any segment is missing."""
    tokens = [m.group(1) if m.group(1) is not None else f"[{m.group(2)}]" for m in _TOKEN.finditer(path)]
    out = _walk(data, tokens)
    return default if out is _MISSING else out


def _walk(cur: Any, tokens: list[str]) -> Any:
    for i, tok in enumerate(tokens):
        if tok == "[*]":
            if not isinstance(cur, list):
                return _MISSING
            rest = tokens[i + 1:]
            flat: list[Any] = []
            for v in (_walk(x, rest) for x in cur):
                if v is _MISSING:
                    continue
                if isinstance(v, list) and "[*]" in rest:
                    flat.extend(v)
                else:
                    flat.append(v)
            return flat
        if tok.startswith("["):
            idx = int(tok[1:-1])
            if not isinstance(cur, list) or not -len(cur) <= idx < len(cur):
                return _MISSING
            cur = cur[idx]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                return _MISSING
            cur = cur[tok]
    return cur


def render(value: Any, ctx: dict) -> Any:
    """Substitute ``${...}`` inside strings, recursively through dicts and lists."""
    if isinstance(value, dict):
        return {k: render(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, ctx) for v in value]
    if not isinstance(value, str) or "${" not in value:
        return value
    whole = _TEMPLATE.fullmatch(value.strip())
    if whole:
        return _lookup(whole.group(1).strip(), ctx)
    return _TEMPLATE.sub(lambda m: _to_str(_lookup(m.group(1).strip(), ctx)), value)


def _lookup(expr: str, ctx: dict) -> Any:
    expr, _, fallback = expr.partition("|")
    expr, fallback = expr.strip(), fallback.strip()
    val = os.environ.get(expr[4:]) if expr.startswith("env.") else get_path(ctx, expr)
    if val in (None, "") and fallback:
        return fallback
    return val


def _to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


_OPS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "in": lambda a, b: a in (b or []),
    "gt": lambda a, b: a is not None and a > b,
    "gte": lambda a, b: a is not None and a >= b,
    "lt": lambda a, b: a is not None and a < b,
    "lte": lambda a, b: a is not None and a <= b,
    "exists": lambda a, b: (a is not None) == bool(b),
}


def check(cond: Any, data: Any) -> bool:
    """Evaluate a structured condition against ``data``. ``None``/``True`` always pass."""
    if cond is None or cond is True:
        return True
    if cond is False:
        return False
    if not isinstance(cond, dict):
        raise ValueError(f"condition must be a mapping: {cond!r}")
    if "all" in cond:
        return all(check(c, data) for c in cond["all"])
    if "any" in cond:
        return any(check(c, data) for c in cond["any"])
    if "not" in cond:
        return not check(cond["not"], data)
    if "path" not in cond:
        raise ValueError(f"condition needs 'path': {cond!r}")
    ops = [k for k in cond if k in _OPS]
    if len(ops) != 1:
        raise ValueError(f"condition needs exactly one operator ({', '.join(_OPS)}): {cond!r}")
    return _OPS[ops[0]](get_path(data, cond["path"]), cond[ops[0]])


def validate_condition(cond: Any, where: str) -> None:
    """Raise ValueError early if a condition is malformed (used at load time)."""
    if cond is None or isinstance(cond, bool):
        return
    if not isinstance(cond, dict):
        raise ValueError(f"{where}: condition must be a mapping")
    for key in ("all", "any"):
        if key in cond:
            for i, c in enumerate(cond[key]):
                validate_condition(c, f"{where}.{key}[{i}]")
            return
    if "not" in cond:
        validate_condition(cond["not"], f"{where}.not")
        return
    if "path" not in cond or len([k for k in cond if k in _OPS]) != 1:
        raise ValueError(f"{where}: expected {{path, <one of {', '.join(_OPS)}>}}")
