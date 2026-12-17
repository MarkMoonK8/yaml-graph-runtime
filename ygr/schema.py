"""JSON helpers: a small JSON-Schema validator, schema-from-signature, and JSON extraction."""
from __future__ import annotations

import inspect
import json
import re
import types
import typing
from typing import Any, Callable

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}
_JSON_TO_PY: dict[str, Any] = {"object": dict, "array": list, "string": str, "boolean": bool,
                               "integer": int, "number": (int, float), "null": type(None)}


def validate(obj: Any, schema: dict, where: str = "$") -> list[str]:
    """Validate the common subset of JSON Schema: type, enum, required, properties, items.

    Returns a list of human-readable problems; empty means valid.
    """
    errs: list[str] = []
    typ = schema.get("type")
    if typ:
        allowed = typ if isinstance(typ, list) else [typ]
        if not any(_is_type(obj, t) for t in allowed):
            return [f"{where}: expected {typ}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{where}: must be one of {schema['enum']} (got {obj!r})")
    if isinstance(obj, dict):
        errs += [f"{where}.{k}: required" for k in schema.get("required", []) if k not in obj]
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs += validate(obj[k], sub, f"{where}.{k}")
    if isinstance(obj, list) and isinstance(schema.get("items"), dict):
        for i, x in enumerate(obj):
            errs += validate(x, schema["items"], f"{where}[{i}]")
    return errs


def _is_type(obj: Any, t: str) -> bool:
    py = _JSON_TO_PY.get(t)
    if py is None:
        return True
    if t in ("integer", "number") and isinstance(obj, bool):
        return False
    return isinstance(obj, py)


def _annotation_schema(ann: Any) -> dict:
    origin = typing.get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return _annotation_schema(args[0]) if len(args) == 1 else {}
    if origin is typing.Literal:
        return {"enum": list(typing.get_args(ann))}
    if origin in (list, tuple, set):
        args = typing.get_args(ann)
        return {"type": "array", **({"items": _annotation_schema(args[0])} if args else {})}
    if origin is dict:
        return {"type": "object"}
    return {"type": _PY_TO_JSON[ann]} if ann in _PY_TO_JSON else {}


def function_schema(fn: Callable) -> tuple[str, dict]:
    """Derive (description, input JSON Schema) from a function's signature and docstring.

    Parameters without a default are required. ``*args``/``**kwargs`` are ignored.
    """
    hints = typing.get_type_hints(fn)
    props: dict[str, dict] = {}
    required: list[str] = []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        props[name] = _annotation_schema(hints.get(name, Any))
        if p.default is p.empty:
            required.append(name)
    return inspect.getdoc(fn) or fn.__name__, {"type": "object", "properties": props, "required": required}


def extract_json(text: str) -> Any:
    """Parse JSON from model text, tolerating a surrounding code fence or prose."""
    t = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fenced:
        t = fenced.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start:end + 1])
        raise
