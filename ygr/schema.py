"""JSON helpers: a small JSON-Schema validator, and JSON extraction."""
from __future__ import annotations

import json
import re
from typing import Any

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


def extract_json(text: str) -> Any:
    """Parse JSON from model text, tolerating a surrounding code fence or prose."""
    t = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fenced:
        t = fenced.group(1).strip()
    try:
        return json.loads(t, strict=False)                 # line breaks inside a string are fine
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start:end + 1], strict=False)
        raise
