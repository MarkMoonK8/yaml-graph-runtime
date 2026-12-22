"""Writes a message to the log. ``config`` comes from SKILL.md, ``text`` from the graph."""
import sys


def write(config: dict, text: str) -> dict:
    print(text, file=sys.stderr, flush=True)       # stdout is for the run's result
    return {"ok": True, "text": text}
