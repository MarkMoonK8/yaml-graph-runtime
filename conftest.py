"""Shared test helpers.

Engine tests (tests/) build their own small projects. Each graph keeps its own tests in
graphs/<name>/tests/, so deleting a graph folder removes its tests with it.
"""
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent
SHARED = ("ygr.yaml", "mcp", "tools", "notify", "stores", "judges")


def edit_yaml(path: Path, fn):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    fn(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


@pytest.fixture
def copy_project(tmp_path):
    """Copy the project's shared declarations plus the named graph folders into a temp folder."""
    def make(*graphs: str) -> Path:
        d = tmp_path / "project"
        d.mkdir()
        for name in SHARED:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, d / name, ignore=shutil.ignore_patterns("__pycache__"))
            elif src.exists():
                shutil.copy(src, d / name)
        for g in graphs:
            shutil.copytree(ROOT / "graphs" / g, d / "graphs" / g, ignore=shutil.ignore_patterns("__pycache__"))
        return d
    return make


# ---------------------------------------------------------------- engine test project

FILES = {
    "ygr.yaml": "models:\n  fast: {provider: mock, script: mock.yaml}\n",
    "mcp/db.yaml": {"command": sys.executable, "args": [str(ROOT / "tests" / "fake_mcp.py")], "allow": ["query", "list_tables"]},
    "tools/text.py": 'def word_count(text: str) -> int:\n    """Count words."""\n    return len(text.split())\n\n\n'
                     'def _private():\n    return 0\n',
    "notify/log.yaml": "type: log\n",
    "notify/slack.yaml": {"token": "${env.SLACK_BOT_TOKEN}", "channel": "${env.SLACK_CHANNEL}"},
    "stores/local.yaml": "type: file\npath: .ygr/store.json\n",
    "judges/verdict.yaml": {
        "instructions": "Report anything unusual.",
        "schema": {"type": "object", "required": ["alert", "items", "text"],
                   "properties": {"alert": {"type": "boolean"}, "text": {"type": "string"},
                                  "items": {"type": "array", "items": {"type": "object", "required": ["id"],
                                                                       "properties": {"id": {"type": "string"}}}}}},
        "pass": {"path": "alert", "eq": True},
        "cooldown": {"key": "items[*].id", "ttl": "1h"},
        "message": "${output.text}",
    },
    "graphs/watch/rules.md": "You watch event counts and report unusual ones.\n",
    "graphs/watch/graph.yaml": {
        "state": {"window": {"default": 10}},
        "nodes": {
            "load": {"type": "tool", "tool": "db.query", "args": {"sql": "SELECT load ${window}"}},
            "recent": {"type": "tool", "tool": "db.query", "args": {"sql": "SELECT recent ${window}"}},
            "analyze": {"type": "agent", "model": "fast", "tools": ["db.query"], "max_turns": 4,
                        "rules": ["rules.md", "Be brief."], "output": "verdict",
                        "input": "Window ${window}.\nLoad: ${load}\nRecent: ${recent}"},
            "check": {"type": "judge", "of": "analyze", "cooldown": "30m"},
            "send": {"type": "notify", "of": "check", "to": ["log"]},
        },
        "edges": [["START", ["load", "recent"]], [["load", "recent"], "analyze"], ["analyze", "check"],
                  {"from": "check", "route": [{"when": {"path": "check.passed", "eq": True}, "to": "send"},
                                              {"to": "END"}]},
                  ["send", "END"]],
    },
}


@pytest.fixture
def project(tmp_path) -> Path:
    """A small, self-contained project (fake MCP database, one graph) for engine tests."""
    d = tmp_path / "project"
    for rel, content in FILES.items():
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False))
    return d


@pytest.fixture
def script(project):
    """Write the mock model script for the watch graph's analyze node."""
    def write(turns: list, graph: str = "watch", node: str = "analyze") -> str:
        f = project / "mock.yaml"
        f.write_text(yaml.safe_dump({graph: {node: turns}}, allow_unicode=True))
        return str(f)
    return write
