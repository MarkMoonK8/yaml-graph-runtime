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
SHARED = ("ygr.yaml", "mcp", "skills", "stores")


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
    "skills/log/SKILL.md": "---\ndescription: Writes the text to the log.\nrun: send.py:send\nconfig: {dry_run: '${dry_run}'}\n---\nOne line of plain text.\n",
    "skills/log/send.py": "def send(config, text):\n    if config['dry_run']:\n        return {'skipped': 'dry-run', 'text': text}\n    return {'ok': True, 'text': text}\n",
    "skills/style/SKILL.md": "---\ndescription: How to write.\n---\nOnly what is urgent.\n",
    "stores/local.yaml": "type: file\npath: .ygr/store.json\n",
    "graphs/watch/rules.md": "You watch event counts and report unusual ones.\n",
    "graphs/watch/graph.yaml": {
        "state": {"window": {"default": 10}},
        "nodes": {
            "load": {"type": "tool", "tool": "db.query", "args": {"sql": "SELECT load ${window}"}},
            "recent": {"type": "tool", "tool": "db.query", "args": {"sql": "SELECT recent ${window}"}},
            "analyze": {"type": "agent", "model": "fast", "tools": ["db.query"], "max_turns": 4,
                        "rules": ["rules.md", "Be brief."], "skills": ["style"],
                        "input": "Window ${window}.\nLoad: ${load}\nRecent: ${recent}"},
            "log": {"type": "skill", "skill": "log"},
        },
        "edges": [["START", ["load", "recent"]], [["load", "recent"], "analyze"],
                  {"from": "analyze", "to": "log", "when": "counts look unusual", "once": "30m"},
                  ["log", "END"]],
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
