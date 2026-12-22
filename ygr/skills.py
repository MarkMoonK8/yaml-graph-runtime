"""Skills: folders under ``skills/`` that tell the model how to do something, and may also do it.

    skills/<name>/SKILL.md     frontmatter (description, run, config) + instructions for the model
    skills/<name>/*.py         optional code, named by ``run: file.py:function``

An agent reads the instructions of its ``skills:`` and of the skill nodes its ``when`` edges lead to.
A ``skill`` node runs the code: ``function(config, input)``; its return value is the node's result.
A skill that changes something outside takes ``${dry_run}`` in its config and leaves that out when it is true.
The engine knows no skill by itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import DefinitionError
from .expr import render
from .plugins import load_object

FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)(.*)\Z", re.S)
KEYS = {"name", "description", "run", "config"}


@dataclass
class Skill:
    name: str
    description: str = ""
    instructions: str = ""
    run: str | None = None         # "skills/<name>/file.py:function", relative to the project root
    config: dict = field(default_factory=dict)       # templates, e.g. ${env.X}, ${dry_run}; rendered when it runs

    def execute(self, input: Any, root: Path, dry_run: bool = False) -> Any:
        return load_object(self.run, root)(render(self.config, {"dry_run": dry_run}), input)


def load_skills(root: Path, pattern: str) -> dict[str, Skill]:
    return {d.name: _skill(root, d) for d in sorted(root.glob(pattern)) if (d / "SKILL.md").is_file()}


def _skill(root: Path, d: Path) -> Skill:
    where = f"skill '{d.name}'"
    m = FRONTMATTER.match((d / "SKILL.md").read_text(encoding="utf-8"))
    if not m:
        raise DefinitionError(f"{where}: SKILL.md must start with '---' frontmatter")
    try:
        head = yaml.safe_load(m[1]) or {}
    except yaml.YAMLError as e:
        raise DefinitionError(f"{where}: invalid frontmatter: {e}") from None
    if not isinstance(head, dict) or set(head) - KEYS:
        raise DefinitionError(f"{where}: frontmatter may have {', '.join(sorted(KEYS))}")
    if head.get("name", d.name) != d.name:
        raise DefinitionError(f"{where}: 'name' must be the folder name")
    if not isinstance(head.get("config") or {}, dict):
        raise DefinitionError(f"{where}.config: expected a mapping")
    run = head.get("run")
    if run:
        file, _, fn = str(run).partition(":")
        path = (d / file).resolve()
        if not fn or d.resolve() not in path.parents or not path.is_file():
            raise DefinitionError(f"{where}: run must be 'file.py:function' in the skill folder, got {run!r}")
        run = f"{path.relative_to(root)}:{fn}"
    return Skill(d.name, str(head.get("description", "")), m[2].strip(), run, head.get("config") or {})
