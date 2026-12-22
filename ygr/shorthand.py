"""Short ways to write a graph, rewritten into the plain form that ygr.project checks.

    params: {window: 10}                       state: {window: {default: 10}}
    errors: {clickhouse: SELECT ...}           a tool node, from 'query: <tool>.<argument>' in mcp/clickhouse.yaml
    rain:   {for_each: cities.yaml, skill: ..} runs once per entry of the list in the file, as ${item};
                                               ${rain_by_item} holds each entry with its result
    judge:  {rules: rules.md}                  an agent node: the first model of ygr.yaml, and the results
                                               of the nodes before it as input
    slack:  {skill: slack}                     a skill node

A node nothing leads to starts the graph, and a node that leads nowhere ends it, so START and END
need not be written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .errors import DefinitionError

START, END = "START", "END"
KINDS = {"rules": "agent", "skill": "skill", "tool": "tool", "graph": "graph"}


def expand(d: dict, base: Path, mcp: dict[str, dict], models: dict, where: str) -> dict:
    d = dict(d)
    state = dict(d.get("state") or {})
    state.update({k: {"default": v} for k, v in (d.pop("params", None) or {}).items()})
    params = list(state)
    if not isinstance(d.get("nodes"), dict):
        return d
    nodes, each = {}, {}
    for name, node in d["nodes"].items():
        name, w = str(name), f"{where}.nodes.{name}"
        node = _node(node, mcp, w) if isinstance(node, dict) else node
        if isinstance(node, dict) and "for_each" in node:
            entries, collected = _entries(base, node.pop("for_each"), w), f"{name}_by_item"
            state[f"{name}_list"], state[collected] = {"default": entries}, "append"
            node["update"] = {**(node.get("update") or {}), collected: {"item": "${item}", "result": "${result}"}}
            each[name] = collected
        nodes[name] = node
    edges = _edges(d.get("edges"), nodes, each, where)
    for name, node in nodes.items():
        if isinstance(node, dict) and node.get("type") == "agent":
            node.setdefault("model", next(iter(models), None))
            node.setdefault("input", _input(sources(edges, name), nodes, each, params))
    return {**d, "state": state, "nodes": nodes, "edges": edges}


def _node(node: dict, mcp: dict[str, dict], where: str) -> dict:
    node = dict(node)
    if isinstance(node.get("rules"), str):
        node["rules"] = [node["rules"]]
    if "type" in node:
        return node
    server = next((k for k in node if k in mcp), None)
    if server:
        shortcut = str(mcp[server].get("query") or "")         # e.g. run_query.query = <tool>.<argument>
        if "." not in shortcut:
            raise DefinitionError(f"{where}: mcp/{server}.yaml needs 'query: <tool>.<argument>' to be used this way")
        tool, _, arg = shortcut.partition(".")
        return {"type": "tool", "retry": 2, "tool": f"{server}.{tool}", "args": {arg: node.pop(server)},
                "records": True, **node}
    kind = next((kind for key, kind in KINDS.items() if key in node), None)
    if kind is None:
        raise DefinitionError(f"{where}: say what it does: rules, skill, tool, graph, "
                              f"an MCP server ({', '.join(mcp) or 'none declared'}), or a 'type'")
    return {"type": kind, **node}


def _edges(raw: Any, nodes: dict, each: dict, where: str) -> Any:
    if raw is not None and not isinstance(raw, list):
        return raw
    if raw is None:                                            # the nodes run in the order written
        names = list(nodes)
        raw = [[a, b] for a, b in zip(names, names[1:])]
    edges = [[e["from"], e["to"]] if isinstance(e, dict) and set(e) == {"from", "to"} else e for e in raw]
    reached = {t for e in edges for t in _ends(e)[1]}
    first = []
    for name, node in nodes.items():
        if name in each:
            if name in reached:
                raise DefinitionError(f"{where}.nodes.{name}: a 'for_each' node starts the graph; "
                                      f"after another node use an edge with 'each'")
            first.append({"from": START, "each": f"{name}_list", "as": "item", "to": name})
        elif name not in reached:
            if isinstance(node, dict) and node.get("type") == "skill" and node.get("input") is None:
                raise DefinitionError(f"{where}.nodes.{name}: no edge leads to it, so it has nothing to work on "
                                      f"(add an edge, or an 'input')")
            first.append([START, name])
    leaving = {s for e in edges for s in _ends(e)[0]}
    return first + edges + [[name, END] for name in nodes if name not in leaving]


def _ends(e: Any) -> tuple[list[str], list[str]]:
    """Where an edge comes from and may go to. Mistakes are left for the loader to explain."""
    as_list = lambda v: [str(x) for x in (v if isinstance(v, list) else [v]) if x is not None]  # noqa: E731
    if isinstance(e, list) and len(e) == 2:
        return as_list(e[0]), as_list(e[1])
    if not isinstance(e, dict):
        return [], []
    to = as_list(e.get("to")) + as_list(e.get("allowed"))
    for r in e.get("route") or []:
        to += as_list(r.get("to")) if isinstance(r, dict) else []
    return as_list(e.get("from")), to


def sources(edges: Any, node: str) -> list[str]:
    found = [s for e in (edges if isinstance(edges, list) else []) for s in _ends(e)[0] if node in _ends(e)[1]]
    return [s for s in dict.fromkeys(found) if s != START]


def _input(before: list[str], nodes: dict, each: dict, params: list[str]) -> str:
    """What an agent is given when it has no 'input': the state it starts with and what came before it."""
    parts = ["Now: ${now.iso}\n" + "".join(f"{k}: ${{{k}}}\n" for k in params)]
    for name in before:
        node = nodes.get(name)
        if isinstance(node, dict) and node.get("type") == "agent":
            parts.append(f"## {name}\n${{{name}.text}}")
        else:
            shown = each.get(name, name)
            parts.append(f"## {shown}\n```json\n${{{shown}}}\n```")
    return "\n".join(parts) if before or params else "Do the task."


def _entries(base: Path, file: Any, where: str) -> list:
    """The list in a YAML file: the file itself, or the only list in its top level."""
    path = (base / str(file)).resolve()
    if base.resolve() not in path.parents or not path.is_file():
        raise DefinitionError(f"{where}.for_each: file not found: {file}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    lists = [data] if isinstance(data, list) else [v for v in (data or {}).values() if isinstance(v, list)]
    if len(lists) != 1:
        raise DefinitionError(f"{where}.for_each: {file} must hold exactly one list")
    return lists[0]
