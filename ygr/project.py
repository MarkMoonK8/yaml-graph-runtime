"""Definition loading and validation.

Layout (every location is configurable in ygr.yaml; these are the defaults)::

    ygr.yaml                  index: models, prompts, the default store, and where declarations live
    mcp/<name>.yaml           one MCP server per file
    skills/<name>/SKILL.md    one skill per folder: instructions for the model, and code to run (ygr.skills)
    stores/<name>.yaml        one store per file (file, s3, dynamodb...); ygr.yaml 'store' picks the default
    graphs/<name>/graph.yaml  one graph per folder, with its own files (or graphs/<name>.yaml)

A graph is LangGraph's model written as data (ygr.shorthand has short ways to write it):

    state        channels with reducers (StateGraph state schema + Annotated reducers);
                 ``{file: x.yaml}`` loads a channel's default from a file in the graph folder
    nodes        agent | tool | skill | interrupt | approve | graph
    edges        [a, b]                      add_edge (always taken; several = parallel)
                 [[a, b], c]                 add_edge([a, b], c): c waits for both
                 {from, route: [...]}        add_conditional_edges (first matching branch)
                 {from, each, to}            Send: run ``to`` once per item, in parallel
                 {from, goto, allowed}       Command(goto=...): the next node is read from state
                 {from, to, when, once}      when: a condition in words, decided by the agent before it;
                                             once: at most once per period for the same thing (ygr.choice)
    START / END, recursion_limit, interrupt_before / interrupt_after, checkpointer, store

Everything is checked at load time, so a broken definition fails before any model call.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import DefinitionError
from .expr import render, validate_condition
from .shorthand import expand
from .skills import Skill, load_skills

RULE_FILE = re.compile(r"^[\w./-]+\.(md|txt|ya?ml|json|csv|tsv)$")
NODE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
START, END = "START", "END"
RESERVED = {START, END, "thread", "now", "item", "result"}
NODE_TYPES = ("agent", "tool", "skill", "interrupt", "approve", "graph")
NODE_KEYS = {
    "agent": {"model", "tools", "rules", "skills", "input", "output", "conversation", "memory", "max_turns",
              "max_tool_result_chars"},
    "tool": {"tool", "args", "records"},
    "skill": {"skill", "input"},
    "interrupt": {"ask", "message", "schema"},
    "approve": {"ask", "message"},
    "graph": {"graph", "input"},
}
GRAPH_KEYS = {"schedule", "params", "state", "nodes", "edges", "store", "checkpointer", "max_concurrency",
              "recursion_limit", "ttl", "interrupt_before", "interrupt_after"}
REDUCERS = ("replace", "append", "merge", "add", "messages")
APPROVE_SCHEMA = {"type": "object", "required": ["approved"],
                  "properties": {"approved": {"type": "boolean"}, "note": {"type": ["string", "null"]}}}

DEFAULT_LOCATIONS = {
    "mcp": "mcp/*.yaml",
    "skills": "skills/*",
    "stores": "stores/*.yaml",
    "graphs": "graphs/*",
}


# ---------------------------------------------------------------- model
@dataclass(frozen=True)
class ToolRef:
    """A tool on an MCP server. ``name`` is what a model sees."""
    name: str
    server: str
    tool: str


@dataclass
class Output:
    """The JSON answer an agent must give."""
    name: str
    schema: dict
    instructions: str = ""


@dataclass
class Rule:
    source: str                    # file name, or "inline"
    text: str


@dataclass
class Channel:
    """A state key. ``reducer`` decides how a write combines with the current value."""
    name: str
    reducer: str = "replace"       # replace | append | merge | add | messages
    default: Any = None


@dataclass
class RetryPolicy:
    attempts: int = 3
    backoff: float = 1.0           # seconds, doubled per attempt
    max_backoff: float = 30.0


@dataclass
class Node:
    id: str
    type: str
    update: dict = field(default_factory=dict)    # channel -> template over {state, result, item}
    retry: RetryPolicy | None = None
    cache: int | None = None                      # seconds a result is reused for the same input


@dataclass
class AgentNode(Node):
    model: str = ""
    tools: list[ToolRef] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    input: str = "Do the task."
    output: Output | None = None   # schema + instructions the final answer must follow
    conversation: str | None = None  # channel holding the chat history (reducer: messages)
    memory: str | None = None      # namespace template: the model gets memory_get / memory_put
    max_turns: int = 8             # model turns in the tool loop
    max_tool_result_chars: int = 20000


@dataclass
class ToolNode(Node):
    tool: ToolRef | None = None
    args: dict = field(default_factory=dict)      # templates
    records: bool = False                         # turn {columns, rows} into a list of {column: value}


@dataclass
class SkillNode(Node):
    """Runs a skill's code with an input."""
    skill: str = ""
    input: Any = None              # template: a text or named values; None = the text of the node(s) before it


@dataclass
class InterruptNode(Node):
    ask: str = ""                  # template shown to the person
    schema: dict | None = None     # shape of the resume value


@dataclass
class GraphNode(Node):
    graph: str = ""
    input: dict = field(default_factory=dict)     # child state, templates over the parent state


@dataclass(frozen=True)
class Route:
    when: Any
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Edge:
    kind: str                      # "static" | "route" | "send" | "goto" | "when"
    sources: tuple[str, ...]       # more than one only for a join (static)
    targets: tuple[str, ...] = ()  # static: one; send: one
    routes: tuple[Route, ...] = ()
    each: str | None = None        # send: path to a list in the state
    alias: str = "item"            # send: name of the item in templates
    goto: str | None = None        # goto: path whose value names the next node(s)
    allowed: tuple[str, ...] = ()  # goto: the nodes it may name
    when: str | None = None        # when: the condition in words; None = always
    once: int | None = None        # when: seconds before it is taken again for the same thing

    @property
    def source(self) -> str:
        return self.sources[0]

    def possible_targets(self) -> set[str]:
        if self.kind == "route":
            return {t for r in self.routes for t in r.targets}
        if self.kind == "goto":
            return set(self.allowed)
        return set(self.targets)


@dataclass
class Graph:
    name: str
    dir: Path
    channels: dict[str, Channel]
    nodes: dict[str, Node]
    edges: list[Edge]
    checkpointer: str | None = None
    store: str | None = None
    recursion_limit: int = 25      # supersteps per invocation
    max_concurrency: int = 8
    interrupt_before: tuple[str, ...] = ()
    interrupt_after: tuple[str, ...] = ()
    ttl: int = 30 * 86400          # how long checkpoints are kept
    schedule: str | None = None

    def out_edges(self, node: str) -> list[Edge]:
        return [e for e in self.edges if node in e.sources]

    def mermaid(self) -> str:
        lines = ["flowchart TD"]
        for e in self.edges:
            if e.kind == "static":
                for s in e.sources:
                    lines.append(f"  {s} --> {e.targets[0]}" if len(e.sources) == 1
                                 else f"  {s} -.->|join| {e.targets[0]}")
            elif e.kind == "route":
                for r in e.routes:
                    label = f"|{_cond_label(r.when)}|" if r.when is not None else "|else|"
                    lines += [f"  {e.source} -->{label} {t}" for t in r.targets]
            elif e.kind == "send":
                lines.append(f"  {e.source} ==>|each {e.each}| {e.targets[0]}")
            elif e.kind == "when":
                label = (e.when or "always").replace("|", "/").replace('"', "'")
                lines.append(f'  {e.source} -->|"{label}"| {e.targets[0]}')
            else:
                lines += [f"  {e.source} -.->|goto {e.goto}| {t}" for t in e.allowed]
        return "\n".join(lines)


@dataclass
class Project:
    root: Path
    config: dict
    models: dict[str, dict]
    mcp: dict[str, dict]
    skills: dict[str, Skill]
    stores: dict[str, dict]
    graphs: dict[str, Graph] = field(default_factory=dict)
    default_store: str | None = None   # ygr.yaml 'store': used by graphs that need one and name none

    def model_config(self, alias: str) -> dict:
        if alias not in self.models:
            raise DefinitionError(f"unknown model alias '{alias}' (defined: {', '.join(self.models) or 'none'})")
        return render(self.models[alias], {})

    @property
    def prompts(self) -> dict:
        return self.config.get("prompts") or {}


def _cond_label(cond: Any) -> str:
    if isinstance(cond, dict) and "path" in cond:
        op = next((k for k in cond if k != "path"), "")
        return f"{cond['path']} {op} {cond.get(op)}".replace("|", "/").replace('"', "'")
    return "when"


# ---------------------------------------------------------------- helpers
def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise DefinitionError(f"file not found: {path}") from None
    except yaml.YAMLError as e:
        raise DefinitionError(f"invalid YAML in {path}: {e}") from None
    if not isinstance(data, dict):
        raise DefinitionError(f"{path}: top level must be a mapping")
    return data


def parse_duration(value: Any) -> int:
    """``30m``, ``2h``, ``7d``, ``90s`` or a number of seconds -> seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    m = re.fullmatch(r"\s*(\d+)\s*([smhd]?)\s*", str(value))
    if not m:
        raise DefinitionError(f"invalid duration {value!r} (examples: 90s, 30m, 2h, 7d)")
    return int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def _inside(root: Path, base: Path, rel: str, where: str) -> Path:
    path = (base / rel).resolve()
    if root not in path.parents:
        raise DefinitionError(f"{where}: path leaves the project: {rel}")
    return path


def _data_file(path: Path, where: str) -> Any:
    """A data file's content: YAML/JSON parsed, anything else as text."""
    if not path.is_file():
        raise DefinitionError(f"{where}: file not found: {path.name}")
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml", ".json"):
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise DefinitionError(f"{where}: {path.name}: {e}") from None
    return text


def _globs(spec: Any) -> list[str]:
    return [spec] if isinstance(spec, str) else list(spec or [])


def _files(root: Path, spec: Any, suffixes: tuple[str, ...]) -> list[Path]:
    return [f for pat in _globs(spec) for f in sorted(root.glob(pat)) if f.is_file() and f.suffix in suffixes]


def _declarations(root: Path, spec: Any, kind: str) -> dict[str, dict]:
    """Inline mapping, or files matched by glob(s): one declaration per file, named after it."""
    if isinstance(spec, dict):
        return dict(spec)
    out: dict[str, dict] = {}
    for f in _files(root, spec, (".yaml", ".yml")):
        if f.stem in out:
            raise DefinitionError(f"{kind} '{f.stem}' is declared twice")
        out[f.stem] = _read_yaml(f)
    return out


def _rules(root: Path, base: Path, items: Any, where: str) -> list[Rule]:
    out: list[Rule] = []
    for i, item in enumerate(items or []):
        s = str(item)
        if "\n" not in s and RULE_FILE.match(s.strip()):
            path = _inside(root, base, s.strip(), f"{where}.rules[{i}]")
            if not path.exists():
                raise DefinitionError(f"{where}.rules[{i}]: file not found: {s}")
            out.append(Rule(s.strip(), path.read_text(encoding="utf-8")))
        else:
            out.append(Rule("inline", s))
    return out


def _skill_rules(proj: Project, names: Any, where: str) -> list[Rule]:
    """The instructions of the skills an agent uses."""
    out = []
    for name in names or []:
        if name not in proj.skills:
            raise DefinitionError(f"{where}.skills: no skill '{name}' (skills/{name}/SKILL.md)")
        if proj.skills[name].instructions:
            out.append(Rule(f"skills/{name}", proj.skills[name].instructions))
    return out


def _graph_files(root: Path, spec: Any) -> list[tuple[str, Path, Path]]:
    found = []
    for pat in _globs(spec):
        for p in sorted(root.glob(pat)):
            if p.is_dir():
                f = next((x for x in (p / "graph.yaml", p / "graph.yml") if x.exists()), None)
                if f:
                    found.append((p.name, f, p))
            elif p.suffix in (".yaml", ".yml"):
                found.append((p.stem, p, p.parent))
    return found


def _condition(cond: Any, where: str) -> Any:
    try:
        validate_condition(cond, where)
    except ValueError as e:
        raise DefinitionError(str(e)) from None
    return cond


def _output(proj: Project, spec: Any, base: Path, where: str) -> Output:
    name = "inline"
    if isinstance(spec, str) and spec.endswith((".yaml", ".yml")):
        name, spec = spec, _read_yaml(_inside(proj.root, base, spec, where))
    if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
        raise DefinitionError(f"{where}: expected {{schema: <JSON Schema>, instructions}}, or a .yaml file with them")
    return Output(name, spec["schema"], str(spec.get("instructions", "")).strip())


def _tools(proj: Project, items: Any, where: str) -> list[ToolRef]:
    tools = []
    for t in map(str, items or []):
        server, _, tool = t.partition(".")
        if not tool:
            raise DefinitionError(f"{where}: unknown tool '{t}' (write it as '<server>.<tool>', a server in mcp/)")
        if server not in proj.mcp:
            raise DefinitionError(f"{where}: MCP server '{server}' is not declared")
        allow = proj.mcp[server].get("allow")
        if allow is not None and tool not in allow:
            raise DefinitionError(f"{where}: '{t}' is not in mcp/{server} 'allow'")
        tools.append(ToolRef(f"{server}__{tool}", server, tool))
    return tools


# ---------------------------------------------------------------- loader
def load_project(root: str | Path) -> Project:
    root = Path(root).resolve()
    cfg = _read_yaml(root / "ygr.yaml")
    for old, new in (("jobs", "graphs"), ("flows", "graphs"), ("state", "stores"), ("notify", "skills"), ("judges", "skills"), ("tools", "skills")):
        if old in cfg:
            raise DefinitionError(f"ygr.yaml: '{old}' is no longer supported; use '{new}'")
    loc = {k: cfg.get(k, v) for k, v in DEFAULT_LOCATIONS.items()}

    models = cfg.get("models") or {}
    for alias, m in models.items():
        if not isinstance(m, dict) or "provider" not in m:
            raise DefinitionError(f"models.{alias}: 'provider' is required")

    mcp = _declarations(root, loc["mcp"], "mcp")
    for name, s in mcp.items():
        if not ("command" in s or "url" in s):
            raise DefinitionError(f"mcp '{name}': needs 'command' (stdio) or 'url' (http)")
        if "__" in name or "." in name:
            raise DefinitionError(f"mcp '{name}': name may not contain '.' or '__'")

    proj = Project(root=root, config=cfg, models=models, mcp=mcp,
                   skills=load_skills(root, str(loc["skills"])),
                   stores=_declarations(root, loc["stores"], "store"))
    if cfg.get("store") is not None:
        default = render(cfg["store"], {})
        if default not in proj.stores:
            raise DefinitionError(f"ygr.yaml: store '{default}' is not a declared store "
                                  f"(declared: {', '.join(proj.stores) or 'none'})")
        proj.default_store = default

    raw = {}
    for name, file, base in _graph_files(root, loc["graphs"]):
        if name in raw:
            raise DefinitionError(f"graph '{name}' is defined twice")
        raw[name] = (file, base)
    for name, (file, base) in raw.items():
        proj.graphs[name] = _graph(proj, name, file, base, set(raw))
    _check_subgraphs(proj)
    return proj


def _state(proj: Project, raw: Any, base: Path, where: str) -> dict[str, Channel]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise DefinitionError(f"{where}.state: expected a mapping of channel -> reducer or {{reducer, default}}")
    out = {}
    for name, spec in raw.items():
        name = str(name)
        if not NODE_ID.match(name) or name in RESERVED:
            raise DefinitionError(f"{where}.state: invalid channel name '{name}'")
        spec = {"reducer": spec} if isinstance(spec, str) or spec is None else dict(spec)
        reducer = str(spec.get("reducer") or "replace")
        if reducer not in REDUCERS:
            raise DefinitionError(f"{where}.state.{name}: reducer must be one of {', '.join(REDUCERS)}")
        default = spec.get("default")
        if spec.get("file") is not None:
            if default is not None:
                raise DefinitionError(f"{where}.state.{name}: 'default' or 'file', not both")
            default = _data_file(_inside(proj.root, base, str(spec["file"]), f"{where}.state.{name}"),
                                 f"{where}.state.{name}.file")
        if default is None and reducer in ("append", "messages"):
            default = []
        elif default is None and reducer == "merge":
            default = {}
        elif default is None and reducer == "add":
            default = 0
        out[name] = Channel(name, reducer, default)
    return out


def _common(d: dict, where: str) -> dict:
    out = {"update": d.get("update") or {}}
    if not isinstance(out["update"], dict):
        raise DefinitionError(f"{where}.update: expected a mapping of channel -> value")
    if d.get("retry") is not None:
        r = d["retry"]
        r = {"attempts": r} if isinstance(r, int) else dict(r)
        out["retry"] = RetryPolicy(int(r.get("attempts", 3)), float(parse_duration(r.get("backoff", 1))),
                                   float(parse_duration(r.get("max_backoff", 30))))
    if d.get("cache") is not None:
        out["cache"] = parse_duration(d["cache"])
    return out


def _node(proj: Project, graph: str, nid: str, d: Any, base: Path, where: str, graphs: set[str]) -> Node:
    if not isinstance(d, dict):
        raise DefinitionError(f"{where}: a node is a mapping with a 'type'")
    kind = d.get("type")
    if kind not in NODE_TYPES:
        raise DefinitionError(f"{where}: 'type' must be one of {', '.join(NODE_TYPES)}")
    unknown = set(d) - {"type", "update", "retry", "cache"} - NODE_KEYS[kind]
    if unknown:
        raise DefinitionError(f"{where}: unknown key(s) {', '.join(sorted(unknown))} for a node of type {kind}")
    common = _common(d, where)
    if kind == "agent":
        if not d.get("model"):
            raise DefinitionError(f"{where}: 'model' is required")
        proj.model_config(d["model"])
        output = _output(proj, d["output"], base, f"{where}.output") if d.get("output") else None
        return AgentNode(nid, kind, **common, model=d["model"], tools=_tools(proj, d.get("tools"), where),
                         rules=_rules(proj.root, base, d.get("rules"), where) + _skill_rules(proj, d.get("skills"), where),
                         input=str(d.get("input", "Do the task.")), output=output,
                         conversation=d.get("conversation"), memory=_memory(d.get("memory"), graph),
                         max_turns=int(d.get("max_turns", 8)),
                         max_tool_result_chars=int(d.get("max_tool_result_chars", 20000)))
    if kind == "tool":
        refs = _tools(proj, [d.get("tool")] if d.get("tool") else [], where)
        if len(refs) != 1:
            raise DefinitionError(f"{where}: 'tool' is required")
        if not isinstance(d.get("args", {}), dict):
            raise DefinitionError(f"{where}.args: expected a mapping")
        return ToolNode(nid, kind, **common, tool=refs[0], args=d.get("args") or {},
                        records=bool(d.get("records")))
    if kind == "skill":
        skill = proj.skills.get(d.get("skill"))
        if skill is None or not skill.run:
            raise DefinitionError(f"{where}: no skill '{d.get('skill')}' with code to run "
                                  f"(skills/{d.get('skill')}/SKILL.md with 'run')")
        return SkillNode(nid, kind, **common, skill=skill.name, input=d.get("input"))
    if kind in ("interrupt", "approve"):
        ask = d.get("ask") or d.get("message")
        if not ask:
            raise DefinitionError(f"{where}: 'ask' is required")
        schema = APPROVE_SCHEMA if kind == "approve" else d.get("schema")
        if schema is not None and not isinstance(schema, dict):
            raise DefinitionError(f"{where}.schema: expected a JSON Schema mapping")
        return InterruptNode(nid, kind, **common, ask=str(ask), schema=schema)
    if d.get("graph") not in graphs:
        raise DefinitionError(f"{where}: unknown graph {d.get('graph')!r}")
    if d["graph"] == graph:
        raise DefinitionError(f"{where}: a graph cannot contain itself")
    return GraphNode(nid, kind, **common, graph=d["graph"], input=d.get("input") or {})


def _memory(value: Any, graph: str) -> str | None:
    if value in (None, False):
        return None
    if value is True:
        return graph
    if isinstance(value, dict) and value.get("namespace"):
        return str(value["namespace"])
    if isinstance(value, str) and value:
        return value
    raise DefinitionError(f"graph '{graph}': memory must be true or {{namespace: ...}}")


def _targets(value: Any, nodes: dict, where: str, allow_end: bool = True) -> tuple[str, ...]:
    items = value if isinstance(value, list) else [value]
    out = []
    for t in items:
        t = str(t)
        if t == START or (t == END and not allow_end) or (t != END and t not in nodes):
            raise DefinitionError(f"{where}: unknown node '{t}'")
        out.append(t)
    if not out:
        raise DefinitionError(f"{where}: no target")
    return tuple(out)


def _edges(raw: Any, nodes: dict[str, Node], where: str) -> list[Edge]:
    if raw is None:                                    # sequential: nodes in the order written
        order = [START, *nodes, END]
        return [Edge("static", (a,), (b,)) for a, b in zip(order, order[1:])]
    if not isinstance(raw, list) or not raw:
        raise DefinitionError(f"{where}.edges: expected a non-empty list")
    edges: list[Edge] = []
    for i, e in enumerate(raw):
        w = f"{where}.edges[{i}]"
        if isinstance(e, list) and len(e) == 2:
            srcs = e[0] if isinstance(e[0], list) else [e[0]]
            sources = tuple(str(s) for s in srcs)
            for s in sources:
                if s != START and s not in nodes:
                    raise DefinitionError(f"{w}: unknown node '{s}'")
            if len(sources) > 1 and START in sources:
                raise DefinitionError(f"{w}: START cannot be part of a join")
            for t in _targets(e[1], nodes, w):         # [a, [b, c]] = a -> b and a -> c
                edges.append(Edge("static", sources, (t,)))
            continue
        if not isinstance(e, dict) or "from" not in e:
            raise DefinitionError(f"{w}: expected [from, to] or a mapping with 'from'")
        src = str(e["from"])
        if src != START and src not in nodes:
            raise DefinitionError(f"{w}: unknown node '{src}'")
        if "when" in e or "once" in e:
            if set(e) - {"from", "to", "when", "once"}:
                raise DefinitionError(f"{w}: an edge with 'when' or 'once' has only from, to, when and once")
            when = e.get("when")
            if when is not None and not isinstance(when, str):
                raise DefinitionError(f"{w}.when: write the condition in words; a condition on data goes in 'route' "
                                      f"({{from, route: [{{when, to}}, ..., {{to}}]}})")
            once = parse_duration(e["once"]) if e.get("once") is not None else None
            edges += [Edge("when", (src,), (t,), when=when, once=once)
                      for t in _targets(e.get("to"), nodes, w, allow_end=False)]
        elif "route" in e:
            routes = []
            for j, r in enumerate(e["route"] or []):
                if not isinstance(r, dict) or "to" not in r:
                    raise DefinitionError(f"{w}.route[{j}]: expected {{when, to}} (or {{to}} for the default)")
                when = _condition(r["when"], f"{w}.route[{j}].when") if "when" in r else None
                routes.append(Route(when, _targets(r["to"], nodes, f"{w}.route[{j}]")))
            if not routes:
                raise DefinitionError(f"{w}.route: needs at least one branch")
            for r in routes[:-1]:
                if r.when is None:
                    raise DefinitionError(f"{w}.route: a branch without 'when' must be the last one")
            edges.append(Edge("route", (src,), routes=tuple(routes)))
        elif "each" in e:
            target = _targets(e.get("to"), nodes, w, allow_end=False)
            if len(target) != 1:
                raise DefinitionError(f"{w}: 'each' sends to exactly one node")
            alias = str(e.get("as", "item"))
            edges.append(Edge("send", (src,), target, each=str(e["each"]), alias=alias))
        elif "goto" in e:
            allowed = _targets(e.get("allowed"), nodes, f"{w}.allowed")
            edges.append(Edge("goto", (src,), goto=str(e["goto"]), allowed=allowed))
        elif "to" in e:
            edges += [Edge("static", (src,), (t,)) for t in _targets(e["to"], nodes, w)]
        else:
            raise DefinitionError(f"{w}: needs 'to', 'route', 'each' or 'goto'")
    return edges


def _choices(proj: Project, graph: Graph, where: str) -> None:
    """Agents with ``when`` edges answer which of them to take."""
    from .choice import answer
    asked: dict[str, list] = {}
    for e in graph.edges:
        if e.kind == "when" and e.when is not None:
            target = graph.nodes[e.targets[0]]
            how = proj.skills[target.skill].instructions if isinstance(target, SkillNode) else ""
            asked.setdefault(e.source, []).append((target.id, e.when, how))
    for source, options in asked.items():
        node = graph.nodes.get(source)
        if not isinstance(node, AgentNode) or node.output:
            raise DefinitionError(f"{where}: 'when' in words needs an agent without its own 'output' before it, "
                                  f"but it comes after '{source}' (use 'route' for a condition on data)")
        node.output = answer(options)


def _check_edges(graph: Graph, where: str) -> None:
    if not graph.out_edges(START):
        raise DefinitionError(f"{where}: nothing starts from START")
    for nid in graph.nodes:
        if not graph.out_edges(nid):
            raise DefinitionError(f"{where}: node '{nid}' has no outgoing edge (add [{nid}, END] to finish there)")
    seen, todo = set(), [START]
    while todo:
        n = todo.pop()
        if n in seen or n == END:
            continue
        seen.add(n)
        for e in graph.out_edges(n):
            todo += list(e.possible_targets())
    unreachable = [n for n in graph.nodes if n not in seen]
    if unreachable:
        raise DefinitionError(f"{where}: unreachable from START: {', '.join(unreachable)}")


def _pick_store(proj: Project, named: Any, needed: str | None, where: str, role: str) -> str | None:
    if named is not None and named not in proj.stores:
        raise DefinitionError(f"{where}: {role} '{named}' is not a declared store")
    if needed and named is None:
        if proj.default_store:
            return proj.default_store
        if len(proj.stores) != 1:
            raise DefinitionError(f"{where}: it uses {needed}, so it needs '{role}: <store>' here or "
                                  f"'store: <store>' in ygr.yaml (declared stores: {', '.join(proj.stores) or 'none'})")
        return next(iter(proj.stores))
    return named


def _graph(proj: Project, name: str, file: Path, base: Path, graphs: set[str]) -> Graph:
    where = str(file.relative_to(proj.root))
    d = _read_yaml(file)
    unknown = set(d) - GRAPH_KEYS
    if unknown:
        raise DefinitionError(f"{where}: unknown key(s) {', '.join(sorted(unknown))} (known: {', '.join(sorted(GRAPH_KEYS))})")
    d = expand(d, base, proj.mcp, proj.models, where)
    raw = d.get("nodes")
    if not isinstance(raw, dict) or not raw:
        raise DefinitionError(f"{where}: 'nodes' must be a non-empty mapping")
    channels = _state(proj, d.get("state"), base, where)
    nodes: dict[str, Node] = {}
    for nid, nd in raw.items():
        nid = str(nid)
        if not NODE_ID.match(nid) or nid in RESERVED:
            raise DefinitionError(f"{where}: invalid node id '{nid}' (letters, digits, '_', '-'; "
                                  f"not {', '.join(sorted(RESERVED))})")
        if nid in channels:
            raise DefinitionError(f"{where}: '{nid}' is both a node and a state channel; a node writes its "
                                  f"result to a channel of its own name, so pick another name")
        nodes[nid] = _node(proj, name, nid, nd, base, f"{where}.nodes.{nid}", graphs)

    for n in nodes.values():                           # cross-node references
        w = f"{where}.nodes.{n.id}"
        for ch in n.update:
            if ch not in channels:
                raise DefinitionError(f"{w}.update: '{ch}' is not a state channel")
        if isinstance(n, AgentNode) and n.conversation is not None:
            ch = channels.get(n.conversation)
            if ch is None or ch.reducer != "messages":
                raise DefinitionError(f"{w}.conversation: '{n.conversation}' must be a state channel "
                                      f"with reducer 'messages'")

    for key in ("interrupt_before", "interrupt_after"):
        for nid in d.get(key) or []:
            if nid not in nodes:
                raise DefinitionError(f"{where}.{key}: unknown node '{nid}'")

    graph = Graph(name=name, dir=base, channels=channels, nodes=nodes, edges=_edges(d.get("edges"), nodes, where),
                  recursion_limit=int(d.get("recursion_limit", 25)),
                  max_concurrency=int(d.get("max_concurrency", 8)),
                  interrupt_before=tuple(d.get("interrupt_before") or ()),
                  interrupt_after=tuple(d.get("interrupt_after") or ()),
                  ttl=parse_duration(d.get("ttl", "30d")), schedule=d.get("schedule"))
    _check_edges(graph, where)
    _choices(proj, graph, where)
    for e in graph.edges:
        if e.kind == "send" and (e.alias in nodes or e.alias in channels or e.alias in RESERVED - {"item"}):
            raise DefinitionError(f"{where}: 'as: {e.alias}' clashes with a node, channel or reserved name")

    pauses = [n.id for n in nodes.values() if isinstance(n, InterruptNode)] + list(graph.interrupt_before) \
        + list(graph.interrupt_after)
    needs = [why for why, used in (
        ("interrupts", pauses),
        ("a conversation", any(isinstance(n, AgentNode) and n.conversation for n in nodes.values())),
    ) if used]
    graph.checkpointer = _pick_store(proj, d.get("checkpointer"), " and ".join(needs) or None, where, "checkpointer")
    long_term = [why for why, used in (
        ("'once'", any(e.once for e in graph.edges)),
        ("agent memory", any(isinstance(n, AgentNode) and n.memory for n in nodes.values())),
        ("node caching", any(n.cache for n in nodes.values())),
    ) if used]
    graph.store = _pick_store(proj, d.get("store"), " and ".join(long_term) or None, where, "store")
    return graph


def _check_subgraphs(proj: Project) -> None:
    for g in proj.graphs.values():
        for n in g.nodes.values():
            if isinstance(n, GraphNode):
                child = proj.graphs[n.graph]
                if _can_pause(proj, child) and not g.checkpointer:
                    g.checkpointer = _pick_store(proj, None, f"subgraph '{n.graph}', which can pause",
                                                 f"graph '{g.name}'", "checkpointer")
                _cycle(proj, g.name, [g.name])


def _can_pause(proj: Project, g: Graph, seen: set | None = None) -> bool:
    seen = seen or set()
    if g.name in seen:
        return False
    seen.add(g.name)
    return any(isinstance(n, InterruptNode) for n in g.nodes.values()) or bool(g.interrupt_before or g.interrupt_after) \
        or any(_can_pause(proj, proj.graphs[n.graph], seen) for n in g.nodes.values() if isinstance(n, GraphNode))


def _cycle(proj: Project, name: str, chain: list[str]) -> None:
    for n in proj.graphs[name].nodes.values():
        if isinstance(n, GraphNode):
            if n.graph in chain:
                raise DefinitionError(f"subgraphs form a cycle: {' -> '.join(chain + [n.graph])}")
            _cycle(proj, n.graph, chain + [n.graph])
