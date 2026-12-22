import pytest

from ygr import load_project
from ygr.errors import DefinitionError
from ygr.expr import check, get_path, render, validate_condition
from ygr.project import parse_duration
from ygr.schema import extract_json, validate

from conftest import ROOT, edit_yaml


# ---------------------------------------------------------------- expressions
def test_paths_and_projection():
    d = {"a": {"b": [{"c": 1}, {"c": 2}, {}]}}
    assert get_path(d, "a.b[1].c") == 2
    assert get_path(d, "a.b[-1].c", "x") == "x"
    assert get_path(d, "a.b[*].c") == [1, 2]


def test_render_keeps_types_and_reads_env(monkeypatch):
    monkeypatch.setenv("GL_T", "hello")
    ctx = {"vars": {"n": 3}, "output": {"m": {"ko": "가"}}}
    assert render("${vars.n}", ctx) == 3
    assert render("n=${vars.n} ${env.GL_T} ${output.m.ko}", ctx) == "n=3 hello 가"
    assert render("${env.GL_MISSING|fallback}", ctx) == "fallback"


def test_conditions():
    assert check({"all": [{"path": "x", "gt": 3}, {"path": "s", "in": ["a"]}]}, {"x": 5, "s": "a"})
    assert not check({"not": {"path": "x", "eq": 5}}, {"x": 5})
    assert check(None, {})
    with pytest.raises(ValueError):
        validate_condition({"path": "x"}, "pass")


def test_durations():
    assert (parse_duration("90s"), parse_duration("30m"), parse_duration("7d"), parse_duration(5)) == (90, 1800, 604800, 5)
    with pytest.raises(DefinitionError):
        parse_duration("soon")


# ---------------------------------------------------------------- schema helpers
def test_validate():
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string", "enum": ["y"]},
                                                                  "n": {"type": "integer"}}}
    assert validate({"a": "y", "n": 1}, schema) == []
    assert validate({"a": "n"}, schema)
    assert validate({"a": "y", "n": True}, schema)          # bool is not an integer
    assert validate({}, schema) == ["$.a: required"]


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": 2} done') == {"a": 2}


# ---------------------------------------------------------------- loading
G = "graphs/watch/graph.yaml"


def node_edit(project, node, **changes):
    edit_yaml(project / G, lambda d: d["nodes"][node].update(changes))


def test_default_store_is_picked_in_ygr_yaml(project, monkeypatch):
    (project / "stores" / "remote.yaml").write_text("type: memory\n")
    with pytest.raises(DefinitionError, match="'store: <store>' in ygr.yaml"):    # two stores, no choice
        load_project(project)
    edit_yaml(project / "ygr.yaml", lambda d: d.update(store="${env.T_STORE|local}"))
    assert load_project(project).graphs["watch"].store == "local"                # the default
    monkeypatch.setenv("T_STORE", "remote")
    p = load_project(project)
    assert p.default_store == "remote" and p.graphs["watch"].store == "remote"  # chosen by environment
    edit_yaml(project / G, lambda d: d.update(store="local"))
    assert load_project(project).graphs["watch"].store == "local"                # a graph can still name one
    monkeypatch.setenv("T_STORE", "nope")
    with pytest.raises(DefinitionError, match="store 'nope' is not a declared store"):
        load_project(project)


def test_project_loads(project):
    p = load_project(project)
    assert set(p.graphs) == {"watch"} and set(p.mcp) == {"db"}
    assert set(p.skills) == {"log", "style"} and set(p.stores) == {"local"}
    g = p.graphs["watch"]
    assert list(g.nodes) == ["load", "recent", "analyze", "log"]
    assert g.store == "local" and g.checkpointer is None                  # 'once' needs a store; nothing pauses
    assert g.nodes["load"].tool.name == "db__query"
    assert [(e.when, e.once) for e in g.edges if e.kind == "when"] == [("counts look unusual", 1800)]


def test_repository_definitions_load():
    """Whatever graphs this repository holds must load."""
    p = load_project(ROOT)
    assert "remediate" not in p.graphs                                    # .example files are not loaded
    for g in p.graphs.values():
        assert g.mermaid().startswith("flowchart TD")


def test_edges_default_to_written_order(project):
    (project / "graphs" / "seq.yaml").write_text(
        "nodes:\n  a: {type: agent, model: fast}\n  b: {type: skill, skill: log}\n")
    g = load_project(project).graphs["seq"]
    assert [(e.source, e.targets) for e in g.edges] == [("START", ("a",)), ("a", ("b",)), ("b", ("END",))]
    assert g.store is None and g.checkpointer is None


def test_mermaid(project):
    text = load_project(project).graphs["watch"].mermaid()
    assert "START --> load" in text and "recent -.->|join| analyze" in text
    assert 'analyze -->|"counts look unusual"| log' in text and "log --> END" in text


BASE = [["START", ["load", "recent"]], [["load", "recent"], "analyze"], ["analyze", "log"]]


WHEN = {"from": "analyze", "to": "log", "when": "x"}


@pytest.mark.parametrize("edges, error", [
    (BASE + [["log", "nope"]], "unknown node 'nope'"),
    ([["START", "analyze"], ["analyze", "log"], ["load", "recent"], ["recent", "load"]], "unreachable"),
    ([[["load", "recent"], "analyze"]], "no edge leads to it"),
    (BASE + [{"from": "log", "route": []}], "at least one branch"),
    (BASE + [{"from": "log", "each": "x", "to": "END"}], "unknown node 'END'"),
    (BASE + [{"from": "log"}], "needs 'to', 'route', 'each' or 'goto'"),
    (BASE[:2] + [{**WHEN, "when": {"path": "a", "eq": 1}}], "a condition on data goes in 'route'"),
    (BASE[:2] + [{**WHEN, "every": "1h"}], "only from, to, when and once"),
    (BASE[:2] + [{**WHEN, "from": "load"}, ["analyze", "END"]], "needs an agent"),
])
def test_edge_errors(project, edges, error):
    edit_yaml(project / G, lambda d: d.update(edges=edges))
    with pytest.raises(DefinitionError, match=error):
        load_project(project)


@pytest.mark.parametrize("node, changes, error", [
    ("analyze", {"tools": ["rm_rf"]}, "unknown tool 'rm_rf'"),
    ("analyze", {"tools": ["db.drop_everything"]}, "allow"),
    ("load", {"tool": "db.drop_everything"}, "allow"),
    ("load", {"tool": None}, "'tool' is required"),
    ("analyze", {"output": "nope"}, "JSON Schema"),
    ("analyze", {"output": {"schema": {}}}, "without its own 'output'"),
    ("analyze", {"skills": ["nope"]}, "no skill 'nope'"),
    ("analyze", {"tool": "db.query"}, "unknown key.*tool"),
    ("analyze", {"tools": ["nope.query"]}, "'nope' is not declared"),
    ("analyze", {"type": "http"}, "'type' must be one of"),
    ("analyze", {"type": "robot"}, "'type' must be one of"),
    ("log", {"skill": "pager"}, "no skill 'pager'"),
    ("log", {"skill": "style"}, "no skill 'style' with code to run"),
])
def test_node_errors(project, node, changes, error):
    node_edit(project, node, **changes)
    with pytest.raises(DefinitionError, match=error):
        load_project(project)


def test_reserved_node_id(project):
    edit_yaml(project / G, lambda d: d["nodes"].update(thread={"type": "agent", "model": "fast"}))
    with pytest.raises(DefinitionError, match="invalid node id 'thread'"):
        load_project(project)


def test_paths_cannot_leave_the_project(project):
    node_edit(project, "analyze", rules=["../../../etc/passwd.txt"])
    with pytest.raises(DefinitionError, match="leaves the project"):
        load_project(project)


def test_state_can_start_from_a_file(project):
    d = project / "graphs" / "watch"
    (d / "notes.md").write_text("# hello\n")
    (d / "terms.yaml").write_text("list: [a, b]\n")
    edit_yaml(project / G, lambda g: g["state"].update(notes={"file": "notes.md"}, terms={"file": "terms.yaml"}))
    channels = load_project(project).graphs["watch"].channels
    assert channels["notes"].default == "# hello\n" and channels["terms"].default == {"list": ["a", "b"]}


@pytest.mark.parametrize("spec, error", [
    ({"file": "missing.yaml"}, "file not found"),
    ({"file": "../../../outside.yaml"}, "path leaves the project"),
    ({"file": "rules.md", "default": 1}, "not both"),
])
def test_state_file_errors(project, spec, error):
    edit_yaml(project / G, lambda g: g["state"].update(x=spec))
    with pytest.raises(DefinitionError, match=error):
        load_project(project)


def test_store_rules(project):
    import shutil
    shutil.rmtree(project / "stores")
    with pytest.raises(DefinitionError, match="it uses 'once'"):
        load_project(project)
    (project / "stores").mkdir()
    (project / "stores" / "a.yaml").write_text("type: memory\n")
    (project / "stores" / "b.yaml").write_text("type: memory\n")
    with pytest.raises(DefinitionError, match="needs 'store: <store>'"):
        load_project(project)


@pytest.mark.parametrize("key", ["jobs", "flows", "state", "notify", "judges", "tools"])
def test_old_layout_is_rejected(project, key):
    edit_yaml(project / "ygr.yaml", lambda c: c.update({key: "x/*"}))
    with pytest.raises(DefinitionError, match="no longer supported"):
        load_project(project)
