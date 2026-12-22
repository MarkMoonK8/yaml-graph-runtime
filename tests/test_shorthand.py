"""The short ways to write graph.yaml."""
import pytest
import yaml

from ygr import Runtime, load_project
from ygr.errors import DefinitionError

from conftest import edit_yaml

SHORT = {"params": {"window": 10},
         "nodes": {"load": {"db": "SELECT load ${window}"}, "recent": {"db": "SELECT recent ${window}"},
                   "judge": {"rules": "rules.md"}, "log": {"skill": "log"}},
         "edges": [[["load", "recent"], "judge"], {"from": "judge", "to": "log", "when": "unusual", "once": "30m"}]}
ALERT = {"reason": "171 vs 10", "next": ["log"], "about": ["x-1"], "text": "x-1 jumped"}


def nodes(**changes):
    return {k: v for k, v in {**SHORT["nodes"], **changes}.items() if v is not None}


@pytest.fixture
def short(project):
    """The test project with a graph 'short' in the short form."""
    d = project / "graphs" / "short"
    d.mkdir()
    (d / "rules.md").write_text("Report unusual counts.\n")
    edit_yaml(project / "mcp" / "db.yaml", lambda c: c.update(query="query.sql"))

    def write(**changes):
        spec = {k: v for k, v in {**SHORT, **changes}.items() if v is not None}
        (d / "graph.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        return project
    write()
    return write


def test_two_files_make_a_graph(short, script):
    proj = short()
    m = script([{"text": ALERT}], graph="short", node="judge")
    run = Runtime(proj).invoke("short", mock=m)
    assert run.status == "completed", run.error
    assert sorted(run.path[:2]) == ["load", "recent"] and run.path[2:] == ["judge", "log"]
    assert isinstance(run.state["recent"][0], dict)                          # rows arrive as records
    asked = run.state["judge"]["input"]
    assert "window: 10" in asked and "## load" in asked and "## recent" in asked    # input: what came before it
    assert Runtime(proj).invoke("short", mock=m).path[-1] == "judge"         # once


def test_for_each_keeps_the_item_with_its_result(short, script):
    proj = short(nodes=nodes(load=None, recent={"for_each": "things.yaml", "db": "SELECT recent ${item.id}"}),
                 edges=[["recent", "judge"], SHORT["edges"][1]])
    (proj / "graphs" / "short" / "things.yaml").write_text("things:\n  - {id: a}\n  - {id: b}\n")
    run = Runtime(proj).invoke("short", mock=script([{"text": ALERT}], graph="short", node="judge"))
    assert run.status == "completed", run.error
    assert [r["item"]["id"] for r in run.state["recent_by_item"]] == ["a", "b"]
    assert "## recent_by_item" in run.state["judge"]["input"]


def test_one_skill_with_a_fixed_text(short):
    run = Runtime(short(nodes={"log": {"skill": "log", "input": "hi ${window}"}}, edges=None)).invoke("short")
    assert run.path == ["log"] and run.state["log"]["text"] == "hi 10"


@pytest.mark.parametrize("changes, error", [
    ({"colect": {}}, "unknown key.*colect"),
    ({"nodes": nodes(load={"mysql": "SELECT 1"})}, "say what it does.*db"),
    ({"nodes": nodes(judge={"rules": "nope.md"})}, "file not found"),
    ({"nodes": nodes(judge={"rules": "rules.md", "modell": "fast"})}, "unknown key.*modell"),
    ({"nodes": nodes(log={"skill": "pager"})}, "no skill 'pager'"),
    ({"nodes": nodes(load={"for_each": "no.yaml", "db": "SELECT 1"})}, "file not found: no.yaml"),
    ({"edges": [SHORT["edges"][0]]}, "no edge leads to it"),
])
def test_mistakes_are_explained(short, changes, error):
    with pytest.raises(DefinitionError, match=error):
        load_project(short(**changes))
