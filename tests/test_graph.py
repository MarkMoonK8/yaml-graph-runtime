"""Tool, agent and skill nodes, and the edges between them, on the test project's watch graph."""
import json

from ygr import Runtime, load_project
from ygr.agent import build_system_prompt
from ygr.cli import main

from conftest import edit_yaml

ALERT = {"reason": "171 vs 10", "next": ["log"], "about": ["x-1"], "text": "x-1 jumped to 171"}
QUIET = {"reason": "normal", "next": [], "about": [], "text": ""}

G = "watch"
DB = "db__query"


def gfile(project):
    return project / "graphs" / G / "graph.yaml"


def test_system_prompt_has_rules_skills_and_conditions(project):
    s = build_system_prompt(load_project(project).graphs[G].nodes["analyze"])
    assert "You watch event counts" in s and "Be brief." in s
    assert "Only what is urgent." in s                                    # skills: [style]
    assert "`log`: counts look unusual" in s and "One line of plain text." in s   # the edge, and the skill it leads to
    assert '"next"' in s and "JSON Schema" in s


def test_prompts_can_be_overridden(project):
    edit_yaml(project / "ygr.yaml", lambda c: c.update(prompts={"output_format": "JSON ONLY."}))
    p = load_project(project)
    assert "JSON ONLY." in build_system_prompt(p.graphs[G].nodes["analyze"], p.prompts)


def _write_store(project):
    f = project / ".ygr" / "store.json"
    return [k for k in json.loads(f.read_text()) if k.startswith("once/")] if f.exists() else []


def test_the_model_picks_the_edge_and_the_skill_gets_its_text(project, script):
    m = script([{"text": ALERT}])
    run = Runtime(project).invoke(G, mock=m)
    assert run.status == "completed", run.error
    assert sorted(run.path[:2]) == ["load", "recent"] and run.path[2:] == ["analyze", "log"]
    assert run.state["recent"]["rows"][0] == ["x-1", 171] and "x-1" in run.state["analyze"]["input"]
    assert run.state["log"] == {"ok": True, "text": "x-1 jumped to 171"}


def test_once_holds_back_the_same_thing_only(project, script):
    m = script([{"text": ALERT}])
    assert Runtime(project).invoke(G, mock=m).path[-1] == "log"
    again = Runtime(project).invoke(G, mock=m)                           # fresh runtime, same store file
    assert again.status == "completed" and again.path[-1] == "analyze"
    m = script([{"text": {**ALERT, "about": ["x-1", "x-2"]}}])
    assert Runtime(project).invoke(G, mock=m).path[-1] == "log"          # x-2 is new
    m = script([{"text": {**ALERT, "about": []}}])
    assert Runtime(project).invoke(G, mock=m).path[-1] == "log"          # nothing named: never held back


def test_once_counts_again_after_the_period(project, script):
    edit_yaml(gfile(project), lambda d: d["edges"][2].update(once="0s"))
    m = script([{"text": ALERT}])
    assert [Runtime(project).invoke(G, mock=m).path[-1] for _ in range(2)] == ["log", "log"]


def test_no_condition_holds_ends_the_run(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": QUIET}]))
    assert run.status == "completed" and run.path[-1] == "analyze" and "log" not in run.state


def test_failed_skill_fails_the_run_and_does_not_count(project, script):
    code = project / "skills" / "log" / "send.py"
    good = code.read_text()
    code.write_text("def send(config, text):\n    raise RuntimeError('down')\n")
    m = script([{"text": ALERT}])
    run = Runtime(project).invoke(G, mock=m)
    assert run.status == "failed" and "[log] RuntimeError: down" in run.error
    assert not _write_store(project) and good


def test_skill_input_and_dry_run(project, script):
    edit_yaml(gfile(project), lambda d: d["nodes"]["log"].update(input="[${thread.id}] ${analyze.text} / ${window}"))
    run = Runtime(project).invoke(G, mock=script([{"text": ALERT}]), dry_run=True, thread_id="t1")
    assert run.state["log"] == {"skipped": "dry-run", "text": "[t1] x-1 jumped to 171 / 10"}
    assert not _write_store(project)


def test_once_works_on_any_edge(project):
    (project / "graphs" / "tick.yaml").write_text(
        "nodes:\n  load: {tool: db.query, args: {sql: SELECT load}}\n  log: {skill: log}\n"
        "edges:\n  - {from: load, to: log, once: 1h}\n")
    assert [Runtime(project).invoke("tick").path for _ in range(2)] == [["load", "log"], ["load"]]


def test_two_conditions_two_ways(project, script):
    def two(d):
        d["nodes"]["fix"] = {"type": "skill", "skill": "log", "input": "fix"}
        d["edges"] += [{"from": "analyze", "to": "fix", "when": "it can be fixed"}, ["fix", "END"]]
    edit_yaml(gfile(project), two)
    run = Runtime(project).invoke(G, mock=script([{"text": {**ALERT, "next": ["log", "fix"]}}]))
    assert sorted(run.path[-2:]) == ["fix", "log"]
    run = Runtime(project).invoke(G, mock=script([{"text": {**ALERT, "next": ["fix"]}}]))
    assert run.path[-1] == "fix" and "log" not in run.state


def test_model_drills_down_with_its_tool(project, script):
    run = Runtime(project).invoke(G, mock=script([{"tool_use": {"name": DB, "input": {"sql": "SELECT recent"}}},
                                                  {"text": ALERT}]))
    assert run.state["analyze"]["tools"][0]["ok"] and run.state["analyze"]["turns"] == 2


def test_tool_outside_node_is_refused_and_model_is_told(project, script):
    run = Runtime(project).invoke(G, mock=script([{"tool_use": {"name": "word_count", "input": {}}}, {"text": QUIET}]))
    assert run.status == "completed" and "not permitted" in run.state["analyze"]["tools"][0]["error"]


def test_a_broken_answer_is_asked_for_once_more(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": '{"reason": "says "hi"", "next": ['}, {"text": ALERT}]))
    assert run.status == "completed" and run.path[-1] == "log" and run.state["analyze"]["turns"] == 2


def test_schema_mismatch_fails_the_run(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": {"next": "yes"}}] * 2))
    assert run.status == "failed" and "[analyze]" in run.error and "schema" in run.error


def test_agent_turn_limit(project, script):
    edit_yaml(gfile(project), lambda d: d["nodes"]["analyze"].update(max_turns=2))
    call = {"tool_use": {"name": DB, "input": {"sql": "SELECT 1"}}}
    run = Runtime(project).invoke(G, mock=script([call, call]))
    assert run.status == "failed" and "max_turns" in run.error


def test_mcp_allow_list(project):
    rt = Runtime(project)
    tools = rt.toolset(rt.project.graphs[G].nodes["analyze"])
    assert [s.name for s in tools.specs()] == [DB]
    assert tools.call(DB, {"sql": "SELECT recent"})["rows"][0][0] == "x-1"


def test_cli(project, script, capsys):
    m = script([{"text": ALERT}])
    assert main(["run", G, "-C", str(project), "--mock", m, "--input", "window=5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "completed" and out["state"]["analyze"] == ALERT
    assert out["state"]["window"] == 5
    assert main(["draw", G, "-C", str(project)]) == 0
    assert "load -.->|join| analyze" in capsys.readouterr().out
    assert main(["validate", "-C", str(project)]) == 0
    assert main(["run", "nope", "-C", str(project)]) == 2
    assert main(["run", G, "-C", str(project), "--input", "nope=1"]) == 1
