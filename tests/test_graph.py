"""Agent, tool, judge and notify nodes working together, on the test project's watch graph."""
import json

from ygr import Runtime, load_project
from ygr.agent import build_system_prompt
from ygr.cli import main

from conftest import edit_yaml

ALERT = {"alert": True, "items": [{"id": "x-1"}], "text": "x-1 jumped to 171"}
QUIET = {"alert": False, "items": [], "text": ""}

G = "watch"
DB = "db__query"


def gfile(project):
    return project / "graphs" / G / "graph.yaml"


def test_system_prompt_has_rules_output_instructions_and_schema(project):
    s = build_system_prompt(load_project(project).graphs[G].nodes["analyze"])
    assert "You watch event counts" in s and "Be brief." in s
    assert "Report anything unusual." in s and '"items"' in s and "JSON Schema" in s


def test_prompts_can_be_overridden(project):
    edit_yaml(project / "ygr.yaml", lambda c: c.update(prompts={"output_format": "JSON ONLY."}))
    p = load_project(project)
    assert "JSON ONLY." in build_system_prompt(p.graphs[G].nodes["analyze"], p.prompts)


def test_parallel_tools_then_judge_notify_and_cooldown(project, script):
    m = script([{"text": ALERT}])
    run = Runtime(project).invoke(G, mock=m)
    assert run.status == "completed"
    assert sorted(run.path[:2]) == ["load", "recent"] and run.path[2:] == ["analyze", "check", "send"]
    assert run.state["recent"]["rows"][0] == ["x-1", 171] and "x-1" in run.state["analyze"]["input"]
    assert run.state["check"]["keys"] == ["x-1"] and run.state["send"]["ok"]
    assert run.state["send"]["channels"][0]["result"] == {"ok": True}
    again = Runtime(project).invoke(G, mock=m)                           # fresh runtime, same store file
    assert again.path[-1] == "check" and again.state["check"]["reason"].startswith("cooldown")


def test_not_passed_goes_to_end(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": QUIET}]))
    assert run.status == "completed" and run.path[-1] == "check" and "send" not in run.state


def test_failed_delivery_fails_and_does_not_start_cooldown(project, script):
    (project / "boom.py").write_text("def send(config, text):\n    raise RuntimeError('down')\n")
    (project / "notify" / "pager.yaml").write_text("type: boom.py:send\n")
    edit_yaml(gfile(project), lambda d: d["nodes"]["send"].update(to=["pager"]))
    m = script([{"text": ALERT}])
    run = Runtime(project).invoke(G, mock=m)
    assert run.status == "failed" and "delivery failed: pager" in run.error
    assert Runtime(project).invoke(G, mock=m).state["check"]["passed"]       # not suppressed


def test_notify_text_template(project, script):
    edit_yaml(gfile(project), lambda d: d["nodes"]["send"].update(
        to=[{"to": "log", "text": "[${thread.id}] ${analyze.output.text} / ${window}"}]))
    run = Runtime(project).invoke(G, mock=script([{"text": ALERT}]), dry_run=True, thread_id="t1")
    assert run.state["send"]["channels"][0]["result"]["text"] == "[t1] x-1 jumped to 171 / 10"


def test_dry_run_records_no_cooldown(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": ALERT}]), dry_run=True)
    assert run.state["send"]["channels"][0]["result"]["skipped"] == "dry-run"
    f = project / ".ygr" / "store.json"
    assert not f.exists() or not any(k.startswith("cooldown/") for k in json.loads(f.read_text()))


def test_model_drills_down_with_its_tool(project, script):
    run = Runtime(project).invoke(G, mock=script([{"tool_use": {"name": DB, "input": {"sql": "SELECT recent"}}},
                                                  {"text": ALERT}]))
    assert run.state["analyze"]["tools"][0]["ok"] and run.state["analyze"]["turns"] == 2


def test_tool_outside_node_is_refused_and_model_is_told(project, script):
    run = Runtime(project).invoke(G, mock=script([{"tool_use": {"name": "word_count", "input": {}}}, {"text": QUIET}]))
    assert run.status == "completed" and "not permitted" in run.state["analyze"]["tools"][0]["error"]


def test_schema_mismatch_fails_the_run(project, script):
    run = Runtime(project).invoke(G, mock=script([{"text": {"alert": "yes"}}]))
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
    assert out["status"] == "completed" and out["state"]["check"] == {"passed": True, "reason": "passed"}
    assert out["state"]["window"] == 5
    assert main(["draw", G, "-C", str(project)]) == 0
    assert "load -.->|join| analyze" in capsys.readouterr().out
    assert main(["validate", "-C", str(project)]) == 0
    assert main(["run", "nope", "-C", str(project)]) == 2
    assert main(["run", G, "-C", str(project), "--input", "nope=1"]) == 1
