"""skills/<name>/SKILL.md: instructions for the model, and optional code that sends."""
import re

import pytest

from ygr import Runtime, load_project
from ygr.agent import build_system_prompt
from ygr.errors import DefinitionError

from conftest import ROOT, edit_yaml


def _skill(project, name, text, code=None):
    d = project / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text)
    if code:
        (d / "send.py").write_text(code)


def test_adding_a_way_to_send_is_adding_a_folder(project, monkeypatch):
    _skill(project, "mail", "---\nrun: send.py:send\nconfig: {to: '${env.MAIL_TO}'}\n---\nPlain text only.\n",
           "def send(config, text):\n    return {'to': config['to'], 'text': text}\n")
    monkeypatch.setenv("MAIL_TO", "ops")
    assert Runtime(project).skill("mail", "hi") == {"to": "ops", "text": "hi"}


def test_a_skill_takes_named_values_and_returns_a_result(project):
    _skill(project, "add", "---\nrun: send.py:add\n---\n", "def add(config, input):\n    return input['a'] + input['b']\n")
    edit_yaml(project / "graphs" / "watch" / "graph.yaml", lambda g: g.update(
        nodes={"sum": {"skill": "add", "input": {"a": "${window}", "b": 5}}}, edges=[]))
    assert Runtime(project).invoke("watch", dry_run=True).state["sum"] == 15      # nothing to leave out in a dry-run


def test_an_agent_reads_its_skills(project):
    edit_yaml(project / "graphs" / "watch" / "graph.yaml", lambda g: g["nodes"]["analyze"].update(skills=["style"], rules=[]))
    assert "Only what is urgent." in build_system_prompt(load_project(project).graphs["watch"].nodes["analyze"])


def test_the_core_knows_no_channel_or_alert_policy():
    """Slack belongs in skills/, and what to send in a graph's rules, not in the engine."""
    code = "\n".join(re.sub(r'"""[\s\S]*?"""', "", f.read_text()) for f in (ROOT / "ygr").rglob("*.py"))
    code = code.replace('("notify", "skills")', "")                      # the hint for old projects
    assert not re.search(r"chat\.postMessage|slack\.com|SLACK_|severity|critical|notify|alert|cooldown", code, re.I)


@pytest.mark.parametrize("text, error", [
    ("no frontmatter", "must start with '---'"),
    ("---\nname: other\n---\n", "folder name"),
    ("---\ntoken: x\n---\n", "frontmatter may have"),
    ("---\nrun: ../../ygr.yaml:send\n---\n", "in the skill folder"),
    ("---\nrun: nope.py:send\n---\n", "in the skill folder"),
])
def test_mistakes_are_explained(project, text, error):
    _skill(project, "bad", text)
    with pytest.raises(DefinitionError, match=error):
        load_project(project)
