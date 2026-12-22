"""LangGraph features reached from YAML, on small graphs of skill nodes."""
import re
import time

import pytest
import yaml

from ygr import Runtime, YgrError, load_project
from ygr.errors import DefinitionError

FUNCS = '''
import time
from pathlib import Path

HERE = Path(__file__).parent

def bump(name):
    f = HERE / f"calls-{name}.txt"
    n = int(f.read_text()) + 1 if f.exists() else 1
    f.write_text(str(n))
    return n

def slow_a(config, state):
    time.sleep(0.4); return 1

def slow_b(config, state):
    time.sleep(0.4); return 2

def total(config, state):
    return state["a"] + state["b"]

def one(config, state):
    return 1

def square(config, state):
    return state["n"] * state["n"]

def decide(config, state):
    return "inc" if state["count"] < 3 else "END"

def count_a(config, state):
    return bump("a")

def flaky(config, state):
    if bump("flaky") < 3:
        raise RuntimeError("transient")
    return "ok"

def fail_once(config, state):
    if bump("once") == 1:
        time.sleep(1)              # the step next to it has finished and is saved by now
        raise RuntimeError("boom")
    return "recovered"

def counted(config, state):
    return bump("cached")

def echo(config, state):
    return state.get("topic")

def work(config, state):
    if state["n"] == 2 and bump("two") == 1:
        raise RuntimeError("boom")
    return state["n"] * 10 + 0 * bump(f"n{state['n']}")
'''


@pytest.fixture
def proj(tmp_path):
    d = tmp_path / "proj"
    (d / "graphs").mkdir(parents=True)
    (d / "stores").mkdir()
    (d / "ygr.yaml").write_text("models:\n  fast: {provider: mock, script: mock.yaml}\n")
    (d / "stores" / "local.yaml").write_text("type: file\npath: .ygr/store.json\n")
    for name in re.findall(r"def (\w+)\(config, state\)", FUNCS):          # one skill per function
        skill = d / "skills" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nrun: f.py:{name}\n---\n")
        (skill / "f.py").write_text(FUNCS)
    return d


def graph(proj, name, spec):
    (proj / "graphs" / f"{name}.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False))


def mock(proj, data):
    (proj / "mock.yaml").write_text(yaml.safe_dump(data, allow_unicode=True))


def fn(skill, *names, **kw):
    """A node that runs a skill, given these fields of the state."""
    return {"skill": skill, "input": {n: "${%s}" % n for n in names}, **kw}


# ---------------------------------------------------------------- parallel, joins, reducers
def test_parallel_branches_join_and_reduce(proj):
    graph(proj, "g", {
        "state": {"log": "append"},
        "nodes": {"a": fn("slow_a", update={"log": "a"}), "b": fn("slow_b", update={"log": "b"}), "c": fn("total", "a", "b")},
        "edges": [["START", ["a", "b"]], [["a", "b"], "c"], ["c", "END"]]})
    t = time.time()
    run = Runtime(proj).invoke("g")
    assert time.time() - t < 0.75                                     # a and b ran at the same time
    assert run.status == "completed" and run.state["c"] == 3
    assert run.state["log"] == ["a", "b"]                             # both writes kept, in task order
    assert run.path[2] == "c" and run.path.count("c") == 1


def test_join_waits_for_the_longer_branch(proj):
    graph(proj, "g", {
        "nodes": {"a": fn("one"), "a2": fn("one"), "b": fn("one"), "c": fn("one")},
        "edges": [["START", ["a", "b"]], ["a", "a2"], [["a2", "b"], "c"], ["c", "END"]]})
    run = Runtime(proj).invoke("g")
    assert run.path[:2] in (["a", "b"], ["b", "a"]) and run.path[2:] == ["a2", "c"]


def test_send_maps_items_in_parallel(proj):
    graph(proj, "g", {
        "state": {"items": {"default": [1, 2, 3]}, "sum": "add"},
        "nodes": {"sq": fn("square", "n", update={"sum": "${result}"})},
        "edges": [{"from": "START", "each": "items", "as": "n", "to": "sq"}, ["sq", "END"]]})
    run = Runtime(proj).invoke("g")
    assert run.state["sq"] == [1, 4, 9] and run.state["sum"] == 14 and run.path == ["sq"] * 3


# ---------------------------------------------------------------- routing
def test_goto_loop(proj):
    graph(proj, "g", {
        "state": {"count": "add", "next": "replace"},
        "nodes": {"inc": fn("one", update={"count": 1}), "decide": fn("decide", "count", update={"next": "${result}"})},
        "edges": [["START", "decide"], {"from": "decide", "goto": "next", "allowed": ["inc"]}, ["inc", "decide"]]})
    run = Runtime(proj).invoke("g")
    assert run.status == "completed" and run.state["count"] == 3 and run.path.count("inc") == 3


def test_recursion_limit(proj):
    graph(proj, "g", {"recursion_limit": 5, "nodes": {"a": fn("one")}, "edges": [["START", "a"], ["a", "a"]]})
    run = Runtime(proj).invoke("g")
    assert run.status == "failed" and "recursion limit 5" in run.error and len(run.path) == 5


def test_route_branches(proj):
    graph(proj, "g", {
        "state": {"x": {"default": 5}},
        "nodes": {"big": fn("one"), "small": fn("one"), "both": fn("one")},
        "edges": [{"from": "START", "route": [{"when": {"path": "x", "gt": 10}, "to": "big"},
                                              {"when": {"path": "x", "gt": 1}, "to": ["small", "both"]},
                                              {"to": "END"}]},
                  ["big", "END"], ["small", "END"], ["both", "END"]]})
    rt = Runtime(proj)
    assert sorted(rt.invoke("g").path) == ["both", "small"]
    assert rt.invoke("g", {"x": 50}).path == ["big"]
    assert rt.invoke("g", {"x": 0}).path == []


# ---------------------------------------------------------------- interrupts
def test_interrupt_with_schema(proj):
    graph(proj, "g", {
        "state": {"topic": {"default": "x"}},
        "nodes": {"ask": {"type": "interrupt", "ask": "Which colour for ${topic}?",
                          "schema": {"type": "object", "required": ["colour"],
                                     "properties": {"colour": {"type": "string"}}}},
                  "use": fn("one", update={"topic": "${ask.colour}"})},
        "edges": [["START", "ask"], ["ask", "use"], ["use", "END"]]})
    rt = Runtime(proj)
    run = rt.invoke("g")
    assert run.status == "interrupted" and run.interrupts[0].value == "Which colour for x?"
    with pytest.raises(YgrError, match="invalid"):
        rt.resume("g", run.thread_id, {"colour": 3})
    done = Runtime(proj).resume("g", run.thread_id, {"colour": "red"})
    assert done.status == "completed" and done.state["topic"] == "red" and done.state["ask"] == {"colour": "red"}
    with pytest.raises(YgrError, match="nothing to resume"):
        rt.resume("g", run.thread_id, 1)


def test_parallel_interrupts_need_answers_by_task(proj):
    graph(proj, "g", {
        "nodes": {"p": {"type": "interrupt", "ask": "p?"}, "q": {"type": "interrupt", "ask": "q?"},
                  "done": fn("one")},
        "edges": [["START", ["p", "q"]], [["p", "q"], "done"], ["done", "END"]]})
    rt = Runtime(proj)
    run = rt.invoke("g")
    assert sorted(i.node for i in run.interrupts) == ["p", "q"]
    with pytest.raises(YgrError, match="2 interrupts"):
        rt.resume("g", run.thread_id, "x")
    ids = {i.node: i.task for i in run.interrupts}
    run = rt.resume("g", run.thread_id, {ids["p"]: "P"})               # answer one, the other keeps waiting
    assert run.status == "interrupted" and [i.node for i in run.interrupts] == ["q"]
    run = rt.resume("g", run.thread_id, "Q")
    assert run.status == "completed" and (run.state["p"], run.state["q"]) == ("P", "Q")


def test_interrupt_before_and_after(proj):
    graph(proj, "g", {"interrupt_before": ["b"], "interrupt_after": ["c"],
                      "nodes": {"a": fn("one"), "b": fn("one"), "c": fn("one"), "d": fn("one")},
                      "edges": [["START", "a"], ["a", "b"], ["b", "c"], ["c", "d"], ["d", "END"]]})
    rt = Runtime(proj)
    run = rt.invoke("g")
    assert run.status == "interrupted" and run.path == ["a"] and run.next == ["b"]
    run = rt.resume("g", run.thread_id)
    assert run.status == "interrupted" and run.path == ["a", "b", "c"] and run.next == ["d"]
    assert rt.resume("g", run.thread_id).path == ["a", "b", "c", "d"]


def test_interrupt_needs_a_checkpointer(proj):
    (proj / "stores" / "local.yaml").unlink()
    graph(proj, "g", {"nodes": {"ask": {"type": "interrupt", "ask": "?"}}})
    with pytest.raises(DefinitionError, match="interrupts, so it needs 'checkpointer"):
        load_project(proj)


# ---------------------------------------------------------------- failures, retries, cache
def test_failed_task_is_retried_alone_on_resume(proj):
    graph(proj, "g", {"nodes": {"a": fn("count_a"), "b": fn("fail_once"), "c": fn("one")},
                      "edges": [["START", ["a", "b"]], [["a", "b"], "c"], ["c", "END"]]})
    rt = Runtime(proj)
    run = rt.invoke("g")
    assert run.status == "failed" and "[b] RuntimeError: boom" in run.error
    run = rt.resume("g", run.thread_id)
    assert run.status == "completed" and run.state["b"] == "recovered"
    assert (proj / "skills" / "count_a" / "calls-a.txt").read_text() == "1"         # a kept its write; not re-run


def test_failed_item_is_retried_alone_after_a_restart(proj):
    """The same with ``each`` tasks and a persistent checkpointer: a new process resumes the thread."""
    graph(proj, "g", {"checkpointer": "local", "state": {"items": {"default": [1, 2, 3]}, "log": "append"},
                      "nodes": {"w": fn("work", "n", update={"log": "${n}"})},
                      "edges": [{"from": "START", "each": "items", "as": "n", "to": "w"}, ["w", "END"]]})
    run = Runtime(proj).invoke("g", thread_id="t")
    assert run.status == "failed" and Runtime(proj).get_state("g", "t").error == "[w] RuntimeError: boom"
    run = Runtime(proj).resume("g", "t")
    assert run.status == "completed" and run.state["w"] == [10, 20, 30] and run.state["log"] == [1, 2, 3]


def test_retry_policy(proj):
    graph(proj, "g", {"nodes": {"f": fn("flaky", retry={"attempts": 3, "backoff": 0})}})
    run = Runtime(proj).invoke("g")
    assert run.status == "completed" and run.state["f"] == "ok"


def test_cache(proj):
    graph(proj, "g", {"state": {"topic": "replace"}, "nodes": {"f": fn("counted", "topic", cache="1h")}})
    rt = Runtime(proj)
    assert rt.invoke("g", {"topic": "x"}).state["f"] == 1
    assert Runtime(proj).invoke("g", {"topic": "x"}).state["f"] == 1   # same input: cached
    assert rt.invoke("g", {"topic": "y"}).state["f"] == 2


# ---------------------------------------------------------------- threads and time travel
def test_thread_keeps_state_across_invocations(proj):
    graph(proj, "g", {"state": {"seen": "append"}, "nodes": {"f": fn("one", update={"seen": "${thread.step}"})}})
    rt = Runtime(proj)
    rt.invoke("g", thread_id="t")
    run = rt.invoke("g", {"seen": "manual"}, thread_id="t")
    first, manual, second = run.state["seen"]
    assert manual == "manual" and second > first                       # earlier state kept, input reduced in


def test_history_replay_and_update_state(proj):
    graph(proj, "g", {"state": {"topic": {"default": "x"}},
                      "nodes": {"ask": {"type": "interrupt", "ask": "?"}, "show": fn("echo", "topic")},
                      "edges": [["START", "ask"], ["ask", "show"], ["show", "END"]]})
    rt = Runtime(proj)
    run = rt.invoke("g", thread_id="t")
    waiting = run.checkpoint_id
    rt.resume("g", "t", "first")
    hist = rt.get_history("g", "t")
    assert hist[0]["status"] == "completed" and hist[-1]["source"] == "input"
    assert [h["id"] for h in hist] == sorted((h["id"] for h in hist), reverse=True)

    fork = rt.invoke("g", thread_id="t", checkpoint_id=waiting)        # time travel: back to the question
    assert fork.status == "interrupted"
    assert any(h["source"] == "fork" and h["parent"] == waiting for h in rt.get_history("g", "t"))
    rt.update_state("g", "t", {"topic": "changed"})
    done = rt.resume("g", "t", "second")
    assert done.state["ask"] == "second" and done.state["show"] == "changed"
    assert rt.get_state("g", "t", waiting).state["topic"] == "x"         # the past is unchanged


def test_update_state_as_node(proj):
    graph(proj, "g", {"nodes": {"ask": {"type": "approve", "ask": "ok?"}, "go": fn("one")},
                      "edges": [["START", "ask"], {"from": "ask", "route": [
                          {"when": {"path": "ask.approved", "eq": True}, "to": "go"}, {"to": "END"}]}, ["go", "END"]]})
    rt = Runtime(proj)
    rt.invoke("g", thread_id="t")
    run = rt.update_state("g", "t", {"ask": {"approved": True, "note": "by hand"}}, as_node="ask")
    assert run.next == ["go"]
    assert rt.resume("g", "t").path == ["ask", "go"]


# ---------------------------------------------------------------- subgraphs
def test_subgraph_with_interrupt(proj):
    graph(proj, "child", {"state": {"topic": "replace"},
                          "nodes": {"confirm": {"type": "approve", "ask": "go with ${topic}?"}, "say": fn("echo", "topic")}})
    graph(proj, "parent", {"state": {"topic": {"default": "plan"}},
                           "nodes": {"sub": {"type": "graph", "graph": "child", "input": {"topic": "${topic}!"}},
                                     "after": fn("one")}})
    rt = Runtime(proj)
    run = rt.invoke("parent")
    assert run.status == "interrupted" and run.interrupts[0].value == "go with plan!?"
    run = rt.resume("parent", run.thread_id, {"approved": True, "note": None})
    assert run.status == "completed" and run.state["sub"]["say"] == "plan!" and run.path == ["sub", "after"]


def test_subgraph_cycle_is_rejected(proj):
    graph(proj, "a", {"nodes": {"x": {"type": "graph", "graph": "b"}}})
    graph(proj, "b", {"nodes": {"y": {"type": "graph", "graph": "a"}}})
    with pytest.raises(DefinitionError, match="cycle"):
        load_project(proj)


# ---------------------------------------------------------------- agents: conversation, memory, streaming
def test_conversation_is_kept_in_the_thread(proj, monkeypatch):
    from ygr.llm import mock as mock_mod
    seen = []
    orig = mock_mod.MockLLM._complete

    def spy(self, system, messages, tools):
        seen.append([m.text for m in messages])
        return orig(self, system, messages, tools)
    monkeypatch.setattr(mock_mod.MockLLM, "_complete", spy)
    mock(proj, {"chat": {"bot": [[{"text": "hello"}], [{"text": "you said hi"}]]}})
    graph(proj, "chat", {"state": {"history": "messages", "msg": "replace"},
                         "nodes": {"bot": {"type": "agent", "model": "fast", "input": "${msg}",
                                           "conversation": "history"}}})
    rt = Runtime(proj)
    rt.invoke("chat", {"msg": "hi"}, thread_id="c")
    run = rt.invoke("chat", {"msg": "what did I say?"}, thread_id="c")
    assert seen[1] == ["hi", "hello", "what did I say?"]
    assert [m["role"] for m in run.state["history"]] == ["user", "assistant"] * 2


def test_long_term_memory(proj):
    mock(proj, {"put": {"bot": [{"tool_use": {"name": "memory_put", "input": {"key": "fav", "value": "blue"}}},
                                {"text": "saved"}]},
                "get": {"bot": [{"tool_use": {"name": "memory_get", "input": {"keys": ["fav"]}}}, {"text": "blue"}]}})
    for name in ("put", "get"):
        graph(proj, name, {"nodes": {"bot": {"type": "agent", "model": "fast", "memory": {"namespace": "users/kim"}}}})
    rt = Runtime(proj)
    rt.invoke("put")
    assert rt.store("local").get_one("memory/users/kim/fav") == "blue"
    run = Runtime(proj).invoke("get")                                    # another graph and process recalls it
    assert run.state["bot"]["tools"][0]["ok"] and run.state["bot"]["tools"][0]["tool"] == "memory_get"


def test_stream_modes(proj):
    mock(proj, {"s": {"bot": [{"text": "a fairly long answer that arrives in several pieces"}]}})
    graph(proj, "s", {"state": {"log": "append"},
                      "nodes": {"pre": fn("one", update={"log": "pre"}), "bot": {"type": "agent", "model": "fast"}}})
    rt = Runtime(proj)
    events = list(rt.stream("s", mode="updates"))
    assert [e["node"] for e in events if e["event"] == "updates"] == ["pre", "bot"]
    assert events[-1]["event"] == "end" and events[-1]["run"].status == "completed"
    tokens = [e["text"] for e in rt.stream("s", mode="messages") if e["event"] == "messages"]
    assert len(tokens) > 1 and "".join(tokens) == "a fairly long answer that arrives in several pieces"
    values = [e for e in rt.stream("s", mode="values") if e["event"] == "values"]
    assert values[-1]["state"]["log"] == ["pre"]
    kinds = {e["event"] for e in rt.stream("s", mode="debug")}
    assert {"superstep", "task", "updates", "values", "checkpoint", "messages"} <= kinds


# ---------------------------------------------------------------- definition checks
@pytest.mark.parametrize("spec, error", [
    ({"nodes": {"a": fn("one")}, "edges": [[["START", "a"], "a"]]}, "START cannot be part of a join"),
    ({"nodes": {"a": fn("one")}, "edges": [{"from": "START", "route": [{"to": "a"}, {"when": {"path": "x", "eq": 1},
                                                                                       "to": "END"}]}, ["a", "END"]]},
     "must be the last"),
    ({"nodes": {"a": fn("one", update={"nope": 1})}}, "'nope' is not a state channel"),
    ({"state": {"h": "append"}, "nodes": {"a": {"type": "agent", "model": "fast", "conversation": "h"}}},
     "reducer 'messages'"),
    ({"nodes": {"a": fn("one")}, "edges": [["START", "a"], {"from": "a", "goto": "x", "allowed": ["zz"]}]},
     "unknown node 'zz'"),
    ({"state": {"a": "replace"}, "nodes": {"a": fn("one")}}, "both a node and a state channel"),
    ({"state": {"x": "nope"}, "nodes": {"a": fn("one")}}, "reducer must be one of"),
    ({"state": {"x": "r.py:longest"}, "nodes": {"a": fn("one")}}, "reducer must be one of"),
    ({"nodes": {"a": fn("one")}, "edges": [{"from": "START", "each": "x", "as": "a", "to": "a"}, ["a", "END"]]},
     "clashes"),
    ({"nodes": {"a": fn("one")}, "edges": [["START", "a"], {"from": "a", "to": "END", "when": {"path": "x"}}]},
     "a condition on data goes in 'route'"),
    ({"vars": {"x": 1}, "nodes": {"a": fn("one")}}, "unknown key.*vars"),
])
def test_definition_errors(proj, spec, error):
    graph(proj, "bad", spec)
    with pytest.raises(DefinitionError, match=error):
        load_project(proj)


def test_cache_needs_a_store(proj):
    (proj / "stores" / "local.yaml").unlink()
    graph(proj, "g", {"nodes": {"f": fn("one", cache="1h")}})
    with pytest.raises(DefinitionError, match="node caching"):
        load_project(proj)


def test_without_a_store_the_graph_still_runs(proj):
    (proj / "stores" / "local.yaml").unlink()
    graph(proj, "g", {"nodes": {"a": fn("one")}})
    assert Runtime(proj).invoke("g").status == "completed"
