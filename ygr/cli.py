"""Command line.

    ygr validate | list                         check definitions / list graphs
    ygr draw GRAPH                              Mermaid diagram
    ygr run GRAPH [--input k=v ...] [--input-json JSON] [--thread ID] [--stream MODE] [--dry-run]
    ygr resume GRAPH THREAD [--value JSON]      answer an interrupt (or retry a failed thread)
    ygr approve|reject GRAPH THREAD [--note T]  shortcut for approve nodes
    ygr state GRAPH THREAD [--checkpoint ID]    current (or past) state
    ygr history GRAPH THREAD                    checkpoints, newest first
    ygr replay GRAPH THREAD CHECKPOINT          continue from a past checkpoint (fork)
    ygr update GRAPH THREAD --values JSON [--as-node NODE] [--checkpoint ID]

Common: -C DIR (project folder, default .), -v. Running commands: --model ALIAS, --mock FILE, --json.
--stream values|updates|messages|debug prints events as JSON lines while the graph runs.
Exit codes: 0 completed or interrupted, 1 failed, 2 definition error.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .errors import DefinitionError, YgrError
from .project import load_project
from .runtime import STREAM_MODES, Runtime


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ygr", description="Run LangGraph-style graphs defined in YAML.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-C", "--project", default=".", help="project directory (default: current directory)")
    common.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    running = argparse.ArgumentParser(add_help=False)
    running.add_argument("--model", metavar="ALIAS", help="override the model alias of every agent node")
    running.add_argument("--mock", metavar="FILE", help="use a scripted mock model instead of a real LLM")
    running.add_argument("--stream", choices=STREAM_MODES, help="print events as JSON lines")
    running.add_argument("--json", action="store_true", help="print the whole result as JSON")
    thread = argparse.ArgumentParser(add_help=False)
    thread.add_argument("graph")
    thread.add_argument("thread")

    sub.add_parser("validate", parents=[common], help="load and check all definitions")
    sub.add_parser("list", parents=[common], help="list graphs")
    sub.add_parser("draw", parents=[common], help="print a Mermaid diagram").add_argument("graph")
    r = sub.add_parser("run", parents=[common, running], help="invoke a graph")
    r.add_argument("graph")
    r.add_argument("--input", action="append", default=[], metavar="K=V", help="initial value of a state channel")
    r.add_argument("--input-json", metavar="JSON", help="initial state as a JSON object")
    r.add_argument("--thread", help="continue this thread (default: a new one)")
    r.add_argument("--dry-run", action="store_true", help="send no notifications, record no cooldowns")
    s = sub.add_parser("resume", parents=[common, running, thread], help="answer an interrupt / retry")
    s.add_argument("--value", metavar="JSON", help="the resume value (JSON; plain text is taken as a string)")
    for name in ("approve", "reject"):
        sub.add_parser(name, parents=[common, running, thread],
                       help=f"{name} at an approve node").add_argument("--note")
    st = sub.add_parser("state", parents=[common, thread], help="print a thread's state")
    st.add_argument("--checkpoint")
    sub.add_parser("history", parents=[common, thread], help="list a thread's checkpoints")
    rp = sub.add_parser("replay", parents=[common, running, thread], help="continue from a past checkpoint")
    rp.add_argument("checkpoint")
    u = sub.add_parser("update", parents=[common, thread], help="write to a thread's state")
    u.add_argument("--values", required=True, metavar="JSON")
    u.add_argument("--as-node", metavar="NODE")
    u.add_argument("--checkpoint")
    return ap


def _json_arg(text: str | None, what: str):
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if what == "value":
            return text
        raise YgrError(f"--{what} must be JSON")


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(message)s", stream=sys.stderr)
    for noisy in ("botocore", "boto3", "urllib3", "httpx", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        project = load_project(a.project)
        if a.cmd == "validate":
            print(f"OK  graphs={list(project.graphs)}  tools={list(project.functions)}  mcp={list(project.mcp)}  "
                  f"notify={list(project.notify)}  stores={list(project.stores)}  judges={list(project.judges)}  "
                  f"models={list(project.models)}")
            return 0
        if a.cmd == "list":
            for g in project.graphs.values():
                print(f"{g.name:16} schedule={g.schedule or '-':22} "
                      f"{', '.join(f'{n.id}({n.type})' for n in g.nodes.values())}")
            return 0
        rt = Runtime(project)
        if a.cmd == "draw":
            print(rt.graph(a.graph).mermaid())
            return 0
        if a.cmd == "state":
            run = rt.get_state(a.graph, a.thread, a.checkpoint)
            print(json.dumps(run.to_dict(), ensure_ascii=False, indent=2, default=str))
            return 0
        if a.cmd == "history":
            for c in rt.get_history(a.graph, a.thread):
                print(f"{c['id']}  step={c['step']:<3} {c['status']:11} source={c['source']:6} "
                      f"parent={c.get('parent') or '-':6} next={','.join(c['next']) or '-'}")
            return 0
        if a.cmd == "update":
            run = rt.update_state(a.graph, a.thread, _json_arg(a.values, "values"), as_node=a.as_node,
                                  checkpoint_id=a.checkpoint)
            print(json.dumps({"checkpoint": run.checkpoint_id, "status": run.status, "next": run.next},
                             ensure_ascii=False))
            return 0

        opts = {"model": a.model, "mock": a.mock}
        if a.cmd == "run":
            data = dict(_json_arg(a.input_json, "input-json") or {})
            for kv in a.input:
                if "=" not in kv:
                    raise YgrError("--input expects K=V")
                k, v = kv.split("=", 1)
                data[k] = _json_arg(v, "value")
            call = dict(input=data, thread_id=a.thread, dry_run=a.dry_run, **opts)
        elif a.cmd == "replay":
            call = dict(thread_id=a.thread, checkpoint_id=a.checkpoint, **opts)
        else:
            value = {"approved": a.cmd == "approve", "note": a.note} if a.cmd in ("approve", "reject") \
                else _json_arg(a.value, "value")
            call = dict(thread_id=a.thread, resume=value, **opts)
        run = _go(rt, a.graph, call, a.stream)
    except DefinitionError as e:
        print(f"definition error: {e}", file=sys.stderr)
        return 2
    except YgrError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if a.json:
        print(json.dumps(run.to_dict(), ensure_ascii=False, indent=2, default=str))
    else:
        summary = {"status": run.status, "thread": run.thread_id, "checkpoint": run.checkpoint_id,
                   "path": run.path, "state": {k: _brief(v) for k, v in run.state.items()}}
        if run.interrupts:
            summary["interrupts"] = [{"node": i.node, "task": i.task, "ask": i.value} for i in run.interrupts]
        if run.error:
            summary["error"] = run.error
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 1 if run.status == "failed" else 0


def _go(rt: Runtime, graph: str, call: dict, mode: str | None):
    if not mode:
        if "resume" in call:
            return rt.resume(graph, call.pop("thread_id"), call.pop("resume"), **call)
        return rt.invoke(graph, call.pop("input", None), **call)
    run = None
    for ev in rt.stream(graph, call.pop("input", None), mode=mode, **call):
        if ev["event"] == "end" and "run" in ev:
            run = ev["run"]
        elif ev["event"] == "messages":
            print(ev["text"], end="", file=sys.stderr, flush=True)
        else:
            print(json.dumps(ev, ensure_ascii=False, default=str), flush=True)
    return run


def _brief(v):
    """What a person wants to see per channel: a verdict, an answer, or delivery status."""
    if isinstance(v, dict):
        if "passed" in v and "reason" in v:
            return {"passed": v["passed"], "reason": v["reason"]}
        if "channels" in v and "ok" in v:
            return {"ok": v["ok"], "channels": [d["channel"] for d in v["channels"]]}
        if "output" in v and "turns" in v:
            return v["output"] if v["output"] is not None else v.get("text")
    return v


if __name__ == "__main__":
    sys.exit(main())
