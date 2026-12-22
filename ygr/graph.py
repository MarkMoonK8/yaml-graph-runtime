"""Runs a YAML-defined graph on LangGraph.

The YAML is translated into a LangGraph ``StateGraph`` and LangGraph does the rest: parallel
supersteps, joins, reducers, Send, retries, checkpoints, interrupts, replay and subgraphs.

    YAML                          LangGraph
    state: {x: append}            a state key with a reducer
    nodes                         add_node(..., retry_policy)
    [a, b] / [[a, b], c]          add_edge("a", "b") / add_edge(["a", "b"], "c")
    {from, route} / {from, goto}  add_conditional_edges
    {from, each, to}              add_conditional_edges returning Send
    {from, to, when, once}        add_conditional_edges (ygr.choice)
    type: interrupt | approve     interrupt() / Command(resume=...)
    type: graph                   a compiled subgraph called from the node
    interrupt_before / _after     compile(interrupt_before=..., interrupt_after=...)

A node's result is kept under the node's name (for an ``each`` target, the list of results in
item order); ``update:`` writes to declared channels as well.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Any, Callable, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph import graph as lg
from langgraph.errors import GraphBubbleUp, GraphRecursionError, InvalidUpdateError
from langgraph.types import Command as LgCommand
from langgraph.types import RetryPolicy, Send

from . import choice, reducers
from .errors import YgrError
from .expr import check, get_path, render
from .llm import Usage
from .nodes import Call, Command, NodeRunner
from .project import END, START, Edge, Graph, GraphNode, InterruptNode, Node
from .schema import validate

if TYPE_CHECKING:
    from .runtime import Runtime

log = logging.getLogger("ygr")
Emit = Callable[[dict], None]

# State keys the engine adds next to the declared channels ('.' and ':' cannot appear in YAML names).
PATH, USAGE, DRY_RUN, EACH = "ygr.path", "ygr.usage", "ygr.dry_run", "ygr.each"


# ---------------------------------------------------------------- public types
@dataclass
class Interrupt:
    task: str                      # interrupt id: the key when several interrupts wait at once
    node: str
    value: Any                     # what the node asks (rendered ``ask``)
    schema: dict | None = None     # shape the resume value must have


@dataclass
class Run:
    """The outcome of one invocation: the thread's state after it."""
    graph: str
    thread_id: str
    status: str                    # completed | interrupted | failed
    state: dict
    checkpoint_id: str
    next: list[str]                # nodes that would run next
    interrupts: list[Interrupt] = field(default_factory=list)
    path: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usage"] = self.usage.to_dict()
        return d


# ---------------------------------------------------------------- executor
class Executor:
    def __init__(self, runtime: "Runtime", graph: Graph, *, model: str | None = None, mock=None,
                 emit: Emit | None = None, dry_run: bool = False, checkpointer=None,
                 namespace: tuple[str, ...] = ()):
        self.rt, self.g, self.dry_run, self.namespace = runtime, graph, dry_run, namespace
        self.model, self.mock = model, mock
        self._emit_fn, self._emit_lock = emit, threading.Lock()
        self.reducers = {c.name: reducers.BUILTIN[c.reducer] for c in graph.channels.values()}
        self.nodes = NodeRunner(runtime, graph, model, mock, self._event, streaming=emit is not None)
        self.app = self._compile(checkpointer)

    # ------------------------------------------------------------ YAML -> LangGraph
    def _compile(self, checkpointer):
        keys: dict[str, Any] = {name: Annotated[Any, fn] for name, fn in self.reducers.items()}
        keys.update({_result(n): Annotated[Any, _gather] for n in self.g.nodes})
        keys.update({PATH: Annotated[list, reducers.append], USAGE: Annotated[Any, _add_usage],
                     DRY_RUN: Annotated[Any, reducers.replace]})
        b = lg.StateGraph(TypedDict("State", keys))
        for node in self.g.nodes.values():
            r = node.retry
            b.add_node(node.id, self._node(node), retry_policy=RetryPolicy(
                max_attempts=r.attempts, initial_interval=r.backoff, max_interval=r.max_backoff,
                jitter=False, retry_on=Exception) if r else None)
        for i, e in enumerate(self.g.edges):
            if e.kind == "static":
                src = [_name(s) for s in e.sources]
                b.add_edge(src if len(src) > 1 else src[0], _name(e.targets[0]))
            else:
                targets = e.possible_targets() | ({END} if e.kind == "goto" else set())
                b.add_conditional_edges(_name(e.source), self._branch(e, i), [_name(t) for t in targets])
        return b.compile(checkpointer=checkpointer, name=self.g.name,
                         interrupt_before=list(self.g.interrupt_before) or None,
                         interrupt_after=list(self.g.interrupt_after) or None)

    def _node(self, node: Node):
        def run(state, config: RunnableConfig):
            each = state.get(EACH)
            ctx = self._ctx(state, config)
            visit = (state.get(PATH) or []).count(node.id) + (each["index"] if each else 0) + 1
            call = Call(ctx, config["metadata"].get("langgraph_checkpoint_ns", node.id), visit,
                        bool(state.get(DRY_RUN)))
            self._event("task", node=node.id, task=call.task, item=each["item"] if each else None)
            log.info("[%s] %s%s", self.g.name, node.id, f" [{each['index']}]" if each else "")
            try:
                if isinstance(node, GraphNode):
                    (value, usage), cached = self._subgraph(node, call, config), False
                    command = Command(result=value)
                else:
                    command, usage, cached = self.nodes.run(node, call)
                updates = self._updates(node, ctx, command)
                self._remember(node, ctx, call.dry_run)
            except GraphBubbleUp:                       # an interrupt, not an error
                raise
            except Exception as e:  # noqa: BLE001 - say which node failed
                raise YgrError(f"[{node.id}] {_message(e)}") from e
            self._event("updates", node=node.id, task=call.task, result=command.result, update=dict(updates),
                        cached=cached)
            result = {"step": _step(config), "value": [command.result]} if each else {"value": command.result}
            return LgCommand(update=[(_result(node.id), result), *updates, (PATH, [node.id]),
                                     (USAGE, usage.to_dict())])
        return run

    def _updates(self, node: Node, ctx: dict, command: Command) -> list[tuple[str, Any]]:
        for k in command.update or {}:
            if k not in self.g.channels:
                raise YgrError(f"returned an update for '{k}', which is not a state channel")
        local = {**ctx, "result": command.result}
        return list((command.update or {}).items()) + [(k, render(v, local)) for k, v in node.update.items()]

    def _subgraph(self, node: GraphNode, call: Call, config: RunnableConfig) -> tuple[Any, Usage]:
        """Called with the node's config, so LangGraph keeps the child's checkpoints in the parent's thread
        and an interrupt inside the child pauses the parent."""
        child = Executor(self.rt, self.rt.graph(node.graph), model=self.model, mock=self.mock, emit=self._emit_fn,
                         namespace=self.namespace + (f"{node.id}:{call.visit}",))
        out = child.app.invoke(child._start(render(node.input, call.ctx), call.dry_run),
                               {**config, **child._limits()})
        return child._state(out), Usage(**(out.get(USAGE) or {}))

    def _take(self, e: Edge, ctx: dict) -> bool:
        result = ctx.get(e.source)
        if not choice.chosen(e, result):
            return False
        if e.once and not choice.fresh(self.g.name, e, result, self.rt.store(self.g.store))[0]:
            log.info("  %s -> %s: not taken, already done within %ds", e.source, e.targets[0], e.once)
            return False
        return True

    def _remember(self, node: Node, ctx: dict, dry_run: bool) -> None:
        """The node worked: start the period of the ``once`` edges that led to it."""
        for e in self.g.edges:
            if e.once and not dry_run and e.targets[0] == node.id and choice.chosen(e, ctx.get(e.source)):
                store = self.rt.store(self.g.store)
                choice.remember(choice.fresh(self.g.name, e, ctx.get(e.source), store)[1], e, store)

    def _branch(self, e: Edge, index: int):
        def route(state, config: RunnableConfig):
            ctx = self._ctx(state, config)
            if e.kind == "send":
                items = get_path(ctx, e.each)
                if items is not None and not isinstance(items, list):
                    raise YgrError(f"edge {e.source} -> {e.targets[0]} (each {e.each}): expected a list, "
                                   f"got {type(items).__name__}")
                return [Send(e.targets[0], {**state, EACH: {"as": e.alias, "item": item, "index": i}})
                        for i, item in enumerate(items or [])]
            if e.kind == "route":
                hit = next((r for r in e.routes if r.when is None or check(r.when, ctx)), None)
                return [_name(t) for t in hit.targets] if hit else []
            if e.kind == "when":
                return e.targets if self._take(e, ctx) else []
            value = get_path(ctx, e.goto)              # goto
            names = [str(v) for v in (value if isinstance(value, list) else [value]) if v not in (None, "")]
            bad = [n for n in names if n != END and n not in e.allowed]
            if bad:
                raise YgrError(f"goto from '{e.source}': {', '.join(bad)} is not allowed "
                               f"(allowed: {', '.join(e.allowed)})")
            return [_name(n) for n in names]
        route.__name__ = f"{e.kind}_{index}"           # branch names are unique per source
        return route

    # ------------------------------------------------------------ entry points
    def invoke(self, input: dict | None = None, thread_id: str | None = None,
               checkpoint_id: str | None = None) -> Run:
        """Start a thread; give an existing ``thread_id`` to continue it with new input (state is
        kept, input goes through the reducers); add ``checkpoint_id`` without input to replay
        from that point in its history (a fork)."""
        thread_id = thread_id or uuid.uuid4().hex[:12]
        input = dict(input or {})
        for k in input:
            if k not in self.g.channels:
                raise YgrError(f"graph '{self.g.name}': input '{k}' is not a state channel "
                               f"(channels: {', '.join(self.g.channels) or 'none'})")
        config = self._config(thread_id, checkpoint_id)
        snap = self.app.get_state(config)
        if snap.created_at is None:
            if checkpoint_id:
                raise YgrError(f"thread '{thread_id}' has no checkpoint {checkpoint_id}")
            start = self._start(input, self.dry_run)
        elif checkpoint_id and not input:
            log.info("[%s] thread %s: replay from checkpoint %s", self.g.name, thread_id, checkpoint_id)
            return self._drive(None, config)
        else:
            run = self._as_run(snap)
            if run.status == "interrupted" and not checkpoint_id:
                raise YgrError(f"thread '{thread_id}' is waiting at {', '.join(run.next)}; resume it instead")
            start = {**input, DRY_RUN: self.dry_run}
        log.info("[%s] thread %s: start%s", self.g.name, thread_id, " (dry-run)" if self.dry_run else "")
        return self._drive(start, config)

    def resume(self, thread_id: str, value: Any = None) -> Run:
        """Continue an interrupted or failed thread. ``value`` answers the interrupt: one value
        when a single task waits, else ``{task_id: value}``."""
        run = self.state(thread_id)
        if run.status not in ("interrupted", "failed"):
            raise YgrError(f"thread '{thread_id}' is {run.status}; nothing to resume")
        command = None                                 # retry what failed / pass interrupt_before or _after
        asked = [i for i in run.interrupts if i.task]
        if run.status == "interrupted" and asked:
            ids = [i.task for i in asked]
            if len(ids) == 1:
                answers = {ids[0]: value}
            elif isinstance(value, dict) and value and set(value) <= set(ids):
                answers = value
            else:
                raise YgrError(f"{len(ids)} interrupts are waiting ({', '.join(ids)}); "
                               f"resume with {{task_id: value}}")
            for i in asked:
                if i.task in answers:
                    _check_answer(i.node, answers[i.task], i.schema)
            command = LgCommand(resume=answers)
        elif value is not None and len(run.next) == 1 and isinstance(self.g.nodes[run.next[0]], InterruptNode):
            node = self.g.nodes[run.next[0]]           # after update_state the question has not been asked again
            _check_answer(node.id, value, node.schema)
            command = LgCommand(resume=value)
        log.info("[%s] thread %s: resume", self.g.name, thread_id)
        return self._drive(command, self._config(thread_id))

    def update_state(self, thread_id: str, values: dict, as_node: str | None = None,
                     checkpoint_id: str | None = None) -> Run:
        """Write ``values`` into the state through the reducers, as a new checkpoint. With
        ``as_node`` the writes count as that node's and the next tasks are what would follow it.
        With ``checkpoint_id`` the update forks from that point in history."""
        self.state(thread_id, checkpoint_id)           # must exist
        for k in values:
            if k not in self.g.channels and k not in self.g.nodes:
                raise YgrError(f"'{k}' is neither a state channel nor a node")
        if as_node is not None and as_node not in self.g.nodes:
            raise YgrError(f"unknown node '{as_node}'")
        writes = {(k if k in self.g.channels else _result(k)): (v if k in self.g.channels else {"value": v})
                  for k, v in values.items()}
        if as_node:
            writes[PATH] = [as_node]
        try:
            self.app.update_state(self._config(thread_id, checkpoint_id), writes, as_node=as_node)
        except InvalidUpdateError as e:
            raise YgrError(f"{e} (name the node with as_node)") from e
        return self.state(thread_id)

    def state(self, thread_id: str, checkpoint_id: str | None = None) -> Run:
        snap = self.app.get_state(self._config(thread_id, checkpoint_id))
        if snap.created_at is None:
            what = f"checkpoint {checkpoint_id} of thread" if checkpoint_id else "thread"
            raise YgrError(f"graph '{self.g.name}' has no {what} '{thread_id}'")
        return self._as_run(snap)

    def history(self, thread_id: str) -> list[dict]:
        """Every checkpoint of the thread, newest first."""
        out = []
        for snap in self.app.get_state_history(self._config(thread_id)):
            run, parent = self._as_run(snap), snap.parent_config
            out.append({"id": run.checkpoint_id, "step": snap.metadata.get("step"), "status": run.status,
                        "source": snap.metadata.get("source"), "next": run.next, "state": run.state,
                        "parent": parent["configurable"]["checkpoint_id"] if parent else None, "ts": snap.created_at})
        return out

    # ------------------------------------------------------------ running
    def _limits(self) -> dict:
        return {"recursion_limit": self.g.recursion_limit, "max_concurrency": self.g.max_concurrency}

    def _config(self, thread_id: str, checkpoint_id: str | None = None) -> RunnableConfig:
        where = {"thread_id": thread_id, "checkpoint_ns": ""}
        if checkpoint_id:
            where["checkpoint_id"] = checkpoint_id
        return {"configurable": where, **self._limits()}

    def _start(self, input: dict, dry_run: bool) -> dict:
        """The first write of a new thread: defaults, with the input reduced into them."""
        state = {c.name: json.loads(json.dumps(c.default)) if isinstance(c.default, (dict, list)) else c.default
                 for c in self.g.channels.values()}
        for k, v in input.items():
            if k not in self.g.channels:
                raise YgrError(f"graph '{self.g.name}': input '{k}' is not a state channel")
            state[k] = self.reducers[k](state[k], v)
        return {**state, DRY_RUN: dry_run}

    def _drive(self, input: Any, config: RunnableConfig) -> Run:
        thread, error = config["configurable"]["thread_id"], None
        try:
            for mode, data in self.app.stream(input, config, stream_mode=["values", "checkpoints"], durability="sync"):
                if not self._emit_fn:
                    continue
                if mode == "values":
                    if "__interrupt__" not in data:
                        self._event("values", state=self._state(data))
                else:
                    step, upcoming = data["metadata"].get("step"), list(data["next"])
                    self._event("checkpoint", checkpoint=data["config"]["configurable"]["checkpoint_id"],
                                step=step, next=upcoming)
                    if upcoming and upcoming != [lg.START]:
                        self._event("superstep", step=step + 1, tasks=upcoming)
        except GraphRecursionError:
            error = (f"recursion limit {self.g.recursion_limit} reached without finishing "
                     f"(raise 'recursion_limit' if the graph loops on purpose)")
        except Exception as e:  # noqa: BLE001 - the thread keeps its checkpoint; resume retries
            error = _message(e)
        run = self._as_run(self.app.get_state(self._config(thread)), error)
        if run.status == "failed":
            log.error("[%s] thread %s failed: %s", self.g.name, thread, run.error)
        elif run.status == "interrupted":
            log.info("[%s] thread %s: interrupted at %s", self.g.name, thread, ", ".join(i.node for i in run.interrupts))
            self._event("interrupt", interrupts=[asdict(i) for i in run.interrupts])
        else:
            log.info("[%s] thread %s: completed", self.g.name, thread)
        self._event("end", status=run.status, error=run.error)
        return run

    def _as_run(self, snap, error: str | None = None) -> Run:
        values = snap.values or {}
        waiting = [t for t in snap.tasks if t.result is None and t.name != lg.START]
        interrupts = [Interrupt(i.id, t.name, i.value, i.response_schema) for t in waiting for i in t.interrupts]
        errors = [_saved_error(t.error) for t in waiting if t.error is not None]
        upcoming = list(dict.fromkeys(t.name for t in waiting))
        if error or errors:
            status = "failed"
        elif upcoming:
            status = "interrupted"                     # a question, or interrupt_before / interrupt_after
            interrupts = interrupts or [Interrupt("", n, {"before": n}) for n in upcoming]
        else:
            status = "completed"
        where = snap.config["configurable"]
        return Run(graph=self.g.name, thread_id=where["thread_id"], status=status, state=self._state(values),
                   checkpoint_id=where.get("checkpoint_id"), next=upcoming, interrupts=interrupts,
                   path=list(values.get(PATH) or []), usage=Usage(**(values.get(USAGE) or {})),
                   error=error or (errors[0] if errors else None), dry_run=bool(values.get(DRY_RUN)))

    # ------------------------------------------------------------ state
    def _state(self, values: dict) -> dict:
        """The state as YAML names see it: channels, and node results under the node's name."""
        out = {c: values[c] for c in self.g.channels if c in values}
        out.update({n: values[_result(n)]["value"] for n in self.g.nodes if values.get(_result(n))})
        return out

    def _ctx(self, values: dict, config: RunnableConfig) -> dict:
        now = datetime.now(timezone.utc)
        ctx = {**self._state(values),
               "thread": {"id": config["configurable"]["thread_id"], "step": _step(config)},
               "now": {"iso": now.isoformat(timespec="seconds"), "date": now.date().isoformat(),
                       "epoch": int(now.timestamp())}}
        if each := values.get(EACH):
            ctx[each["as"]] = each["item"]
        return ctx

    def _event(self, kind: str, **data) -> None:
        if self._emit_fn:
            with self._emit_lock:
                self._emit_fn({"event": kind, "graph": self.g.name, "ns": list(self.namespace), **data})


# ---------------------------------------------------------------- helpers
def _name(node: str) -> str:
    return {START: lg.START, END: lg.END}.get(node, node)


def _result(node: str) -> str:
    """The state key of a node's result (LangGraph does not allow a key named like a node)."""
    return f"result:{node}"


def _gather(current: Any, new: dict) -> dict:
    """Reducer of node results: the newest wins, except that the tasks of one ``each`` step collect."""
    if "step" in new and current and current.get("step") == new["step"]:
        return {"step": new["step"], "value": current["value"] + new["value"]}
    return new


def _add_usage(current: Any, new: dict) -> dict:
    return (Usage(**(current or {})) + Usage(**new)).to_dict()


def _step(config: RunnableConfig) -> int:
    return config["metadata"].get("langgraph_step", 0)


def _message(e: BaseException) -> str:
    return str(e) if isinstance(e, YgrError) else f"{type(e).__name__}: {e}"


def _saved_error(error: Any) -> str:
    """A checkpointed error may come back as its repr."""
    m = re.fullmatch(r"YgrError\((['\"])(.*)\1\)", str(error), re.S)
    return m.group(2) if m else str(error)


def _check_answer(node: str, value: Any, schema: dict | None) -> None:
    problems = validate(value, schema) if schema else None
    if problems:
        raise YgrError(f"resume value for '{node}' is invalid: {problems[:5]}")
