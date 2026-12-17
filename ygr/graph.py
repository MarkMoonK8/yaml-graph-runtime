"""Graph executor: LangGraph's Pregel loop over a YAML-defined graph.

One invocation runs supersteps until no task is left, a node interrupts, or the recursion
limit is hit:

    1. run every task of the superstep in parallel; each reads the state as it was when the
       superstep began
    2. apply all their writes through the channel reducers, in task order
    3. schedule the next tasks from the edges of the nodes that just ran:
         static edge        the target
         join [a, b] -> c   c, once every source has run since c was last triggered
         route              the targets of the first branch whose condition holds
         each (Send)        one task of the target per item of a list, the item bound by name
         goto               the node(s) named by a value in the state
    4. save a checkpoint

A node's result is written to the channel of its own name (for tasks started by ``each``, the
list of results in item order); ``update:`` writes to declared channels as well.

An interrupt (an ``interrupt``/``approve`` node, or ``interrupt_before``/``interrupt_after``)
saves the checkpoint, including the writes of tasks that did finish, and returns. Resuming
re-runs only the interrupted tasks, giving each its resume value. A failed task works the
same way: resuming the thread retries only what failed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable

from . import reducers
from .agent import run_agent
from .checkpoint import Checkpointer
from .errors import AgentError, DefinitionError, YgrError
from .expr import check, get_path, render
from .judge import cooldown_key, evaluate, parse_output
from .llm import Usage
from .project import (END, START, AgentNode, Edge, FunctionNode, Graph, GraphNode, InterruptNode, JudgeNode,
                      Node, NotifyNode, ToolNode)
from .schema import validate

if TYPE_CHECKING:
    from .runtime import Runtime

log = logging.getLogger("ygr")
Emit = Callable[[dict], None]


# ---------------------------------------------------------------- public types
@dataclass
class Command:
    """What a function node may return instead of a plain value.

    result  stored in the node's own channel
    update  writes to declared channels (through their reducers)
    """
    result: Any = None
    update: dict = field(default_factory=dict)


@dataclass
class Interrupt:
    task: str                      # task id: the key when several interrupts wait at once
    node: str
    value: Any                     # what the node asks (rendered ``ask``, or a subgraph's interrupts)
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


@dataclass
class _Task:
    id: str
    node: str
    item: Any = None
    alias: str | None = None       # set for tasks started by ``each``
    index: int = 0                 # position among this node's tasks in the superstep
    visit: int = 1                 # how many times the node has been scheduled in the thread


class _Paused(Exception):
    def __init__(self, value: Any, schema: dict | None = None):
        super().__init__("interrupted")
        self.value, self.schema = value, schema


class _NoAnswer:
    def __repr__(self):
        return "<no answer>"


_NO = _NoAnswer()


# ---------------------------------------------------------------- executor
class Executor:
    def __init__(self, runtime: "Runtime", graph: Graph, *, model: str | None = None, mock=None,
                 emit: Emit | None = None, dry_run: bool = False, checkpointer: Checkpointer | None = None,
                 namespace: tuple[str, ...] = ()):
        self.rt, self.g = runtime, graph
        self.model, self.mock, self.dry_run = model, mock, dry_run
        self.namespace = namespace
        self._emit_fn = emit
        self._emit_lock = threading.Lock()
        self.cp = checkpointer or Checkpointer(runtime.store(graph.checkpointer), graph.ttl)
        self.reducers = {c.name: reducers.resolve(c.reducer, runtime.function) for c in graph.channels.values()}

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
        prev = self.cp.get(self.g.name, thread_id, checkpoint_id)
        if checkpoint_id and prev is None:
            raise YgrError(f"thread '{thread_id}' has no checkpoint {checkpoint_id}")
        if prev and checkpoint_id and not input:
            log.info("[%s] thread %s: replay from checkpoint %s", self.g.name, thread_id, checkpoint_id)
            self.dry_run = self.dry_run or bool(prev.get("dry_run"))
            ck = self._fork(prev)
            return self._loop(self._save(ck), resume=None)
        if prev and prev["status"] == "interrupted" and not checkpoint_id:
            raise YgrError(f"thread '{thread_id}' is waiting at {', '.join(prev['next'])}; resume it instead")

        if prev:
            state, path, step, usage = prev["state"], prev["path"], prev["step"], prev.get("usage") or {}
        else:
            state = {c.name: _copy(c.default) for c in self.g.channels.values()}
            path, step, usage = [], -1, {}
        ck = {"thread": thread_id, "graph": self.g.name, "parent": prev["id"] if prev else None,
              "step": step + 1, "state": self._apply(state, list(input.items())), "tasks": [], "next": [],
              "barriers": {}, "pending": {}, "interrupts": [], "skip_before": False, "path": path,
              "usage": usage, "status": "running", "source": "input", "error": None, "dry_run": self.dry_run}
        self._set_tasks(ck, self._schedule(ck, [START]))
        log.info("[%s] thread %s: start%s", self.g.name, thread_id, " (dry-run)" if self.dry_run else "")
        return self._loop(self._save(ck), resume=None)

    def resume(self, thread_id: str, value: Any = None) -> Run:
        """Continue an interrupted or failed thread. ``value`` answers the interrupt: one value
        when a single task waits, else ``{task_id: value}``."""
        ck = self._load(thread_id)
        if ck["status"] not in ("interrupted", "failed"):
            raise YgrError(f"thread '{thread_id}' is {ck['status']}; nothing to resume")
        self.dry_run = self.dry_run or bool(ck.get("dry_run"))
        answers: dict = {}
        if ck["status"] == "interrupted":
            ids = [i["task"] for i in ck["interrupts"]]
            if len(ids) == 1:
                answers = {ids[0]: value}
            elif isinstance(value, dict) and set(value) <= set(ids):
                answers = value
            else:
                raise YgrError(f"{len(ids)} interrupts are waiting ({', '.join(ids)}); "
                               f"resume with {{task_id: value}}")
            for i in ck["interrupts"]:
                if i["task"] in answers and i.get("schema"):
                    problems = validate(answers[i["task"]], i["schema"])
                    if problems:
                        raise YgrError(f"resume value for '{i['node']}' is invalid: {problems[:5]}")
        log.info("[%s] thread %s: resume", self.g.name, thread_id)
        ck["error"] = None
        return self._loop(ck, resume=answers)

    def update_state(self, thread_id: str, values: dict, as_node: str | None = None,
                     checkpoint_id: str | None = None) -> Run:
        """Write ``values`` into the state through the reducers, as a new checkpoint. With
        ``as_node`` the writes count as that node's and the next tasks are what would follow it.
        With ``checkpoint_id`` the update forks from that point in history."""
        ck = self._load(thread_id, checkpoint_id)
        for k in values:
            if k not in self.g.channels and k not in self.g.nodes:
                raise YgrError(f"'{k}' is neither a state channel nor a node")
        if as_node is not None and as_node not in self.g.nodes:
            raise YgrError(f"unknown node '{as_node}'")
        ck = self._fork(ck) if checkpoint_id else ck
        ck["source"] = "update"
        ck["state"] = self._apply(ck["state"], list(values.items()))
        if as_node:
            ck["path"] = ck["path"] + [as_node]
            ck["pending"], ck["interrupts"], ck["skip_before"] = {}, [], False
            self._set_tasks(ck, self._schedule(ck, [as_node]))
            ck["status"] = "interrupted" if ck["tasks"] else "completed"
            if ck["tasks"]:
                ck["interrupts"] = [asdict(Interrupt(f"update:{as_node}", as_node, {"updated": as_node}))]
                ck["skip_before"] = True
        return self._as_run(self._save(ck))

    def state(self, thread_id: str, checkpoint_id: str | None = None) -> Run:
        return self._as_run(self._load(thread_id, checkpoint_id))

    def history(self, thread_id: str) -> list[dict]:
        return self.cp.history(self.g.name, thread_id)

    # ------------------------------------------------------------ the loop
    def _loop(self, ck: dict, resume: dict | None) -> Run:
        steps = 0
        try:
            while ck["tasks"]:
                tasks = [_Task(**t) for t in ck["tasks"]]
                if steps >= self.g.recursion_limit:
                    raise YgrError(f"recursion limit {self.g.recursion_limit} reached without finishing "
                                   f"(raise 'recursion_limit' if the graph loops on purpose)")
                before = [t for t in tasks if t.node in self.g.interrupt_before]
                if before and not ck["skip_before"] and resume is None:
                    ck["interrupts"] = [asdict(Interrupt(t.id, t.node, {"before": t.node})) for t in before]
                    return self._pause(ck)
                ck["skip_before"] = False
                ck["status"] = "running"

                self._event("superstep", step=ck["step"], tasks=[t.node for t in tasks])
                done, paused, failed = self._run_tasks(ck, tasks, resume or {})
                resume = None
                ck["pending"].update(done)
                if failed:
                    raise failed
                if paused:
                    ck["interrupts"] = [asdict(i) for i in paused]
                    return self._pause(ck)

                writes = [w for t in tasks for w in ck["pending"][t.id]["writes"]]
                ck["state"] = self._apply(ck["state"], writes, tasks)
                usage = Usage(**ck["usage"]) if ck["usage"] else Usage()
                for t in tasks:
                    ck["path"].append(t.node)
                    usage = usage + Usage(**ck["pending"][t.id]["usage"])
                ck["usage"] = usage.to_dict()
                ran = list(dict.fromkeys(t.node for t in tasks))
                ck["pending"], ck["interrupts"] = {}, []
                ck["step"] += 1
                ck["source"] = "loop"
                self._set_tasks(ck, self._schedule(ck, ran))
                steps += 1
                self._event("values", step=ck["step"], state=ck["state"])
                after = [n for n in ran if n in self.g.interrupt_after]
                if after and ck["tasks"]:
                    ck["interrupts"] = [asdict(Interrupt(f"after:{n}", n, {"after": n})) for n in after]
                    ck["skip_before"] = True
                    return self._pause(ck)
                if ck["tasks"]:
                    ck = self._save(ck)
            ck["status"] = "completed"
            ck = self._save(ck)
            log.info("[%s] thread %s: completed", self.g.name, ck["thread"])
            self._event("end", status="completed")
            return self._as_run(ck)
        except Exception as e:  # noqa: BLE001 - the thread keeps its checkpoint; resume retries
            ck["status"], ck["error"] = "failed", str(e) if isinstance(e, YgrError) else f"{type(e).__name__}: {e}"
            ck = self._save(ck)
            log.error("[%s] thread %s failed: %s", self.g.name, ck["thread"], ck["error"])
            self._event("end", status="failed", error=ck["error"])
            return self._as_run(ck)

    def _pause(self, ck: dict) -> Run:
        ck["status"] = "interrupted"
        ck = self._save(ck)
        log.info("[%s] thread %s: interrupted at %s", self.g.name, ck["thread"],
                 ", ".join(i["node"] for i in ck["interrupts"]))
        self._event("interrupt", interrupts=ck["interrupts"])
        return self._as_run(ck)

    def _run_tasks(self, ck: dict, tasks: list[_Task], resume: dict):
        todo = [t for t in tasks if t.id not in ck["pending"]]
        snapshot = ck["state"]

        def one(t: _Task):
            try:
                return True, self._task(ck, t, snapshot, resume.get(t.id, _NO))
            except Exception as e:  # noqa: BLE001 - collected per task
                return False, e

        workers = max(1, min(self.g.max_concurrency, len(todo)))
        if workers == 1:
            outcomes = [one(t) for t in todo]
        else:
            with ThreadPoolExecutor(workers, thread_name_prefix=f"ygr-{self.g.name}") as pool:
                outcomes = list(pool.map(one, todo))
        done, paused, failed = {}, [], None
        for t, (ok, value) in zip(todo, outcomes):
            if ok:
                done[t.id] = value
            elif isinstance(value, _Paused):
                paused.append(Interrupt(t.id, t.node, value.value, value.schema))
            else:
                failed = failed or value
        return done, paused, failed

    # ------------------------------------------------------------ one task
    def _task(self, ck: dict, t: _Task, state: dict, answer: Any) -> dict:
        node = self.g.nodes[t.node]
        ctx = self._ctx(ck, state, t)
        self._event("task", node=t.node, task=t.id, item=t.item if t.alias else None)
        log.info("[%s] %s%s", self.g.name, t.node, f" [{t.index}]" if t.alias else "")

        cache_key = None
        if node.cache:
            digest = hashlib.sha256(json.dumps(_cache_input(node, ctx), sort_keys=True, default=str)
                                    .encode()).hexdigest()[:24]
            cache_key = f"cache/{self.g.name}/{node.id}/{digest}"
            hit = self.rt.store(self.g.store).get_one(cache_key)
            if hit is not None:
                log.info("  %s: cached", t.node)
                return self._writes(node, t, ctx, Command(**hit), Usage(), cached=True)

        attempts = node.retry.attempts if node.retry else 1
        for attempt in range(1, attempts + 1):
            try:
                value, usage = self._execute(node, t, ctx, ck, answer)
                break
            except _Paused:
                raise
            except Exception as e:  # noqa: BLE001
                if attempt >= attempts:
                    msg = str(e) if isinstance(e, YgrError) else f"{type(e).__name__}: {e}"
                    raise YgrError(f"[{t.node}] {msg}") from e
                delay = min(node.retry.backoff * 2 ** (attempt - 1), node.retry.max_backoff)
                log.warning("  %s failed (%s); retry %d/%d in %.1fs", t.node, e, attempt, attempts - 1, delay)
                time.sleep(delay)
        command = value if isinstance(value, Command) else Command(result=value)
        if cache_key:
            self.rt.store(self.g.store).put({cache_key: asdict(command)}, ttl=node.cache)
        return self._writes(node, t, ctx, command, usage)

    def _writes(self, node: Node, t: _Task, ctx: dict, command: Command, usage: Usage,
                cached: bool = False) -> dict:
        updates = []
        for k, v in (command.update or {}).items():
            if k not in self.g.channels:
                raise YgrError(f"[{node.id}] returned an update for '{k}', which is not a state channel")
            updates.append((k, v))
        local = {**ctx, "result": command.result}
        updates += [(k, render(v, local)) for k, v in node.update.items()]
        self._event("updates", node=node.id, task=t.id, result=command.result, update=dict(updates), cached=cached)
        return {"writes": [(node.id, command.result)] + updates, "usage": usage.to_dict()}

    def _execute(self, node: Node, t: _Task, ctx: dict, ck: dict, answer: Any) -> tuple[Any, Usage]:
        if isinstance(node, AgentNode):
            return self._agent(node, t, ctx)
        if isinstance(node, ToolNode):
            return self.rt.tool(node.tool).call(render(node.args, ctx)), Usage()
        if isinstance(node, FunctionNode):
            return self.rt.function(node.call)(_view(ctx)), Usage()
        if isinstance(node, JudgeNode):
            target = ctx.get(node.of)
            output = target.get("output") if isinstance(self.g.nodes[node.of], AgentNode) and isinstance(target, dict) \
                else target
            if output is None:
                raise AgentError(f"'{node.of}' has no output to judge")
            verdict = evaluate(node.judge, output, self.rt.store(self.g.store), f"{self.g.name}/{node.id}")
            log.info("  %s: %s", "passed" if verdict.passed else "not passed", verdict.reason)
            return verdict.to_dict(), Usage()
        if isinstance(node, NotifyNode):
            return self._notify(node, ctx), Usage()
        if isinstance(node, InterruptNode):
            if answer is _NO:
                ask = render(node.ask, ctx)
                for ch in node.notify:
                    self.rt.send(ch, f"{_as_text(ask)}\n\n(graph {self.g.name}, thread {ck['thread']})", self.dry_run)
                raise _Paused(ask, node.schema)
            return answer, Usage()
        if isinstance(node, GraphNode):
            return self._subgraph(node, t, ctx, ck, answer)
        raise DefinitionError(f"unsupported node type '{node.type}'")

    def _agent(self, node: AgentNode, t: _Task, ctx: dict) -> tuple[Any, Usage]:
        user_input = str(render(node.input, ctx))
        history = ctx.get(node.conversation) if node.conversation else None
        memory = (self.rt.store(self.g.store), str(render(node.memory, ctx))) if node.memory else None
        llm = self.rt.llm(self.g, node, self.model, self.mock, visit=t.visit)
        on_text = None
        if self._emit_fn:
            def on_text(chunk: str):
                self._event("messages", node=node.id, task=t.id, text=chunk)
        res = run_agent(node, llm, self.rt.toolset(node), user_input, self.rt.project.prompts,
                        history=history, memory=memory, on_text=on_text)
        output = parse_output(node.output, res.text) if node.output else None
        log.info("  %s: %d turns, %d tool calls, %d tokens", node.id, res.turns, len(res.trace), res.usage.total)
        result = {"output": output, "text": res.text, "input": user_input, "turns": res.turns,
                  "tools": [asdict(x) for x in res.trace]}
        if node.conversation:
            said = [{"id": f"{t.id}/user", "role": "user", "content": user_input},
                    {"id": f"{t.id}/assistant", "role": "assistant", "content": res.text}]
            return Command(result=result, update={node.conversation: said}), res.usage
        return result, res.usage

    def _notify(self, node: NotifyNode, ctx: dict) -> dict:
        src = ctx.get(node.of) if node.of else None
        judge_node = self.g.nodes.get(node.of) if node.of else None
        if isinstance(judge_node, JudgeNode) and isinstance(src, dict):
            judge = judge_node.judge
            default = render(judge.message, {**ctx, "output": src.get("output")}) if judge.message else src.get("output")
        else:
            judge_node = None
            default = src.get("text") if isinstance(src, dict) and "text" in src else src
        deliveries = [self.rt.send(tg.channel, _as_text(render(tg.text, ctx) if tg.text else default), self.dry_run)
                      for tg in node.targets]
        if judge_node and src.get("keys") and not self.dry_run and any(d.ok for d in deliveries):
            scope = f"{self.g.name}/{judge_node.id}"
            self.rt.store(self.g.store).put({cooldown_key(scope, k): time.time() for k in src["keys"]},
                                            ttl=judge_node.judge.cooldown.ttl)
        failed = [d.channel for d in deliveries if not d.ok]
        if failed:
            raise YgrError(f"delivery failed: {', '.join(failed)}")
        return {"ok": True, "channels": [asdict(d) for d in deliveries]}

    def _subgraph(self, node: GraphNode, t: _Task, ctx: dict, ck: dict, answer: Any) -> tuple[Any, Usage]:
        child_graph = self.rt.graph(node.graph)
        cp = self.cp if child_graph.checkpointer is None else self.rt.checkpointer(child_graph)
        child = Executor(self.rt, child_graph, model=self.model, mock=self.mock, emit=self._emit_fn,
                         dry_run=self.dry_run, checkpointer=cp, namespace=self.namespace + (f"{node.id}:{t.visit}",))
        thread = f"{ck['thread']}/{node.id}/{t.visit}"
        existing = child.cp.get(child_graph.name, thread)
        if existing and existing["status"] == "interrupted" and answer is not _NO:
            run = child.resume(thread, answer)
        elif existing and existing["status"] == "failed":
            run = child.resume(thread)
        elif existing and existing["status"] == "completed":
            run = child.state(thread)
        else:
            run = child.invoke(render(node.input, ctx), thread_id=thread)
        if run.status == "interrupted":
            inner = run.interrupts
            raise _Paused({"graph": node.graph, "thread": thread, "interrupts": [asdict(i) for i in inner]},
                          inner[0].schema if len(inner) == 1 else None)
        if run.status == "failed":
            raise YgrError(f"subgraph '{node.graph}' failed: {run.error}")
        return run.state, run.usage

    # ------------------------------------------------------------ scheduling
    def _schedule(self, ck: dict, ran: list[str]) -> list[_Task]:
        ctx = self._ctx(ck)
        static: list[str] = []
        sends: list[tuple[str, Any, str]] = []
        for src in ran:
            for e in self.g.out_edges(src):
                if e.kind == "send":
                    items = get_path(ctx, e.each)
                    items = [] if items is None else items
                    if not isinstance(items, list):
                        raise YgrError(f"edge {src} -> {e.targets[0]} (each {e.each}): expected a list, "
                                       f"got {type(items).__name__}")
                    sends += [(e.targets[0], item, e.alias) for item in items]
                else:
                    static += [x for x in self._targets(e, src, ctx, ck["barriers"]) if x not in static]
        tasks: list[_Task] = []
        counts: dict[str, int] = {}

        def add(node: str, item: Any = None, alias: str | None = None):
            i = counts.get(node, 0)
            counts[node] = i + 1
            visit = ck["path"].count(node) + i + 1
            tasks.append(_Task(f"{ck['step']}:{node}:{i}", node, item, alias, i, visit))

        for n in static:
            if n != END:
                add(n)
        for n, item, alias in sends:
            add(n, item, alias)
        return tasks

    def _targets(self, e: Edge, src: str, ctx: dict, barriers: dict) -> list[str]:
        if e.kind == "static":
            if len(e.sources) == 1:
                return [e.targets[0]]
            key = f"{'+'.join(e.sources)}>{e.targets[0]}"
            seen = set(barriers.get(key, [])) | {src}
            if seen >= set(e.sources):
                barriers.pop(key, None)
                return [e.targets[0]]
            barriers[key] = sorted(seen)
            return []
        if e.kind == "route":
            for r in e.routes:
                if r.when is None or check(r.when, ctx):
                    return list(r.targets)
            return []
        value = get_path(ctx, e.goto)                      # goto
        names = [str(v) for v in (value if isinstance(value, list) else [value]) if v not in (None, "")]
        bad = [n for n in names if n != END and n not in e.allowed]
        if bad:
            raise YgrError(f"goto from '{src}': {', '.join(bad)} is not allowed (allowed: {', '.join(e.allowed)})")
        return names or [END]

    def _set_tasks(self, ck: dict, tasks: list[_Task]) -> None:
        ck["tasks"] = [asdict(t) for t in tasks]
        ck["next"] = list(dict.fromkeys(t.node for t in tasks))

    # ------------------------------------------------------------ state
    def _apply(self, state: dict, writes: list, tasks: list[_Task] | None = None) -> dict:
        state = dict(state)
        mapped = {t.node for t in tasks or [] if t.alias}
        collected: dict[str, list] = {}
        for key, value in writes:
            if key in self.g.channels:
                state[key] = self.reducers[key](state.get(key), value)
            elif key in mapped:
                collected.setdefault(key, []).append(value)
            else:
                state[key] = value
        state.update(collected)
        return state

    def _ctx(self, ck: dict, state: dict | None = None, task: _Task | None = None) -> dict:
        now = datetime.now(timezone.utc)
        ctx = {**(ck["state"] if state is None else state),
               "thread": {"id": ck["thread"], "step": ck["step"]},
               "now": {"iso": now.isoformat(timespec="seconds"), "date": now.date().isoformat(),
                       "epoch": int(now.timestamp())}}
        if task and task.alias:
            ctx[task.alias] = task.item
        return ctx

    def _load(self, thread_id: str, checkpoint_id: str | None = None) -> dict:
        ck = self.cp.get(self.g.name, thread_id, checkpoint_id)
        if ck is None:
            what = f"checkpoint {checkpoint_id} of thread" if checkpoint_id else "thread"
            raise YgrError(f"graph '{self.g.name}' has no {what} '{thread_id}'")
        return ck

    @staticmethod
    def _fork(ck: dict) -> dict:
        ck = json.loads(json.dumps(ck, default=str))
        ck.update(source="fork", status="running", error=None)
        return ck

    def _save(self, ck: dict) -> dict:
        ck["parent"] = ck.get("id", ck.get("parent"))         # lineage: the checkpoint this one follows
        saved = self.cp.put(self.g.name, ck["thread"], ck)
        self._event("checkpoint", checkpoint=saved["id"], status=saved["status"], next=saved["next"])
        return saved

    def _as_run(self, ck: dict) -> Run:
        return Run(graph=self.g.name, thread_id=ck["thread"], status=ck["status"], state=ck["state"],
                   checkpoint_id=ck["id"], next=list(ck["next"]),
                   interrupts=[Interrupt(**i) for i in ck.get("interrupts") or []], path=list(ck["path"]),
                   usage=Usage(**ck["usage"]) if ck.get("usage") else Usage(), error=ck.get("error"),
                   dry_run=bool(ck.get("dry_run")))

    def _event(self, kind: str, **data) -> None:
        if self._emit_fn:
            with self._emit_lock:
                self._emit_fn({"event": kind, "graph": self.g.name, "ns": list(self.namespace), **data})


# ---------------------------------------------------------------- helpers
def _copy(v: Any) -> Any:
    return json.loads(json.dumps(v)) if isinstance(v, (dict, list)) else v


def _view(ctx: dict) -> dict:
    """What a function node receives: a copy of the state, plus thread/now/item."""
    return json.loads(json.dumps(ctx, default=str))


def _cache_input(node: Node, ctx: dict) -> Any:
    if isinstance(node, AgentNode):
        return {"input": render(node.input, ctx), "model": node.model}
    if isinstance(node, ToolNode):
        return render(node.args, ctx)
    if isinstance(node, GraphNode):
        return render(node.input, ctx)
    return {k: v for k, v in ctx.items() if k not in ("now", "thread")}


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
