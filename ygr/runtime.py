"""Public entry point: load a project once, invoke graphs many times.

    from ygr import Runtime
    rt = Runtime("path/to/project")
    run = rt.invoke("my-graph", {"topic": "..."})              # new thread
    if run.status == "interrupted":
        run = rt.resume("my-graph", run.thread_id, {"approved": True})
    for event in rt.stream("my-graph", {...}, mode="updates"):  # same, as events
        ...
    rt.get_state("my-graph", thread_id); rt.get_history(...); rt.update_state(...)

The runtime owns what is shared across invocations (MCP server handles, stores) and wires
definitions to implementations; the executor (ygr.graph) runs the supersteps.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from . import llm as llm_registry
from . import notify as notify_registry
from . import stores as store_registry
from .errors import DefinitionError
from .expr import render
from .llm import LLM, LLMContext
from .mcp_client import McpServer
from .project import AgentNode, Graph, Project, ToolRef, load_project
from .stores import Store
from .tools import FunctionTool, McpTool, Tool, Toolset, load_function

log = logging.getLogger("ygr")

STREAM_MODES = ("values", "updates", "messages", "debug")


@dataclass
class Delivery:
    channel: str
    ok: bool
    result: Any = None
    error: str | None = None


class Runtime:
    def __init__(self, project: Project | str | Path):
        self.project = project if isinstance(project, Project) else load_project(project)
        self._mcp: dict[str, McpServer] = {}
        self._stores: dict[str, Store] = {}
        self._checkpointers: dict[str, Any] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- threads
    def _executor(self, graph: str, model=None, mock=None, emit=None, dry_run=False):
        from .graph import Executor
        g = self.graph(graph)
        return Executor(self, g, model=model, mock=mock, emit=emit, dry_run=dry_run, checkpointer=self.checkpointer(g))

    def checkpointer(self, g: Graph):
        """The graph's checkpointer: its declared store, or (without one) memory kept for the life
        of this Runtime, like LangGraph's MemorySaver."""
        from .checkpoint import Checkpointer
        key = g.checkpointer or f"memory:{g.name}"
        with self._lock:
            if key not in self._checkpointers:
                store = None
                if g.checkpointer:
                    if g.checkpointer not in self._stores:
                        self._stores[g.checkpointer] = store_registry.create(
                            g.checkpointer, render(self.project.stores[g.checkpointer], {}), self.project.root)
                    store = self._stores[g.checkpointer]
                self._checkpointers[key] = Checkpointer(store, g.ttl)
            return self._checkpointers[key]

    def invoke(self, graph: str, input: dict | None = None, *, thread_id: str | None = None,
               checkpoint_id: str | None = None, dry_run: bool = False, model: str | None = None,
               mock: str | Path | None = None, on_event=None):
        """Run until the graph finishes, interrupts or fails.

        input          initial values for state channels (through their reducers)
        thread_id      continue this thread (its state is kept); a new one is made if omitted
        checkpoint_id  with no input: replay the thread from that checkpoint (a fork)
        dry_run        tools run for real; notifications are not sent and cooldowns not recorded
        model          override the model alias of every agent node
        mock           path to a mock script; replaces the model entirely
        on_event       callback receiving every event (see ``stream``)
        """
        return self._executor(graph, model, mock, on_event, dry_run).invoke(input, thread_id, checkpoint_id)

    def resume(self, graph: str, thread_id: str, value: Any = None, *, model: str | None = None,
               mock: str | Path | None = None, on_event=None):
        """Answer the interrupt a thread waits on (or retry a failed thread) and continue."""
        return self._executor(graph, model, mock, on_event).resume(thread_id, value)

    def stream(self, graph: str, input: dict | None = None, *, mode: str | list[str] = "updates",
               resume: Any = ..., **kwargs) -> Iterator[dict]:
        """Invoke, or resume when ``resume=`` is given (with ``thread_id=``), yielding events.

        values    the full state after every superstep
        updates   what each task wrote
        messages  model answer text as it streams
        debug     everything, including tasks, checkpoints and interrupts
        The last event is always ``{"event": "end", "run": Run}``.
        """
        modes = {mode} if isinstance(mode, str) else set(mode)
        bad = modes - set(STREAM_MODES)
        if bad:
            raise ValueError(f"unknown stream mode(s) {', '.join(bad)}; use {', '.join(STREAM_MODES)}")
        q: queue.Queue = queue.Queue()

        def emit(ev: dict):
            if "debug" in modes or ev["event"] in modes or ev["event"] == "interrupt":
                q.put(ev)

        result: dict = {}

        def work():
            try:
                if resume is not ...:
                    thread = kwargs.pop("thread_id")
                    kwargs.pop("dry_run", None)
                    result["run"] = self.resume(graph, thread, resume, on_event=emit, **kwargs)
                else:
                    result["run"] = self.invoke(graph, input, on_event=emit, **kwargs)
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
                result["error"] = e
            q.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (ev := q.get()) is not None:
            yield ev
        if "error" in result:
            raise result["error"]
        yield {"event": "end", "graph": graph, "run": result["run"]}

    def get_state(self, graph: str, thread_id: str, checkpoint_id: str | None = None):
        return self._executor(graph).state(thread_id, checkpoint_id)

    def get_history(self, graph: str, thread_id: str) -> list[dict]:
        """Every checkpoint of the thread, newest first."""
        return self._executor(graph).history(thread_id)

    def update_state(self, graph: str, thread_id: str, values: dict, *, as_node: str | None = None,
                     checkpoint_id: str | None = None):
        return self._executor(graph).update_state(thread_id, values, as_node, checkpoint_id)

    # convenience for approve nodes
    def approve(self, graph: str, thread_id: str, approved: bool = True, note: str | None = None, **kwargs):
        return self.resume(graph, thread_id, {"approved": approved, "note": note}, **kwargs)

    # ---------------------------------------------------------------- wiring
    def graph(self, name: str) -> Graph:
        g = self.project.graphs.get(name)
        if g is None:
            raise DefinitionError(f"unknown graph '{name}' (defined: {', '.join(self.project.graphs) or 'none'})")
        return g

    def store(self, name: str | None) -> Store | None:
        """The named store, created on first use. Graphs that need none never create one."""
        if name is None:
            return None
        with self._lock:
            if name not in self._stores:
                self._stores[name] = store_registry.create(name, render(self.project.stores[name], {}),
                                                           self.project.root)
            return self._stores[name]

    def _server(self, name: str) -> McpServer:
        with self._lock:
            if name not in self._mcp:
                self._mcp[name] = McpServer(name, render(self.project.mcp[name], {}))
            return self._mcp[name]

    def tool(self, ref: ToolRef) -> Tool:
        if ref.kind == "mcp":
            return McpTool(self._server(ref.server), ref.tool)
        return FunctionTool(ref.name, load_function(self.project.root, ref.ref))

    def toolset(self, node: AgentNode) -> Toolset:
        return Toolset([self.tool(r) for r in node.tools])

    def llm(self, graph: Graph, node: AgentNode, model: str | None, mock: str | Path | None, visit: int = 1) -> LLM:
        if mock:
            config = {"provider": "mock", "script": str(Path(mock).resolve())}
        else:
            config = self.project.model_config(model or node.model)
        return llm_registry.create(config, LLMContext(base_dir=self.project.root, graph=graph.name, node=node.id,
                                                              visit=visit))

    def function(self, ref: str):
        return load_function(self.project.root, ref)

    def send(self, channel: str, text: str, dry_run: bool = False) -> Delivery:
        """Send ``text`` to a declared channel. Failures are returned, not raised."""
        if dry_run:
            log.info("  notify %s skipped (dry-run)", channel)
            return Delivery(channel, True, {"skipped": "dry-run", "text": text})
        try:
            notifier = notify_registry.create(channel, render(self.project.notify[channel], {}), self.project.root)
            result = Delivery(channel, True, notifier.send(text))
            log.info("  notify %s sent", channel)
        except Exception as e:  # network errors etc.; keep other channels going
            result = Delivery(channel, False, error=f"{type(e).__name__}: {e}")
            log.error("  notify %s failed: %s", channel, result.error)
        return result


def as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def invoke(project: Project | str | Path, graph: str, input: dict | None = None, **kwargs):
    """Convenience wrapper: ``Runtime(project).invoke(graph, input, **kwargs)``."""
    return Runtime(project).invoke(graph, input, **kwargs)
