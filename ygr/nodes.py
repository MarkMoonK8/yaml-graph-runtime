"""What each node type does when LangGraph runs it. Scheduling, state, retries and pauses are
LangGraph's job (see ygr.graph); this module only does the node's own work and returns its result.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from langgraph.types import interrupt

from .agent import run_agent
from .choice import chosen
from .errors import DefinitionError
from .expr import render
from .llm import Usage
from .output import parse_output
from .project import AgentNode, Graph, InterruptNode, Node, SkillNode, ToolNode

if TYPE_CHECKING:
    from .runtime import Runtime

log = logging.getLogger("ygr")


@dataclass
class Command:
    """What a node hands back.

    result  stored in the node's own channel
    update  writes to declared channels (through their reducers)
    """
    result: Any = None
    update: dict = field(default_factory=dict)


@dataclass
class Call:
    """One execution of a node."""
    ctx: dict                      # state by name, plus thread / now / the item of an ``each`` edge
    task: str                      # LangGraph task id
    visit: int                     # how many times the node has run in the thread, this one included
    dry_run: bool


class NodeRunner:
    def __init__(self, runtime: "Runtime", graph: Graph, model: str | None, mock, event: Callable[..., None],
                 streaming: bool):
        self.rt, self.g, self.model, self.mock = runtime, graph, model, mock
        self.event, self.streaming = event, streaming

    def run(self, node: Node, call: Call) -> tuple[Command, Usage, bool]:
        """The node's result and channel updates, its token usage, and whether it came from the cache."""
        key = None
        if node.cache:
            digest = hashlib.sha256(json.dumps(_cache_input(node, call.ctx), sort_keys=True, default=str)
                                    .encode()).hexdigest()[:24]
            key = f"cache/{self.g.name}/{node.id}/{digest}"
            hit = self.rt.store(self.g.store).get_one(key)
            if hit is not None:
                log.info("  %s: cached", node.id)
                return Command(**hit), Usage(), True
        value, usage = self._execute(node, call)
        command = value if isinstance(value, Command) else Command(result=value)
        if key:
            self.rt.store(self.g.store).put({key: asdict(command)}, ttl=node.cache)
        return command, usage, False

    def _execute(self, node: Node, call: Call) -> tuple[Any, Usage]:
        ctx = call.ctx
        if isinstance(node, AgentNode):
            return self._agent(node, call)
        if isinstance(node, ToolNode):
            out = self.rt.tool(node.tool).call(render(node.args, ctx))
            if node.records and isinstance(out, dict) and "columns" in out and "rows" in out:
                out = [dict(zip(out["columns"], row)) for row in out["rows"]]
            return out, Usage()
        if isinstance(node, SkillNode):
            return self._skill(node, call), Usage()
        if isinstance(node, InterruptNode):
            return self._interrupt(node, call), Usage()
        raise DefinitionError(f"unsupported node type '{node.type}'")

    def _agent(self, node: AgentNode, call: Call) -> tuple[Any, Usage]:
        ctx = call.ctx
        user_input = str(render(node.input, ctx))
        history = ctx.get(node.conversation) if node.conversation else None
        memory = (self.rt.store(self.g.store), str(render(node.memory, ctx))) if node.memory else None
        llm = self.rt.llm(self.g, node, self.model, self.mock, visit=call.visit)
        on_text = (lambda chunk: self.event("messages", node=node.id, task=call.task, text=chunk)) \
            if self.streaming else None
        res = run_agent(node, llm, self.rt.toolset(node), user_input, self.rt.project.prompts,
                        history=history, memory=memory, on_text=on_text,
                        parse=(lambda text: parse_output(node.output, text)) if node.output else None)
        output = res.output
        log.info("  %s: %d turns, %d tool calls, %d tokens", node.id, res.turns, len(res.trace), res.usage.total)
        text = res.text
        if any(e.kind == "when" and e.when is not None for e in self.g.out_edges(node.id)):
            text = output["text"]
            log.info("  %s: next: %s. %s", node.id, ", ".join(output["next"]) or "nothing", output["reason"])
        result = {"output": output, "text": text, "input": user_input, "turns": res.turns,
                  "tools": [asdict(x) for x in res.trace]}
        if node.conversation:
            said = [{"id": f"{call.task}/user", "role": "user", "content": user_input},
                    {"id": f"{call.task}/assistant", "role": "assistant", "content": res.text}]
            return Command(result=result, update={node.conversation: said}), res.usage
        return result, res.usage

    def _skill(self, node: SkillNode, call: Call) -> Any:
        given = self._handed_over(node, call.ctx) if node.input is None else render(node.input, call.ctx)
        result = self.rt.skill(node.skill, given, call.dry_run)
        log.info("  skill %s: %s", node.skill, json.dumps(result, ensure_ascii=False, default=str)[:300])
        return result

    def _handed_over(self, node: Node, ctx: dict) -> str:
        """The text of the nodes that led here."""
        out = []
        for e in self.g.edges:
            if node.id in e.possible_targets():
                for result in (ctx[s] for s in e.sources if s in ctx):
                    if e.kind != "when" or chosen(e, result):
                        out.append(result["text"] if isinstance(result, dict) and "text" in result else result)
        return "\n\n".join(_as_text(o) for o in out)

    def _interrupt(self, node: InterruptNode, call: Call) -> Any:
        """LangGraph's ``interrupt()``: raises until the thread is resumed, then returns the answer."""
        ask = render(node.ask, call.ctx)
        return interrupt(ask, response_schema=node.schema)


def _cache_input(node: Node, ctx: dict) -> Any:
    if isinstance(node, AgentNode):
        return {"input": render(node.input, ctx), "model": node.model}
    if isinstance(node, ToolNode):
        return render(node.args, ctx)
    if isinstance(node, SkillNode) and node.input is not None:
        return {"skill": node.skill, "input": render(node.input, ctx)}
    return {k: v for k, v in ctx.items() if k not in ("now", "thread")}


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
