"""ygr - yaml-graph-runtime: LangGraph's model, written in YAML.

A graph is state channels with reducers, nodes and edges (static, joins, conditional routes,
Send-style fan-out, goto). The engine runs it in Pregel supersteps with parallel tasks,
checkpoints every superstep into threads, interrupts for human input, replays and forks from
history, runs subgraphs, retries and caches nodes, keeps long-term memory, and streams events
and model tokens. Agent nodes run a tool-calling loop against any supported LLM provider.
It depends on no graph framework.
"""

__version__ = "0.4.0"

from .errors import DefinitionError, YgrError  # noqa: E402
from .graph import Command, Interrupt, Run  # noqa: E402
from .project import Graph, Project, load_project  # noqa: E402
from .runtime import Runtime, invoke  # noqa: E402

__all__ = ["Runtime", "Run", "Command", "Interrupt", "Graph", "Project", "load_project", "invoke",
           "YgrError", "DefinitionError", "__version__"]
