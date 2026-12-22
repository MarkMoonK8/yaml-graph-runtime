"""ygr - yaml-graph-runtime: LangGraph graphs defined in YAML.

LangGraph is the engine (parallel steps, joins, retries, checkpoints, interrupts, subgraphs).
This package reads the YAML, builds the LangGraph graph from it, and supplies the nodes: LLM
agents, MCP tools and skills. What a graph is for is never decided here.
"""

__version__ = "0.5.0"

from .errors import DefinitionError, YgrError  # noqa: E402
from .graph import Interrupt, Run  # noqa: E402
from .project import Graph, Project, load_project  # noqa: E402
from .runtime import Runtime, invoke  # noqa: E402

__all__ = ["Runtime", "Run", "Interrupt", "Graph", "Project", "load_project", "invoke",
           "YgrError", "DefinitionError", "__version__"]
