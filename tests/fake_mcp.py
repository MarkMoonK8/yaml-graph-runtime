"""A fake MCP database server (stdio) for engine tests."""
from mcp.server.mcpserver import MCPServer

app = MCPServer("fake-db")


@app.tool()
def query(sql: str) -> dict:
    """Run a read-only query (fake)."""
    if "recent" in sql:
        return {"columns": ["id", "count"], "rows": [["x-1", 171], ["x-2", 3]]}
    return {"columns": ["kind", "count"], "rows": [["a", 51200], ["b", 30100]]}


@app.tool()
def list_tables() -> list:
    """List tables (fake)."""
    return ["events"]


@app.tool()
def drop_everything() -> str:
    """Outside the allow-list: must never be reachable."""
    return "should-not-be-reachable"


if __name__ == "__main__":
    app.run("stdio")
