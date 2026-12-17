"""Run the MCP server over stdio: `uv run python -m mcp_server`."""

from __future__ import annotations

from agent.services import open_app
from mcp_server.server import build_server


def main() -> None:
    with open_app(fake_llm=True) as app:  # the server itself never calls an LLM
        build_server(app.services, app.gmail, app.calendar).run("stdio")


if __name__ == "__main__":
    main()
