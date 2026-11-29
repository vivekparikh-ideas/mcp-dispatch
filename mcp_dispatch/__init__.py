"""mcp-dispatch: a request + a shortlist of MCP tools -> one tool call, a clarification, or "no tool"."""

from mcp_dispatch.dispatcher import (
    DEFAULT_MODEL,
    MAX_TOOLS,
    Dispatcher,
    Result,
    ToolTooLargeError,
    as_tool_dict,
)

__all__ = ["DEFAULT_MODEL", "MAX_TOOLS", "Dispatcher", "Result", "ToolTooLargeError", "as_tool_dict"]
__version__ = "0.1.0.dev0"
