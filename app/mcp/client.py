import asyncio
import logging
from collections.abc import Sequence
from typing import Protocol

from app.mcp.models import ToolInfo, ToolsetInfo

logger = logging.getLogger(__name__)


class ManagedServer(Protocol):
    """The surface McpClient uses from each server. It is a protocol (not the
    concrete McpServer) so the client stays decoupled from one implementation
    and is testable with a stand-in."""

    @property
    def name(self) -> str: ...
    @property
    def connected(self) -> bool: ...
    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def list_tools(self) -> list[ToolInfo]: ...
    async def call_tool(self, tool_name: str, arguments: dict) -> str: ...


# How long one server may take to connect and list its tools.
CONNECT_TIMEOUT_SECONDS = 15.0


class McpClient:
    """Manages a set of MCP server connections and their discovered tools.

    `connect` opens every server at once and lists its tools, caching the
    result. A server that fails or takes longer than `connect_timeout` is
    skipped with a warning, so a slow or dead server can't hold up a chat
    (its tools are just absent). `call_tool` routes a call to the owning
    server.
    """

    def __init__(
        self,
        servers: Sequence[ManagedServer],
        *,
        connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
    ) -> None:
        self._servers = list(servers)
        self._toolsets: list[ToolsetInfo] = []
        self._connect_timeout = connect_timeout

    async def _open(self, server: ManagedServer) -> ToolsetInfo | None:
        async def connect_and_list():
            await server.connect()
            return await server.list_tools()

        try:
            tools = await asyncio.wait_for(connect_and_list(), self._connect_timeout)
        except Exception as exc:
            logger.warning(
                "MCP server %r unavailable: %s",
                server.name,
                str(exc) or type(exc).__name__,
            )
            await server.close()
            return None
        return ToolsetInfo(name=server.name, tools=tools)

    async def connect(self) -> None:
        results = await asyncio.gather(
            *(self._open(server) for server in self._servers)
        )
        self._toolsets = [toolset for toolset in results if toolset is not None]

    async def close(self) -> None:
        for server in self._servers:
            await server.close()

    @property
    def toolsets(self) -> list[ToolsetInfo]:
        return self._toolsets

    async def call_tool(self, server_name: str, tool_name: str, arguments: dict) -> str:
        for server in self._servers:
            if server.name == server_name and server.connected:
                return await server.call_tool(tool_name, arguments)
        raise ValueError(f"MCP server '{server_name}' is not connected.")
