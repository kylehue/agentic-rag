import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any

from app.mcp.models import ToolInfo

logger = logging.getLogger(__name__)


class McpServer:
    """One connected MCP server endpoint.

    Opens a transport connection (streamable HTTP by default, or SSE) plus an
    MCP session, then lists the server's tools and routes tool calls to it.
    The MCP SDK imports live inside `_serve` so this module (and the app) can
    load even when `mcp` is not installed and MCP is disabled.
    """

    def __init__(
        self,
        name: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        transport: str = "streamable_http",
    ) -> None:
        self._name = name
        self._url = url
        self._headers = headers or {}
        self._transport = transport
        # The task that owns the connection, and the open MCP session (an
        # opaque handle to the connected server).
        self._task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._closing = asyncio.Event()
        self._session: Any = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def url(self) -> str:
        return self._url

    @property
    def transport(self) -> str:
        return self._transport

    @property
    def headers(self) -> dict[str, str]:
        return self._headers

    @property
    def connected(self) -> bool:
        return self._session is not None

    async def connect(self) -> None:
        """Open the connection in a dedicated task and wait until the session
        is ready.

        The MCP transports open anyio task groups, which must be exited in
        the task that entered them. A chat's profile is connected during one
        request and closed during another, so the connection lives in its
        own long-running task, and `close` asks that task to shut it down.
        """
        if self._transport not in ("streamable_http", "sse"):
            raise ValueError(f"Unsupported MCP transport '{self._transport}'.")
        self._ready = asyncio.Event()
        self._closing = asyncio.Event()
        self._task = asyncio.create_task(self._serve())
        ready = asyncio.create_task(self._ready.wait())
        try:
            await asyncio.wait({ready, self._task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
        if not self._ready.is_set():
            # The connection task ended before the session was ready.
            task, self._task = self._task, None
            exc = task.exception() if not task.cancelled() else None
            raise exc or ConnectionError(
                f"MCP server {self._name!r} closed during connect."
            )

    async def _serve(self) -> None:
        import httpx
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        from mcp.client.streamable_http import streamable_http_client

        try:
            async with AsyncExitStack() as stack:
                if self._transport == "streamable_http":
                    http = await stack.enter_async_context(
                        httpx.AsyncClient(headers=self._headers)
                    )
                    read, write = await stack.enter_async_context(
                        # The MCP SDK aliases httpx as httpx2, so its stub
                        # types the client as httpx2.AsyncClient; at runtime
                        # it is plain httpx.
                        streamable_http_client(self._url, http_client=http)  # type: ignore[arg-type]
                    )
                else:
                    read, write = await stack.enter_async_context(
                        sse_client(self._url, headers=self._headers or None)
                    )
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self._session = session
                self._ready.set()
                await self._closing.wait()
        finally:
            self._session = None

    async def close(self) -> None:
        task, self._task = self._task, None
        self._session = None
        if task is None:
            return
        self._closing.set()
        try:
            await asyncio.wait_for(task, 5)
        except asyncio.TimeoutError:
            task.cancel()
        except BaseException as exc:  # the connection's own failure
            logger.warning("MCP server %r closed with an error: %s", self._name, exc)

    async def list_tools(self) -> list[ToolInfo]:
        assert self._session is not None, "MCP server is not connected."
        result = await self._session.list_tools()
        return [
            ToolInfo(
                name=tool.name,
                description=tool.description or "",
                input_schema=tool.input_schema or {"type": "object", "properties": {}},
            )
            for tool in result.tools
        ]

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        assert self._session is not None, "MCP server is not connected."
        result = await self._session.call_tool(tool_name, arguments)
        if getattr(result, "isError", False):
            text = self._text_of(result)
            return (
                f"Error from the MCP tool: {text}"
                if text
                else "Error from the MCP tool."
            )
        return self._text_of(result) or "(the MCP tool returned no text)"

    @staticmethod
    def _text_of(result) -> str:
        # A tool result's content is a list of blocks; keep the text ones and
        # ignore any the model cannot read (images, resources).
        parts = []
        for block in getattr(result, "content", None) or []:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "\n".join(parts)
