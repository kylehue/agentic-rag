import asyncio
import json
from collections.abc import AsyncIterator

# How long a stream may go quiet before a keepalive comment is sent. Proxies
# and load balancers drop idle connections (often after 60-100 s), and an
# ingest stage or a slow tool call can stay silent much longer than that.
KEEPALIVE_SECONDS = 15.0
KEEPALIVE_FRAME = ": keepalive\n\n"


def sse_frame(event: str, data) -> str:
    """One server-sent event frame: `event: <name>\\ndata: <json>\\n\\n`.

    `default=str` keeps an unexpected value (a datetime, bytes) from killing
    the stream mid-way.
    """
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def with_keepalive(
    frames: AsyncIterator[str], interval: float = KEEPALIVE_SECONDS
) -> AsyncIterator[str]:
    """Pass `frames` through, adding a keepalive comment (which SSE clients
    ignore) whenever no frame has come for `interval` seconds.

    The next frame is awaited in a task rather than with wait_for, so a
    timeout never cancels the source generator mid-step."""
    source = frames.__aiter__()
    pending: asyncio.Task | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(source.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                yield KEEPALIVE_FRAME
                continue
            task, pending = pending, None
            try:
                frame = task.result()
            except StopAsyncIteration:
                return
            yield frame
    finally:
        if pending is not None:
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            await aclose()
