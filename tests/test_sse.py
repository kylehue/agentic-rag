import asyncio

from app.api.sse import KEEPALIVE_FRAME, with_keepalive


async def _collect(frames):
    return [frame async for frame in frames]


def test_a_quiet_stream_gets_keepalives_between_frames():
    async def slow():
        yield "a"
        await asyncio.sleep(0.25)
        yield "b"

    out = asyncio.run(_collect(with_keepalive(slow(), interval=0.1)))

    assert out[0] == "a" and out[-1] == "b"
    assert out[1:-1] and set(out[1:-1]) == {KEEPALIVE_FRAME}


def test_a_busy_stream_passes_through_unchanged():
    async def fast():
        for frame in ("a", "b", "c"):
            yield frame

    assert asyncio.run(_collect(with_keepalive(fast(), interval=1))) == ["a", "b", "c"]


def test_errors_from_the_source_still_reach_the_caller():
    async def failing():
        yield "a"
        raise RuntimeError("boom")

    async def run():
        out = []
        try:
            async for frame in with_keepalive(failing(), interval=1):
                out.append(frame)
        except RuntimeError as exc:
            return out, str(exc)

    assert asyncio.run(run()) == (["a"], "boom")


def test_closing_the_stream_closes_the_source():
    closed = []

    async def endless():
        try:
            while True:
                await asyncio.sleep(0.05)
                yield "x"
        finally:
            closed.append(True)

    async def run():
        stream = with_keepalive(endless(), interval=1)
        assert await stream.__anext__() == "x"
        await stream.aclose()

    asyncio.run(run())
    assert closed == [True]
