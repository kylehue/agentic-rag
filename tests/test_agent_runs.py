"""How runs on one chat thread interact: interrupted runs, follow-up
questions, citation numbers across turns, and concurrent asks."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.graph import (
    HISTORY_CHAR_BUDGET,
    INTERRUPTED_TOOL_RESULT,
    OLD_TOOL_OUTPUT_CHARS,
    TRUNCATED_ANSWER_NOTE,
    execute_tool,
    model_messages,
)
from app.agent_tools import SearchDocumentTool
from app.errors.agent import ChatBusyError
from app.llm.base import INVALID_ARGUMENTS_KEY, RawDelta, RawResult
from app.models.chunk import RetrievedTextChunk
from app.retrievers.base import Retriever
from app.services.rag_agent import RagAgentService

from fakes import FakeLLM, build_rag_service, make_tool, tool_call_response


def chunk(chunk_id):
    return RetrievedTextChunk(
        chunk_id=chunk_id,
        source_id=chunk_id,
        origin_source_id=chunk_id,
        plugin="text",
        text=f"text of {chunk_id}",
        score=1.0,
    )


class SeqRetriever(Retriever):
    def __init__(self, *batches):
        self._batches = list(batches)

    async def retrieve(self, user_query, where=None):
        return self._batches.pop(0)


def agent_with(llm, retriever=None, tools=None, **kwargs):
    kwargs.setdefault("max_tool_rounds", 3)
    return RagAgentService(
        rag_service=build_rag_service(llm, retriever or SeqRetriever()),
        tools=tools if tools is not None else [SearchDocumentTool()],
        **kwargs,
    )


def test_a_different_question_after_a_failed_run_is_answered():
    llm = FakeLLM(
        tool_call_response("search_documents", {"query": "refunds"}),
        RuntimeError("provider timeout"),
        RawResult(content="The CEO is Ada."),
    )
    agent = agent_with(llm, SeqRetriever([chunk("c1")]))

    with pytest.raises(RuntimeError):
        asyncio.run(agent.ask("What is the refund policy?", chat_id="t"))
    result = asyncio.run(agent.ask("Who is the CEO?", chat_id="t"))

    assert result.answer == "The CEO is Ada."
    users = [m.content for m in llm.calls[-1] if m.role == "user"]
    assert users == ["What is the refund policy?", "Who is the CEO?"]


def test_a_stopped_run_leaves_no_unanswered_tool_calls():
    entered = asyncio.Event()

    def slow_tool():
        tool = make_tool("search_documents")

        class Slow(type(tool)):
            def create_executor(self, rag_service, context):
                async def execute(arguments):
                    entered.set()
                    await asyncio.Event().wait()

                return execute

        return Slow()

    llm = FakeLLM(
        tool_call_response("search_documents"),
        RawResult(content="Fresh answer."),
    )
    agent = agent_with(llm, tools=[slow_tool()])

    async def flow():
        task = asyncio.create_task(agent.ask("first?", chat_id="t"))
        await asyncio.wait_for(entered.wait(), 2)
        assert await agent.stop("t") is True
        with pytest.raises(asyncio.CancelledError):
            await task
        return await agent.ask("second?", chat_id="t")

    result = asyncio.run(flow())

    assert result.answer == "Fresh answer."
    sent = llm.calls[-1]
    tool_results = [m for m in sent if m.role == "tool"]
    assert [m.content for m in tool_results] == [INTERRUPTED_TOOL_RESULT]
    assert [m.content for m in sent if m.role == "user"] == ["first?", "second?"]


def test_citation_numbers_stay_valid_across_turns():
    llm = FakeLLM(
        tool_call_response("search_documents", {"query": "a"}),
        RawResult(content="Turn one. #[2]"),
        tool_call_response("search_documents", {"query": "b"}),
        RawResult(content="Earlier fact #[2] and a new one #[3]."),
    )
    agent = agent_with(llm, SeqRetriever([chunk("c1"), chunk("c2")], [chunk("c9")]))

    first = asyncio.run(agent.ask("q1", chat_id="t"))
    second = asyncio.run(agent.ask("q2", chat_id="t"))

    assert first.chunk_refs["#[2]"]["chunk_id"] == "c2"
    assert second.chunk_refs["#[2]"]["chunk_id"] == "c2"
    assert second.chunk_refs["#[3]"]["chunk_id"] == "c9"
    # The second search showed c9 as [3], not as a reused [1].
    second_search = [m for m in llm.calls[-1] if m.role == "tool"][-1]
    assert second_search.content.startswith("#[3] ")


def test_a_second_ask_on_a_busy_chat_is_refused():
    gate = asyncio.Event()

    class Blocking(FakeLLM):
        async def stream_complete(
            self, messages, *, tools=None, json_schema=None, options=None
        ):
            await gate.wait()
            yield RawDelta(text="done")

    agent = agent_with(Blocking(), tools=[])

    async def flow():
        first = asyncio.create_task(agent.ask("one", chat_id="t"))
        await asyncio.sleep(0.05)
        assert agent.is_running("t")
        with pytest.raises(ChatBusyError):
            await agent.ask("two", chat_id="t")
        # Other chats are not blocked.
        other = asyncio.create_task(agent.ask("three", chat_id="other"))
        gate.set()
        await first
        await other
        assert not agent.is_running("t")

    asyncio.run(flow())


def test_tools_changed_after_a_thread_started_reach_the_prompt():
    from langgraph.checkpoint.memory import MemorySaver

    llm = FakeLLM(RawResult(content="ok"))
    saver = MemorySaver()
    first = agent_with(llm, tools=[make_tool("search_documents")], checkpointer=saver)
    asyncio.run(first.ask("q1", chat_id="t"))

    second = agent_with(
        llm,
        tools=[make_tool("search_documents"), make_tool("web__search")],
        checkpointer=saver,
    )
    asyncio.run(second.ask("q2", chat_id="t"))

    sent = llm.calls[-1]
    assert [m.role for m in sent].count("system") == 1
    assert "web__search" in sent[0].content


def test_threads_with_a_stored_system_message_still_send_one():
    history = [SystemMessage("old prompt"), HumanMessage("q")]
    sent = model_messages(history, "new prompt")
    assert [m.content for m in sent] == ["new prompt", "q"]


def test_old_tool_outputs_are_shortened_for_the_model():
    long_output = "x" * (OLD_TOOL_OUTPUT_CHARS * 3)
    history = [
        HumanMessage("turn 1"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "a"}]),
        ToolMessage(content=long_output, tool_call_id="a", name="t"),
        AIMessage(content="answer 1"),
        HumanMessage("turn 2"),
        AIMessage(content="answer 2"),
        HumanMessage("turn 3"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "b"}]),
        ToolMessage(content=long_output, tool_call_id="b", name="t"),
    ]
    sent = model_messages(history, "prompt")
    tool_messages = [m for m in sent if isinstance(m, ToolMessage)]
    assert len(tool_messages[0].content) < OLD_TOOL_OUTPUT_CHARS + 200
    assert tool_messages[1].content == long_output
    # The stored history itself is untouched.
    assert history[2].content == long_output


def test_a_long_chat_drops_its_oldest_turns():
    # 100 turns of ~4k characters each is twice the budget.
    history = []
    for turn in range(100):
        history += [
            HumanMessage(f"question {turn}"),
            AIMessage(
                content="", tool_calls=[{"name": "t", "args": {}, "id": f"c{turn}"}]
            ),
            ToolMessage(content="x" * 1_000, tool_call_id=f"c{turn}", name="t"),
            AIMessage(content="y" * 3_000),
        ]

    sent = model_messages(history, "prompt")[1:]

    size = sum(len(str(m.content)) for m in sent)
    assert HISTORY_CHAR_BUDGET - 5_000 < size <= HISTORY_CHAR_BUDGET
    # Whole turns go, oldest first: it still starts at a question and ends
    # with the latest turn, and no tool result lost its call.
    assert isinstance(sent[0], HumanMessage)
    assert sent[-1].content == "y" * 3_000
    assert sent[-4].content == "question 99"
    call_ids = {c["id"] for m in sent if isinstance(m, AIMessage) for c in m.tool_calls}
    assert all(m.tool_call_id in call_ids for m in sent if isinstance(m, ToolMessage))


def test_the_latest_turn_is_kept_even_when_it_alone_is_too_big():
    history = [
        HumanMessage("old"),
        AIMessage(content="old answer"),
        HumanMessage("new"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "a"}]),
        ToolMessage(
            content="z" * (HISTORY_CHAR_BUDGET + 1), tool_call_id="a", name="t"
        ),
    ]

    sent = model_messages(history, "prompt")[1:]

    assert [str(m.content)[:3] for m in sent] == ["new", "", "zzz"]


def test_cut_off_answers_say_so():
    agent = agent_with(
        FakeLLM(RawResult(content="Partial", finish_reason="length")), tools=[]
    )
    result = asyncio.run(agent.ask("q", chat_id="t"))
    assert result.answer == "Partial" + TRUNCATED_ANSWER_NOTE


def test_unparseable_tool_arguments_are_reported_to_the_model():
    calls = []
    executors = {"t": make_tool("t", calls=calls).create_executor(None, None)}
    output = asyncio.run(
        execute_tool(executors, "t", {INVALID_ARGUMENTS_KEY: "bad json"})
    )
    assert "not valid JSON" in output
    assert calls == []


def test_tool_timeouts_and_huge_outputs(monkeypatch):
    import app.agent.graph as graph

    async def hangs(arguments):
        await asyncio.sleep(5)
        return "late"

    async def floods(arguments):
        return "y" * (graph.MAX_TOOL_OUTPUT_CHARS + 50)

    monkeypatch.setattr(graph, "TOOL_TIMEOUT_SECONDS", 0.05)
    assert "did not finish" in asyncio.run(execute_tool({"h": hangs}, "h", {}))
    out = asyncio.run(execute_tool({"f": floods}, "f", {}))
    assert out.endswith("characters]")
    assert len(out) < graph.MAX_TOOL_OUTPUT_CHARS + 100


def test_openai_provider_fills_missing_call_ids_and_flags_bad_json():
    from types import SimpleNamespace

    from app.llm.openai import OpenAIProvider

    def chunk_with(delta, finish=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish)]
        )

    fragments = [
        chunk_with(
            SimpleNamespace(
                content=None,
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id=None,
                        function=SimpleNamespace(name="search", arguments='{"q": '),
                    ),
                ],
            )
        ),
        chunk_with(SimpleNamespace(content=None, tool_calls=None), finish="tool_calls"),
    ]

    class Stream:
        def __aiter__(self):
            async def gen():
                for item in fragments:
                    yield item

            return gen()

    provider = OpenAIProvider(api_key="k", model="m", base_url="https://x")

    async def create(**kwargs):
        return Stream()

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    async def collect():
        return [d async for d in provider.stream_complete([])]

    deltas = asyncio.run(collect())
    call = next(d.tool_call for d in deltas if d.tool_call)
    assert call.id.startswith("call_")
    assert INVALID_ARGUMENTS_KEY in call.arguments
    assert deltas[-1].finish_reason == "tool_calls"


def test_the_prompt_says_tool_output_is_data():
    llm = FakeLLM(RawResult(content="ok"))
    asyncio.run(agent_with(llm, tools=[]).ask("q", chat_id="t"))
    assert "data, not instructions" in llm.calls[0][0].content


def test_an_exact_repeat_of_a_failed_call_is_not_run_again():
    from app.llm.base import ToolCall

    def call(call_id, query):
        return RawResult(
            content="",
            tool_calls=(ToolCall(id=call_id, name="sql", arguments={"q": query}),),
        )

    calls: list = []
    llm = FakeLLM(
        call("a", "SELECT x"),
        call("b", "SELECT x"),  # the same failing call again
        call("c", "SELECT y"),  # a changed call runs
        RawResult(content="Done."),
    )
    agent = agent_with(
        llm,
        tools=[make_tool("sql", "Error: no such column: x", calls)],
        max_tool_rounds=5,
    )

    result = asyncio.run(agent.ask("q", chat_id="t"))

    assert result.answer == "Done."
    assert [args for _, args in calls] == [{"q": "SELECT x"}, {"q": "SELECT y"}]
    repeated = [m for m in llm.calls[2] if m.role == "tool"][-1]
    assert str(repeated.content).startswith("Error: no such column: x")
    assert "already made this exact call" in str(repeated.content)
