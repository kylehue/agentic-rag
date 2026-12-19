from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import StreamWriter

from app.agent.messages import to_llm_messages
from app.agent_tools.base import ToolExecutor
from app.agent_tools.evidence import EvidenceIndex, resolve_citations
from app.llm.base import (
    INVALID_ARGUMENTS_KEY,
    LLMProvider,
    RawDelta,
    ToolSpec,
    accumulate_result,
)

# A tool that hangs (a slow MCP server, a stuck query) must not hold the run
# forever, and one huge result must not flood the context window.
TOOL_TIMEOUT_SECONDS = 120.0
MAX_TOOL_OUTPUT_CHARS = 20_000

# Tool results from turns before the last few are shortened when they are
# sent back to the model, so a long chat doesn't resend every old search in
# full on every request. The checkpoint keeps the full text.
RECENT_TURNS_KEPT_IN_FULL = 2
OLD_TOOL_OUTPUT_CHARS = 1_500
# A rough cap on the history sent to the model (~50k tokens), so a long chat
# never outgrows the context window: the oldest whole turns are left out.
HISTORY_CHAR_BUDGET = 200_000

INTERRUPTED_TOOL_RESULT = "Interrupted: this tool call did not run."
BUDGET_EXHAUSTED_ANSWER = (
    "I ran out of tool steps before I could finish. Try a narrower question, "
    "or raise the agent's tool-round limit in the chat settings."
)
# Added to the system prompt (the only place a system message may go) once
# the tool budget is spent, so the final answer doesn't promise more steps.
BUDGET_EXHAUSTED_PROMPT = (
    "\n\nYou have used all your tool steps for this question. Answer now from "
    "the evidence you already have. If it isn't enough, say which part you "
    "could not check. Don't say you will look anything else up."
)
REPEATED_FAILURE_NOTE = (
    "\n(You already made this exact call for this question and it failed. "
    "Change the call, or answer with what you have.)"
)
TRUNCATED_ANSWER_NOTE = "\n\n(The answer was cut off by the model's output limit.)"


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    tool_rounds: int
    # The thread's citation index ("n" -> [origin_source_id, chunk_id]), kept
    # across runs so a number means the same chunk for the whole chat.
    evidence: dict[str, list[str]]


def unanswered_tool_calls(messages: Sequence[BaseMessage]) -> list[dict]:
    """The tool calls of the thread's last tool-calling turn that never got a
    result (the run was stopped, crashed, or ran out of budget)."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            return []
        if isinstance(message, AIMessage) and message.tool_calls:
            answered = {
                later.tool_call_id
                for later in messages[index + 1 :]
                if isinstance(later, ToolMessage)
            }
            return [call for call in message.tool_calls if call["id"] not in answered]
    return []


def run_input(existing_messages: Sequence[BaseMessage], question: str) -> AgentState:
    """The graph input for a new question on a thread.

    Tool calls a previous run left without results are closed first, because
    providers reject a conversation where a tool call has no result. The tool
    budget is reset; the prior conversation is already in the checkpoint.
    """
    closing = [
        ToolMessage(
            content=INTERRUPTED_TOOL_RESULT,
            tool_call_id=call["id"],
            name=call["name"],
        )
        for call in unanswered_tool_calls(existing_messages)
    ]
    return {
        "messages": [*closing, HumanMessage(question)],
        "tool_rounds": 0,
    }


async def execute_tool(
    executors: dict[str, ToolExecutor],
    name: str,
    arguments: dict,
) -> str:
    """Run one tool call, returning failures to the model as error strings
    (unknown tool, unparseable arguments, timeout, or a raised exception) so
    the agent can adapt. Long results are cut to MAX_TOOL_OUTPUT_CHARS."""
    executor = executors.get(name)
    if executor is None:
        return f"Error: unknown tool '{name}'."
    if INVALID_ARGUMENTS_KEY in arguments:
        return (
            f"Error: the arguments for '{name}' were not valid JSON "
            f"({arguments[INVALID_ARGUMENTS_KEY]}). Send them again as a JSON object."
        )
    try:
        output = await asyncio.wait_for(executor(arguments), TOOL_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return f"Error in tool '{name}': it did not finish within {TOOL_TIMEOUT_SECONDS:g}s."
    except Exception as exc:
        return f"Error in tool '{name}': {exc}"
    if len(output) > MAX_TOOL_OUTPUT_CHARS:
        output = (
            output[:MAX_TOOL_OUTPUT_CHARS]
            + f"\n[output truncated at {MAX_TOOL_OUTPUT_CHARS} characters]"
        )
    return output


def _call_key(call: dict) -> tuple[str, str]:
    return call["name"], json.dumps(call.get("args") or {}, sort_keys=True, default=str)


def _failed_calls(messages: Sequence[BaseMessage]) -> dict[tuple[str, str], str]:
    """The tool calls that failed since the latest question, keyed by name
    and arguments, with their error text."""
    calls: dict[str, tuple[str, str]] = {}
    failed: dict[tuple[str, str], str] = {}
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = _call_key(call)
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if (
            isinstance(message, ToolMessage)
            and isinstance(message.content, str)
            and message.content.startswith("Error")
            and message.tool_call_id in calls
        ):
            text = message.content.split(REPEATED_FAILURE_NOTE)[0]
            failed.setdefault(calls[message.tool_call_id], text)
    return failed


def model_messages(
    messages: Sequence[BaseMessage], system_prompt: str
) -> list[BaseMessage]:
    """What the model sees: the current system prompt, then the conversation
    with tool results from older turns shortened.

    The system prompt is not taken from the checkpoint, so a chat whose tools
    changed (MCP servers added or removed) gets an up-to-date prompt. Threads
    created before this stored one as their first message; it is skipped.
    """
    history = [m for m in messages if not isinstance(m, SystemMessage)]
    human_positions = [i for i, m in enumerate(history) if isinstance(m, HumanMessage)]
    keep_from = (
        human_positions[-RECENT_TURNS_KEPT_IN_FULL]
        if len(human_positions) >= RECENT_TURNS_KEPT_IN_FULL
        else 0
    )
    compacted: list[BaseMessage] = []
    for index, message in enumerate(history):
        if (
            index < keep_from
            and isinstance(message, ToolMessage)
            and isinstance(message.content, str)
            and len(message.content) > OLD_TOOL_OUTPUT_CHARS
        ):
            message = message.model_copy(
                update={
                    "content": message.content[:OLD_TOOL_OUTPUT_CHARS]
                    + "\n[older tool output shortened; run the tool again for the full result]"
                }
            )
        compacted.append(message)
    return [SystemMessage(system_prompt), *_within_budget(compacted)]


def _message_chars(message: BaseMessage) -> int:
    size = len(str(message.content))
    for call in getattr(message, "tool_calls", None) or []:
        size += len(str(call.get("args", "")))
    return size


def _within_budget(history: list[BaseMessage]) -> list[BaseMessage]:
    """Drop the oldest whole turns (a question with everything after it, up
    to the next question) until the history fits HISTORY_CHAR_BUDGET. The
    latest turn is always kept, and cutting at a question keeps every tool
    call next to its result."""
    starts = [i for i, m in enumerate(history) if isinstance(m, HumanMessage)]
    total = sum(_message_chars(m) for m in history)
    cut = 0
    for start in starts[1:]:
        if total <= HISTORY_CHAR_BUDGET:
            break
        total -= sum(_message_chars(m) for m in history[cut:start])
        cut = start
    return history[cut:]


def build_graph(
    llm: LLMProvider,
    specs: list[ToolSpec],
    executors: dict[str, ToolExecutor],
    max_tool_rounds: int,
    checkpointer: BaseCheckpointSaver,
    evidence: EvidenceIndex,
    system_prompt: str,
):
    """Compile the agent's orchestration graph.

    A two-node loop: the model node asks the LLM (with the tools), and when
    the LLM requests tool calls, the tools node executes them and feeds the
    results back. Once `max_tool_rounds` rounds are used up, the LLM is
    called without tools and must answer, so the loop always terminates.

    `evidence` is the thread's citation index: the model cites chunks by
    number and the model node resolves those numbers back to real ids on the
    answer. The tools node saves it to the state after each round.

    The `checkpointer` persists each thread's state (one thread per
    chat), so a conversation continues across runs and restarts.
    """

    async def model_node(state: AgentState, writer: StreamWriter) -> dict:
        within_budget = state.get("tool_rounds", 0) < max_tool_rounds
        # When the budget is exhausted, `tools` is dropped below, which forces
        # a plain answer, and the system prompt says so. (A separate "answer
        # now" message mid-conversation is rejected by OpenAI: "system message
        # must be at the beginning".)

        deltas: list[RawDelta] = []
        async for delta in llm.stream_complete(
            to_llm_messages(
                model_messages(
                    state["messages"],
                    (
                        system_prompt
                        if within_budget
                        else system_prompt + BUDGET_EXHAUSTED_PROMPT
                    ),
                )
            ),
            tools=specs if within_budget else None,
        ):
            deltas.append(delta)
            if delta.text:
                writer({"type": "answer_delta", "text": delta.text})
        result = accumulate_result(deltas)

        tool_calls = list(result.tool_calls)
        content = result.content or ""
        if not within_budget and tool_calls:
            # Some models request tools even when none are offered. Ignoring
            # the calls keeps the thread valid; the run still has to end with
            # an answer.
            tool_calls = []
            if not content.strip():
                content = BUDGET_EXHAUSTED_ANSWER
                writer({"type": "answer_delta", "text": content})
        if not tool_calls and result.finish_reason == "length" and content:
            content += TRUNCATED_ANSWER_NOTE
            writer({"type": "answer_delta", "text": TRUNCATED_ANSWER_NOTE})

        # On the answer turn, resolve the citations the model wrote against
        # the thread's evidence and attach them to the message, so they
        # persist with it (chat_history reads them back without an index).
        citations = (
            resolve_citations(content, evidence) if content and not tool_calls else {}
        )
        # Provider round-trip data for this turn's tool calls, keyed by call
        # id. Stored opaquely on the message so it survives the checkpointed
        # state and is returned to the provider on the next request.
        provider_data = {
            call.id: call.provider_data
            for call in tool_calls
            if call.provider_data is not None
        }
        return {
            "messages": [
                AIMessage(
                    content=content,
                    tool_calls=[
                        {"name": call.name, "args": call.arguments, "id": call.id}
                        for call in tool_calls
                    ],
                    additional_kwargs={
                        "citations": citations,
                        "tool_call_provider_data": provider_data,
                    },
                )
            ]
        }

    async def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return {}

        failed = _failed_calls(state["messages"])

        async def run(call) -> ToolMessage:
            previous = failed.get(_call_key(call))
            if previous is not None:
                # The same call already failed in this question; running it
                # again would only fail again and use up the tool budget.
                content = previous + REPEATED_FAILURE_NOTE
            else:
                content = await execute_tool(
                    executors, call["name"], call.get("args") or {}
                )
            return ToolMessage(
                content=content, tool_call_id=call["id"], name=call["name"]
            )

        # The tools are read-only and independent, so a round of parallel
        # calls runs concurrently; gather preserves the model's call order.
        outputs = list(await asyncio.gather(*(run(call) for call in last.tool_calls)))
        return {
            "messages": outputs,
            "tool_rounds": state.get("tool_rounds", 0) + 1,
            "evidence": evidence.to_dict(),
        }

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if (
            isinstance(last, AIMessage)
            and last.tool_calls
            and state.get("tool_rounds", 0) < max_tool_rounds
        ):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
