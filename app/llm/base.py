from __future__ import annotations

import abc
import json
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

# ImageContent is re-exported: it is one of the message content parts callers
# build ChatMessages from.
from app.models.content import ContentPart, ImageContent  # noqa: F401

Role = Literal["system", "user", "assistant", "tool"]
ReasoningLevel = Literal["none", "low", "medium", "high"]


@dataclass(frozen=True)
class CompletionOptions:
    """Per-call, provider-neutral generation parameters.

    Every field is optional; ``None`` means "leave it to the provider/model
    default". Set only what you want to change. Providers map each field to
    their native parameter and ignore the unset ones.
    """

    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning: ReasoningLevel | None = None


# Set in a tool call's arguments when the model's argument JSON could not be
# parsed; the agent then tells the model instead of calling the tool with {}.
INVALID_ARGUMENTS_KEY = "__invalid_arguments__"


class StructuredOutputError(Exception):
    """The model did not produce output matching the requested schema."""


# --- wire types ---


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the model."""

    id: str
    name: str
    arguments: dict
    # Opaque, provider-specific data that must be returned to the provider
    # with this tool call in a later request. The engine and the other
    # providers carry it without inspecting its contents; None when the
    # provider needs no round-trip data.
    provider_data: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolSpec:
    """A tool offered to the model: name, description, JSON-schema arguments."""

    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ChatMessage:
    """One chat message in the wire format.

    ``content`` is a plain string or a list of text and image parts
    (an image-only message is ``[ImageContent(...)]``, never a bare
    ``ImageContent``).
    """

    role: Role
    content: str | list[ContentPart] = ""
    tool_calls: tuple[ToolCall, ...] = ()  # assistant messages only
    tool_call_id: str | None = None  # tool result messages only


@dataclass(frozen=True)
class RawResult:
    """The raw outcome of one completion call."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None


@dataclass(frozen=True)
class RawDelta:
    """One increment of a streamed completion.

    A piece of text, one complete tool call, or both empty (a keep-alive).
    Tool calls are yielded whole: the provider assembles the streamed
    fragments (id, name, JSON argument pieces) before yielding them.
    `finish_reason` is set once, normalized to "stop", "length" or
    "tool_calls" where the provider says so.
    """

    text: str = ""
    tool_call: ToolCall | None = None
    finish_reason: str | None = None


def accumulate_result(deltas: Iterable[RawDelta]) -> RawResult:
    """Assemble the raw result of a streamed completion from its deltas."""
    parts = list(deltas)
    content = "".join(delta.text for delta in parts)
    tool_calls = tuple(
        delta.tool_call for delta in parts if delta.tool_call is not None
    )
    finish_reason = next(
        (delta.finish_reason for delta in reversed(parts) if delta.finish_reason),
        None,
    )
    return RawResult(
        content=content, tool_calls=tool_calls, finish_reason=finish_reason
    )


@dataclass(frozen=True)
class ChatResult:
    """What a chat turn produced: text, a tool call, or both."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def _extract_json(content: str):
    """Parse JSON from a model reply, tolerating a wrapping code fence."""
    content = content.strip()
    if content.startswith("```"):
        content = content.removeprefix("```")
        if "\n" in content:
            content = content.split("\n", 1)[1]
        if content.rstrip().endswith("```"):
            content = content.rstrip()[:-3]
    return json.loads(content)


# --- the provider ---


class LLMProvider(abc.ABC):
    """Provider-neutral LLM interface.

    Providers implement one raw primitive, `stream_complete` (a token-level
    stream of `RawDelta`s). Everything else is concrete here: `complete` accumulates the
    stream into one `RawResult` (one execution, two consumers, like the
    agent's `ask_stream`/`ask`), and `answer` (plain text), `chat` (native
    tool calling), and `structured` (native JSON-schema output, validated
    with pydantic) are thin compositions of it. Callers that need a
    combination none of those provide (e.g. tools and a JSON schema in the
    same call) use `complete` directly.

    Messages carry text and image parts (vision); no other binary
    attachments are ever sent to the LLM.
    """

    # --- public API ---

    @abc.abstractmethod
    async def stream_complete(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        json_schema: dict | None = None,
        options: CompletionOptions | None = None,
    ) -> AsyncIterator[RawDelta]:
        """One streamed completion against the provider's API.

        The lowest-level public entry point: yields the reply token by
        token (`RawDelta.text`) and each tool call whole, as the provider
        produces them. Accepts any combination of `tools`, `json_schema`,
        and per-call `options` (temperature, max output tokens, reasoning).
        """
        raise NotImplementedError
        yield  # pragma: no cover - marks this as an abstract async generator

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        json_schema: dict | None = None,
        options: CompletionOptions | None = None,
    ) -> RawResult:
        """One raw completion: the accumulated result of `stream_complete`."""
        deltas = [
            delta
            async for delta in self.stream_complete(
                messages, tools=tools, json_schema=json_schema, options=options
            )
        ]
        return accumulate_result(deltas)

    async def answer(
        self,
        query: str,
        *,
        options: CompletionOptions | None = None,
    ) -> str:
        """Generate an answer from a text prompt."""
        result = await self.complete(
            [ChatMessage(role="user", content=query)], options=options
        )
        return result.content

    async def chat(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        *,
        options: CompletionOptions | None = None,
    ) -> ChatResult:
        """One chat turn, using native tool calling when tools are offered."""
        if not tools:
            result = await self.complete(messages, options=options)
            return ChatResult(content=result.content)

        result = await self.complete(messages, tools=tools, options=options)
        return ChatResult(content=result.content, tool_calls=list(result.tool_calls))

    async def structured(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel],
        *,
        options: CompletionOptions | None = None,
    ) -> BaseModel:
        """One completion that must return an instance of `schema`.

        Uses the model's native JSON-schema response format and validates
        the reply with pydantic. Raises StructuredOutputError when the
        reply does not match.
        """
        result = await self.complete(
            messages, json_schema=schema.model_json_schema(), options=options
        )
        try:
            return schema.model_validate(_extract_json(result.content))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise StructuredOutputError(
                f"Model did not produce valid {schema.__name__}: {exc}"
            ) from exc
