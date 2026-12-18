import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.auth import require_user
from app.api.sse import sse_frame, with_keepalive
from app.api_schemas.rag import (
    ChatAnswerSchema,
    RagAnswerRequestSchema,
    RagAnswerSchema,
    RagStopRequestSchema,
    RagStopResponseSchema,
)
from app.core.logging import redact
from app.dependencies import get_backbone, resolve_profile
from app.errors.agent import ChatBusyError, describe_run_error
from app.errors.chat import ChatForbiddenError, ChatNotFoundError
from app.models.rag import RagAnswer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/answer", response_model=ChatAnswerSchema)
async def answer(
    request: Request,
    payload: RagAnswerRequestSchema,
    user: str = Depends(require_user),
):
    # The chat (created if not given) is both the conversation thread and
    # the retrieval scope.
    profile = await resolve_profile(request, user, chat_id=payload.chat_id)
    await get_backbone(request).chat_service.ensure_title(profile.chat_id, payload.query)
    result = await profile.agent_service.ask(payload.query, chat_id=profile.chat_id)
    return ChatAnswerSchema(
        chat_id=profile.chat_id,
        query=result.query,
        answer=result.answer,
        chunk_refs=result.chunk_refs,
    )


@router.post("/answer/stream")
async def answer_stream(
    request: Request,
    payload: RagAnswerRequestSchema,
    user: str = Depends(require_user),
):
    """The agent run as a server-sent event stream.

    Takes the same JSON body as /rag/answer. The first frame is a `chat`
    frame naming the chat (created if the request had none), followed by an
    `answer_delta` frame per streamed token, a `tool_call` frame per tool
    the agent requests, a `tool_result` frame per result it reads, and one
    final `answer` frame carrying the full answer. If the run fails, the
    stream ends with an `error` frame (`{"detail": ...}`) instead.
    """
    profile = await resolve_profile(request, user, chat_id=payload.chat_id)
    chat_id = profile.chat_id
    if profile.agent_service.is_running(chat_id):
        raise ChatBusyError(chat_id)
    await get_backbone(request).chat_service.ensure_title(chat_id, payload.query)

    async def generate():
        yield sse_frame("chat", {"chat_id": chat_id})
        try:
            async for event in profile.agent_service.ask_stream(
                payload.query, chat_id=chat_id
            ):
                if event.name == "answer" and isinstance(event.payload, RagAnswer):
                    body = RagAnswerSchema.model_validate(event.payload).model_dump(
                        mode="json"
                    )
                    body["chat_id"] = chat_id
                else:
                    body = event.payload
                yield sse_frame(event.name, body)
        except Exception as exc:
            # Headers are already sent, so the failure goes in the stream.
            logger.exception("Answer stream failed for chat %s", chat_id)
            yield sse_frame(
                "error", {"detail": redact(describe_run_error(exc))}
            )

    return StreamingResponse(with_keepalive(generate()), media_type="text/event-stream")


@router.post("/stop", response_model=RagStopResponseSchema)
async def stop(
    request: Request,
    payload: RagStopRequestSchema,
    user: str = Depends(require_user),
):
    """Interrupt the in-flight answer on a chat, if there is one. Only the
    chat's owner may stop it."""
    backbone = get_backbone(request)
    owner = await backbone.chat_service.username_of(payload.chat_id)
    if owner is None:
        raise ChatNotFoundError(payload.chat_id)
    if owner != user:
        raise ChatForbiddenError(payload.chat_id)
    profile = await resolve_profile(request, user, chat_id=payload.chat_id)
    stopped = await profile.agent_service.stop(profile.chat_id)
    return RagStopResponseSchema(chat_id=payload.chat_id, stopped=stopped)
