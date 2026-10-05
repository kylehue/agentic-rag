from fastapi import APIRouter, Depends, Request

from app.api.auth import require_user
from app.api_schemas.chat import ChatCreated, ChatInfo, ChatMessage
from app.core.container import Profile
from app.dependencies import get_backbone, get_registry, resolve_profile
from app.errors.chat import ChatForbiddenError, ChatNotFoundError

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.get("")
async def list_chats(request: Request, user: str = Depends(require_user)):
    """The caller's chats with their ingested sources. Pick one and send its
    `chat_id` to the RAG endpoints to continue that conversation."""
    backbone = get_backbone(request)
    chats = await backbone.chat_service.list_chats(user)
    return [ChatInfo(**chat) for chat in chats]


@router.post("", status_code=201)
async def create_chat(request: Request, user: str = Depends(require_user)):
    """Start a new chat (the RAG endpoints also auto-create one)."""
    backbone = get_backbone(request)
    chat_id = await backbone.chat_service.create(user)
    return ChatCreated(chat_id=chat_id)


@router.get(
    "/{chat_id}/messages",
    response_model=list[ChatMessage],
    response_model_exclude_none=True,
)
async def chat_messages(
    chat_id: str, request: Request, user: str = Depends(require_user)
):
    """The chat's conversation history, read from the agent's checkpointer, in
    the same order and shape it was streamed: user questions, tool calls, tool
    results, and answers (with their citations)."""
    profile: Profile = await resolve_profile(request, user, chat_id=chat_id)
    return [
        ChatMessage(**message)
        for message in await profile.agent_service.chat_history(chat_id)
    ]


@router.delete("/{chat_id}", status_code=204)
async def delete_chat(
    chat_id: str, request: Request, user: str = Depends(require_user)
):
    """Delete a chat entirely: its files, chunks, vectors, and conversation
    history. Drops the chat's per-profile Chroma collections so they do not
    accumulate on deleted chats."""
    profile: Profile = await resolve_profile(request, user, chat_id=chat_id)
    await profile.agent_service.delete_chat(chat_id)
    await get_backbone(request).chat_service.delete(chat_id)
    # Drop the profile's Chroma collections (its data is already gone from
    # the shared SQL store via `agent_service.delete_chat`).
    await get_registry(request).dispose(chat_id, drop_collections=True)
