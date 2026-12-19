from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.auth import require_user
from app.api_schemas.chat import ChatCreated, ChatInfo, ChatMessage, ChatRename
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


@router.patch("/{chat_id}", response_model=ChatInfo)
async def rename_chat(
    chat_id: str,
    body: ChatRename,
    request: Request,
    user: str = Depends(require_user),
):
    """Rename a chat."""
    chat_service = get_backbone(request).chat_service
    await chat_service.get_or_create(user, chat_id)  # 404 / 403
    if not body.title.strip():
        raise HTTPException(status_code=422, detail="The title can't be blank.")
    await chat_service.set_title(chat_id, body.title)
    chat = next(
        c for c in await chat_service.list_chats(user) if c["chat_id"] == chat_id
    )
    return ChatInfo(**chat)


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
    """Delete a chat entirely: running work, its files, chunks, vectors,
    conversation history, and config."""
    chat_service = get_backbone(request).chat_service
    owner = await chat_service.username_of(chat_id)
    if owner is None:
        raise ChatNotFoundError(chat_id)
    if owner != user:
        raise ChatForbiddenError(chat_id)
    await get_registry(request).delete_chat(chat_id)
    await chat_service.delete(chat_id)
