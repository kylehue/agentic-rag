from fastapi import APIRouter, Depends

from app.api.auth import require_user
from app.api_schemas.config import (
    ChatConfigResponse,
    PipelineConfigUpdate,
    for_display,
)
from app.core.profiles import ProfileRegistry
from app.dependencies import get_backbone, get_registry
from app.core.container import Backbone
from app.errors.chat import ChatForbiddenError, ChatNotFoundError

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.get("/{chat_id}/config", response_model=ChatConfigResponse)
async def get_chat_config(
    chat_id: str,
    user: str = Depends(require_user),
    backbone: Backbone = Depends(get_backbone),
    registry: ProfileRegistry = Depends(get_registry),
):
    """The chat's effective pipeline config (secrets masked).

    Does not build or start the chat's profile: it reads the persisted config
    (or the live one), so a GET is cheap. 404/403 on an unknown or foreign
    chat.
    """
    owner = await backbone.chat_service.username_of(chat_id)
    if owner is None:
        raise ChatNotFoundError(chat_id)
    if owner != user:
        raise ChatForbiddenError(chat_id)
    config = await registry.get_config(chat_id)
    return ChatConfigResponse(
        chat_id=chat_id, config=for_display(config, backbone.settings)
    )


@router.put("/{chat_id}/config", response_model=ChatConfigResponse, status_code=200)
async def update_chat_config(
    chat_id: str,
    update: PipelineConfigUpdate,
    user: str = Depends(require_user),
    backbone: Backbone = Depends(get_backbone),
    registry: ProfileRegistry = Depends(get_registry),
):
    """Apply a partial config change to the chat, building and swapping its
    pipeline profile, and persisting the new effective config.

    The text and image embedder models are locked once the chat has ingested
    chunks (changing them would leave the collection with mixed-vector-space
    data); a change then is a 409. A no-op change returns the current config
    without rebuilding. The response is the new effective config (masked).
    """
    owner = await backbone.chat_service.username_of(chat_id)
    if owner is None:
        raise ChatNotFoundError(chat_id)
    if owner != user:
        raise ChatForbiddenError(chat_id)

    profile = await registry.apply(chat_id, update)
    return ChatConfigResponse(
        chat_id=chat_id, config=for_display(profile.config, backbone.settings)
    )
