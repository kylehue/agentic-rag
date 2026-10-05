"""FastAPI dependencies for the RAG API.

`resolve_profile` is the single seam between the API layer and the per-chat
pipeline: endpoints call it with their resolved `chat_id` and `user`, and get
back the chat's started `Profile` (its `rag_service` and `agent_service`).
Because it always runs on the chat's current profile, a client reconfigured
the chat (via `PUT /chats/{chat_id}/config`) and it takes effect on the next
request, without a restart.
"""

from fastapi import Request

from app.core.container import Backbone, Profile
from app.core.profiles import ProfileRegistry
from app.utils.queue import Job


def get_backbone(request: Request) -> Backbone:
    """The shared backbone, on `app.state` (set by the lifespan)."""
    return request.app.state.backbone


def get_registry(request: Request) -> ProfileRegistry:
    """The per-chat profile registry, on `app.state` (set by the lifespan)."""
    return request.app.state.registry


async def resolve_profile(
    request: Request, user: str, *, chat_id: str | None = None
) -> Profile:
    """The `Profile` for `chat_id`, owned by `user`.

    The chat is resolved with the same ownership check the existing endpoints
    use (`get_or_create`): it is created when `chat_id` is absent, a 404 when
    unknown, and a 403 when it belongs to another user. Returns the resolved,
    started profile, whose `chat_id` is the resolved one.
    """
    backbone = get_backbone(request)
    registry = get_registry(request)
    resolved = await backbone.chat_service.get_or_create(user, chat_id)
    return await registry.get_or_create(resolved)


def find_ingest_job(registry: ProfileRegistry, job_id: str) -> tuple[str, Job] | None:
    """A live ingest job by id, and the chat it belongs to.

    Ingest queues are per-chat (each profile's `RagService` owns one), so a
    job can only be addressed through its chat. This scans the live profiles'
    queues; a job is only reachable for the lifetime of the process and while
    its chat's profile is resolved.
    """
    for chat_id, profile in registry.live_profiles():
        job = profile.rag_service.get_ingest_job(job_id)
        if job is not None:
            return chat_id, job
    return None
