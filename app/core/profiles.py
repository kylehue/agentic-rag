"""Per-chat profile management.

A chat has exactly one pipeline (a `Profile`), built from a persisted
`PipelineConfig`. This registry:
- resolves a chat's profile on demand (`get_or_create`): it reads the
  persisted config, or falls back to the server defaults for a fresh chat.
- applies a client-supplied config change (`apply`): validates (URLs, the
  embedder lock), builds and starts the new profile, swaps it in, persists,
  and retires the old one once it is idle.
- deletes a chat (`delete_chat`): its data, history, vectors and config.
- keeps at most `max_profiles` profiles alive, retiring the least recently
  used idle ones.

The registry is on `app.state`; the API's `resolve_profile` dependency reads
from it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable

from app.api_schemas.config import PipelineConfig, PipelineConfigUpdate, collection_name
from app.core.container import Backbone, Profile
from app.database import CHAT_CONFIGS_TABLE_NAME, CHUNK_TABLE_NAME
from app.errors.config import ConfigConflictError, ConfigError
from app.services.ingestion import delete_chat_records
from app.store_sql.base import SqlStorage
from app.utils.urls import UnsafeUrlError, check_outbound_url

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDER_LOCK_MESSAGE = (
    "The text and image embedder models are locked for this chat: it already "
    "has ingested chunks, which were embedded with the current models. "
    "Change them only before any ingestion, or delete the chat and start over."
)
INGEST_RUNNING_MESSAGE = (
    "The embedder models can't change while files are being ingested into "
    "this chat. Wait for the ingestion to finish."
)

# How long a retired profile may wait for its in-flight answer to finish
# before it is closed anyway.
RETIRE_WAIT_SECONDS = 600.0


class ProfileRegistry:
    """The per-chat profile cache + persistence.

    Each chat has its own lock, so building one chat's profile (which can
    load models and connect to MCP servers) never blocks requests for other
    chats. The cache is an LRU capped at `max_profiles`.
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        sql_storage: SqlStorage,
        build_profile: Callable[[PipelineConfig, Backbone, str], Profile],
        max_profiles: int = 64,
    ) -> None:
        self._backbone = backbone
        self._sql = sql_storage
        self._build_profile = build_profile
        self._max_profiles = max_profiles
        self._profiles: OrderedDict[str, Profile] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}
        self._retiring: set[asyncio.Task] = set()

    @property
    def backbone(self) -> Backbone:
        return self._backbone

    def live_profiles(self) -> list[tuple[str, Profile]]:
        """The (chat_id, profile) pairs currently resolved."""
        return list(self._profiles.items())

    def _lock(self, chat_id: str) -> asyncio.Lock:
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = self._locks[chat_id] = asyncio.Lock()
        return lock

    # --- resolution ---

    async def get_config(self, chat_id: str) -> PipelineConfig:
        """The chat's effective config without resolving its profile: the
        live profile's config if it is in memory, else the persisted config,
        else the server defaults (a fresh chat that has not been touched).

        Does not persist or build anything, so it is safe to call on a GET.
        """
        profile = self._profiles.get(chat_id)
        if profile is not None:
            return profile.config
        persisted = await self._load_config(chat_id)
        return persisted or PipelineConfig.default(self._backbone.settings)

    async def get_or_create(self, chat_id: str) -> Profile:
        """The chat's profile, resolved and started.

        For a fresh chat (no persisted config), the server defaults are used
        and persisted. For a returning chat, the persisted config is loaded.
        """
        profile = self._profiles.get(chat_id)
        if profile is not None:
            self._profiles.move_to_end(chat_id)
            return profile

        async with self._lock(chat_id):
            profile = self._profiles.get(chat_id)
            if profile is not None:
                return profile

            config = await self._load_config(chat_id)
            if config is None:
                config = PipelineConfig.default(self._backbone.settings)
                await self._save_config(chat_id, config)

            profile = await self._build_and_start(config, chat_id)
            self._profiles[chat_id] = profile
        self._evict_idle()
        return profile

    async def apply(self, chat_id: str, update: PipelineConfigUpdate) -> Profile:
        """Apply a client-supplied config change to the chat.

        Validates new endpoint URLs and the embedder lock (changing the text
        or image embedder model after the chat has ingested chunks, or while
        it is ingesting, is a 409). The new profile is built and started
        before the old one is touched, so a failed build leaves the chat as
        it was. The old profile is closed once its in-flight answer (if any)
        is done.
        """
        async with self._lock(chat_id):
            profile = self._profiles.get(chat_id)
            if profile is not None:
                current = profile.config
            else:
                persisted = await self._load_config(chat_id)
                current = persisted or PipelineConfig.default(self._backbone.settings)

            new_config = update.applies_to(current)
            await self._validate_urls(current, new_config)
            await self._validate_embedder_lock(chat_id, current, new_config)

            # A no-op change: return the live profile without rebuilding, so
            # a "Save" with no edits does not churn the pipeline.
            if new_config == current and profile is not None:
                return profile

            new_profile = await self._build_and_start(new_config, chat_id)
            old_profile = self._profiles.pop(chat_id, None)
            self._profiles[chat_id] = new_profile
            await self._save_config(chat_id, new_config)
            if old_profile is not None:
                await self._retire(chat_id, old_profile)
            return new_profile

    async def dispose(self, chat_id: str, *, drop_collections: bool = True) -> None:
        """Dispose the chat's live profile, optionally dropping its Chroma
        collections."""
        async with self._lock(chat_id):
            profile = self._profiles.pop(chat_id, None)
            if profile is not None:
                await profile.dispose(drop_collections=drop_collections)

    async def delete_chat(self, chat_id: str) -> None:
        """Delete everything a chat owns: running work, its live profile,
        files, chunks, vectors, conversation history, and config. The chat
        row itself is removed by the caller (`ChatService.delete`).

        Doesn't need the chat's profile, so it never loads models or
        connects to MCP servers just to delete.
        """
        backbone = self._backbone
        async with self._lock(chat_id):
            await backbone.ingest_queue.cancel(chat_id)
            backbone.ingest_queue.forget(chat_id)

            profile = self._profiles.pop(chat_id, None)
            if profile is not None:
                await profile.agent_service.stop(chat_id)
                await profile.dispose(drop_collections=True)
            for suffix in ("text", "image"):
                try:
                    await asyncio.to_thread(
                        backbone.chroma_client.delete_collection,
                        name=collection_name(chat_id, suffix),
                    )
                except Exception:  # the collection may not exist
                    pass

            await delete_chat_records(
                backbone.sql_storage, backbone.file_storage, chat_id
            )
            await backbone.checkpointer.adelete_thread(chat_id)
            await self._sql.delete(
                CHAT_CONFIGS_TABLE_NAME,
                condition=lambda t: t.c.chat_id == chat_id,
            )
        self._locks.pop(chat_id, None)

    async def close(self) -> None:
        """Dispose every live profile (application shutdown)."""
        for task in list(self._retiring):
            task.cancel()
        for chat_id, profile in list(self._profiles.items()):
            try:
                await profile.dispose(drop_collections=False)
            except Exception:
                logger.warning(
                    "Disposing the profile of %s failed", chat_id, exc_info=True
                )
        self._profiles.clear()

    # --- lifecycle helpers ---

    async def _build_and_start(self, config: PipelineConfig, chat_id: str) -> Profile:
        # Building can load model weights (seconds, plus a download the first
        # time), so it runs in a worker thread instead of on the event loop.
        try:
            profile = await asyncio.to_thread(
                self._build_profile, config, self._backbone, chat_id
            )
        except ConfigError:
            raise
        except Exception as exc:
            logger.exception("Building the profile of chat %s failed", chat_id)
            raise ConfigError(f"Could not build the chat's pipeline: {exc}") from exc
        await profile.start()
        return profile

    @staticmethod
    def _is_busy(chat_id: str, profile: Profile) -> bool:
        return profile.agent_service.is_running(chat_id)

    async def _retire(self, chat_id: str, profile: Profile) -> None:
        """Close a replaced profile now if it is idle, else once its
        in-flight answer finishes."""
        if not self._is_busy(chat_id, profile):
            await profile.dispose(drop_collections=False)
            return

        async def wait_then_dispose() -> None:
            deadline = time.monotonic() + RETIRE_WAIT_SECONDS
            while self._is_busy(chat_id, profile) and time.monotonic() < deadline:
                await asyncio.sleep(1)
            await profile.dispose(drop_collections=False)

        task = asyncio.create_task(wait_then_dispose())
        self._retiring.add(task)
        task.add_done_callback(self._retiring.discard)

    def _evict_idle(self) -> None:
        """Retire least recently used idle profiles beyond the cap. A profile
        with an answer in flight or ingest jobs pending is kept."""
        if len(self._profiles) <= self._max_profiles:
            return
        for chat_id in list(self._profiles):
            if len(self._profiles) <= self._max_profiles:
                break
            profile = self._profiles[chat_id]
            lock = self._locks.get(chat_id)
            if (
                self._is_busy(chat_id, profile)
                or self._backbone.ingest_queue.has_active(chat_id)
                or (lock is not None and lock.locked())
            ):
                continue
            del self._profiles[chat_id]
            task = asyncio.create_task(profile.dispose(drop_collections=False))
            self._retiring.add(task)
            task.add_done_callback(self._retiring.discard)

    # --- persistence ---

    async def _load_config(self, chat_id: str) -> PipelineConfig | None:
        row = await self._sql.get(
            CHAT_CONFIGS_TABLE_NAME,
            condition=lambda t: t.c.chat_id == chat_id,
        )
        if row is None:
            return None
        config = PipelineConfig.model_validate(json.loads(row["config_json"]))
        return config.without_server_secrets(self._backbone.settings)

    async def _save_config(self, chat_id: str, config: PipelineConfig) -> None:
        await self._sql.upsert(
            CHAT_CONFIGS_TABLE_NAME,
            [
                {
                    "chat_id": chat_id,
                    "config_json": config.model_dump_json(),
                    "updated_at": time.time(),
                }
            ],
            conflict_columns=["chat_id"],
        )

    # --- validation ---

    async def _validate_urls(
        self, current: PipelineConfig, proposed: PipelineConfig
    ) -> None:
        """Check every endpoint URL the update introduces. The server's own
        defaults are trusted, so only URLs that changed are checked."""
        names = [server.name for server in proposed.mcp_servers]
        for server in proposed.mcp_servers:
            if names.count(server.name) > 1:
                raise ConfigError(f"Two MCP servers are named '{server.name}'.")
            if not server.url:
                raise ConfigError(f"MCP server '{server.name}' needs a URL.")
        known = {current.llm.base_url, *(server.url for server in current.mcp_servers)}
        new_urls = [
            url
            for url in (proposed.llm.base_url, *(s.url for s in proposed.mcp_servers))
            if url and url not in known
        ]
        allow_private = self._backbone.settings.ALLOW_PRIVATE_NETWORK_URLS
        for url in new_urls:
            try:
                await asyncio.to_thread(
                    check_outbound_url, url, allow_private=allow_private
                )
            except UnsafeUrlError as exc:
                raise ConfigError(str(exc)) from exc

    async def _validate_embedder_lock(
        self,
        chat_id: str,
        current: PipelineConfig,
        proposed: PipelineConfig,
    ) -> None:
        if (
            current.text_embedder_model == proposed.text_embedder_model
            and current.image_embedder_model == proposed.image_embedder_model
        ):
            return
        # Chunks being ingested now were embedded (or will be) with the
        # current models, even though none are committed yet.
        if self._backbone.ingest_queue.has_active(chat_id):
            raise ConfigConflictError(INGEST_RUNNING_MESSAGE)
        # The chat has ingested chunks; changing the embedder model would
        # leave the collection with mixed-vector-space data.
        chunks = await self._sql.get_all(
            CHUNK_TABLE_NAME,
            condition=lambda t: t.c.chat_id == chat_id,
            limit=1,
        )
        if chunks:
            raise ConfigConflictError(DEFAULT_EMBEDDER_LOCK_MESSAGE)
