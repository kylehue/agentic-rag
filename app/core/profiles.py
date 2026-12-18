"""Per-chat profile management.

A chat has exactly one pipeline (a `Profile`), built from a persisted
`PipelineConfig`. This registry:
- resolves a chat's profile on demand (`get_or_create`): it reads the
  persisted config, or falls back to the server defaults for a fresh chat.
- applies a client-supplied config change (`apply`): validates (the embedder
  lock), builds a new profile, swaps it in, and persists.
- disposes a profile (`dispose`): on a config change, the old profile is
  disposed (collections preserved); on a chat delete, the profile is disposed
  with `drop_collections=True` (its Chroma collections are dropped).

The registry is on `app.state`; the API's `get_profile` dependency reads from
it.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Callable

from app.api_schemas.config import PipelineConfig, PipelineConfigUpdate
from app.core.container import Backbone, Profile
from app.database import CHAT_CONFIGS_TABLE_NAME, CHUNK_TABLE_NAME
from app.errors.config import ConfigConflictError, ConfigError
from app.store_sql.base import SqlStorage
from app.utils.urls import UnsafeUrlError, check_outbound_url

DEFAULT_EMBEDDER_LOCK_MESSAGE = (
    "The text and image embedder models are locked for this chat: it already "
    "has ingested chunks, which were embedded with the current models. "
    "Change them only before any ingestion, or delete the chat and start over."
)


class ProfileRegistry:
    """The per-chat profile cache + persistence.

    Thread-safe in an asyncio sense: one lock guards the cache and all
    profile builds/switches. A chat's profile, once built, is stable for the
    lifetime of the app (unless `apply` replaces it).
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        sql_storage: SqlStorage,
        build_profile: Callable[[PipelineConfig, Backbone, str], Profile],
    ) -> None:
        self._backbone = backbone
        self._sql = sql_storage
        self._build_profile = build_profile
        self._profiles: dict[str, Profile] = {}
        self._lock = asyncio.Lock()

    @property
    def backbone(self) -> Backbone:
        return self._backbone

    def live_profiles(self) -> list[tuple[str, Profile]]:
        """The (chat_id, profile) pairs currently resolved, snapshot without
        the lock (used by `find_ingest_job` to scan live queues)."""
        return list(self._profiles.items())

    # --- resolution ---

    async def get_config(self, chat_id: str) -> PipelineConfig:
        """The chat's effective config without resolving its profile: the
        live profile's config if it is in memory, else the persisted config,
        else the server defaults (a fresh chat that has not been touched).

        Does not persist or build anything, so it is safe to call on a GET.
        """
        async with self._lock:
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
        async with self._lock:
            profile = self._profiles.get(chat_id)
            if profile is not None:
                return profile

            config = await self._load_config(chat_id)
            if config is None:
                config = PipelineConfig.default(self._backbone.settings)
                await self._save_config(chat_id, config)

            profile = self._build_profile(config, self._backbone, chat_id)
            await profile.start()
            self._profiles[chat_id] = profile
            return profile

    async def apply(
        self, chat_id: str, update: PipelineConfigUpdate
    ) -> Profile:
        """Apply a client-supplied config change to the chat.

        Validates the embedder lock (changing the text or image embedder model
        after the chat has ingested chunks is a 409), builds a new profile,
        swaps it in, and persists the new effective config.

        The "current" config is the in-memory profile's config when the
        profile is live, else the persisted config, else the server defaults
        (a fresh chat that has not been resolved yet). All three are in sync
        because `get_or_create` persists defaults on first resolution and
        `apply` persists after each change.
        """
        async with self._lock:
            profile = self._profiles.get(chat_id)
            if profile is not None:
                current = profile.config
            else:
                persisted = await self._load_config(chat_id)
                current = persisted or PipelineConfig.default(self._backbone.settings)

            new_config = update.applies_to(current)
            await self._validate_urls(current, new_config)
            await self._validate_embedder_lock(chat_id, current, new_config)

            # A no-op change: nothing actually differs. Return the live
            # profile (or the current effective config) without rebuilding,
            # so a "Save" with no edits does not churn the pipeline or the
            # checkpointer.
            if new_config == current:
                live = self._profiles.get(chat_id)
                if live is not None:
                    return live

            old_profile = self._profiles.pop(chat_id, None)
            if old_profile is not None:
                await old_profile.dispose(drop_collections=False)

            new_profile = self._build_profile(new_config, self._backbone, chat_id)
            await new_profile.start()
            self._profiles[chat_id] = new_profile

            await self._save_config(chat_id, new_config)
            return new_profile

    async def dispose(self, chat_id: str, *, drop_collections: bool = True) -> None:
        """Dispose the chat's profile, dropping its Chroma collections."""
        async with self._lock:
            profile = self._profiles.pop(chat_id, None)
            if profile is not None:
                await profile.dispose(drop_collections=drop_collections)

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
        known = {current.llm.base_url, *(server.url for server in current.mcp_servers)}
        new_urls = [
            url
            for url in (proposed.llm.base_url, *(s.url for s in proposed.mcp_servers))
            if url not in known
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
        # The chat has ingested chunks; changing the embedder model would
        # leave the collection with mixed-vector-space data.
        chunks = await self._sql.get_all(
            CHUNK_TABLE_NAME,
            condition=lambda t: t.c.chat_id == chat_id,
            limit=1,
        )
        if chunks:
            raise ConfigConflictError(DEFAULT_EMBEDDER_LOCK_MESSAGE)
        # No chunks yet: the change is allowed (it only affects future
        # ingestion).
