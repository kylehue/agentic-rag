"""Tests for the per-chat profile architecture: the backbone, the profile
registry (resolve / apply / embedder lock / dispose), the `build_profile`
wiring, and the `/chats/{id}/config` endpoints.

These run without loading the real model weights: `build_profile` is stubbed
for the registry and endpoint tests (it would otherwise download fastembed /
CLIP / the reranker). One test exercises the real `build_profile` against a
backbone whose model getters are stubbed, so the wiring is checked end to end.

Follows the repo's async test style: sync test functions that drive an inner
async closure via `asyncio.run`.
"""

import asyncio
import json

import pytest
from httpx import ASGITransport, AsyncClient

from app.api_schemas.config import (
    LlmConfigUpdate,
    McpServerConfig,
    McpServerConfigUpdate,
    PipelineConfig,
    PipelineConfigUpdate,
    collection_name,
)
from app.core.container import Backbone, build_profile
from app.core.main import create_app
from app.core.profiles import ProfileRegistry
from app.database import CHUNK_TABLE_NAME, CHAT_CONFIGS_TABLE_NAME
from app.errors.config import ConfigConflictError
from app.services.rag import RagService
from app.services.rag_agent import RagAgentService


def _make_settings(tmp_path):
    from app.core.config import Settings

    return Settings(
        SQL_LOCAL_STORAGE_DIR=str(tmp_path / "sql"),
        FILE_LOCAL_STORAGE_DIR=str(tmp_path / "file"),
        VECTOR_LOCAL_STORAGE_DIR=str(tmp_path / "vector"),
        AGENT_LOCAL_STORAGE_DIR=str(tmp_path / "agent"),
        MCP_SERVERS=[],
        PRELOAD_MODELS=False,
        _env_file=None,
    )


def _default_config(settings):
    return PipelineConfig.default(settings)


def _fake_build_profile():
    """A stand-in profile builder that records the config it was given,
    without loading models or MCP. The object carries just enough for the
    registry (`.config`, `.start()`, `.dispose()`) and the endpoints
    (`.rag_service`, `.agent_service`)."""

    class FakeAgentService:
        """The part of RagAgentService the registry calls."""

        def is_running(self, chat_id):
            return False

        async def stop(self, chat_id):
            return False

    class FakeProfile:
        def __init__(self, chat_id, config, backbone):
            self.chat_id = chat_id
            self.config = config
            self.backbone = backbone
            self.rag_service = object()  # not exercised by the config endpoints
            self.agent_service = FakeAgentService()
            self.started = False
            self.disposed = False
            self.drop_collections = False

        async def start(self):
            self.started = True

        async def dispose(self, *, drop_collections=False):
            self.disposed = True
            self.drop_collections = drop_collections

    built: list[FakeProfile] = []

    def builder(config, backbone, chat_id):
        p = FakeProfile(chat_id, config, backbone)
        built.append(p)
        return p

    return builder, built


async def _env(tmp_path):
    settings = _make_settings(tmp_path)
    backbone = Backbone(settings)
    await backbone.start()
    builder, built = _fake_build_profile()
    registry = ProfileRegistry(
        backbone=backbone, sql_storage=backbone.sql_storage, build_profile=builder
    )
    await backbone.auth_service.register("alice", "secret123")
    return {
        "settings": settings,
        "backbone": backbone,
        "registry": registry,
        "built": built,
    }


def test_collection_name_is_chat_scoped():
    a = collection_name("abcd1234", "text")
    b = collection_name("abcd1234", "image")
    c = collection_name("efef5678", "text")
    assert a != b
    assert a != c
    assert a.endswith("-text")
    assert b.endswith("-image")
    # Invalid chars are stripped so the name is always Chroma-safe.
    assert collection_name("ABC-123!", "text") == "abc-123-text"


def test_get_or_create_persists_defaults_and_builds_profile(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            config = _default_config(env["settings"])
            profile = await registry.get_or_create("chat-1")
            assert profile.started is True
            row = await env["backbone"].sql_storage.get(
                CHAT_CONFIGS_TABLE_NAME, condition=lambda t: t.c.chat_id == "chat-1"
            )
            assert row is not None
            loaded = PipelineConfig.model_validate(json.loads(row["config_json"]))
            assert loaded.llm.model == config.llm.model
            assert loaded.retrieval_top_k == config.retrieval_top_k
            # A second resolve reuses the same profile (no rebuild).
            same = await registry.get_or_create("chat-1")
            assert same is profile
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_get_config_for_fresh_chat_returns_defaults_without_persisting(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            config = await registry.get_config("never-seen")
            assert config == _default_config(env["settings"])
            row = await env["backbone"].sql_storage.get(
                CHAT_CONFIGS_TABLE_NAME, condition=lambda t: t.c.chat_id == "never-seen"
            )
            assert row is None  # a GET must not create a row
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_apply_changes_config_and_persists(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            await registry.get_or_create("chat-1")
            before = env["built"][-1]
            update = PipelineConfigUpdate(
                retrieval_top_k=10,
                llm=LlmConfigUpdate(model="gpt-4o-mini"),
                candidate_pool_size=30,
            )
            profile = await registry.apply("chat-1", update)
            assert profile.config.retrieval_top_k == 10
            assert profile.config.llm.model == "gpt-4o-mini"
            assert profile.config.candidate_pool_size == 30
            # Untouched fields kept their values.
            assert (
                profile.config.text_partition_strategy
                == _default_config(env["settings"]).text_partition_strategy
            )
            # The old profile was disposed without dropping collections.
            assert before.disposed is True and before.drop_collections is False
            # The new config is persisted.
            row = await env["backbone"].sql_storage.get(
                CHAT_CONFIGS_TABLE_NAME, condition=lambda t: t.c.chat_id == "chat-1"
            )
            assert (
                PipelineConfig.model_validate(
                    json.loads(row["config_json"])
                ).retrieval_top_k
                == 10
            )
            assert profile is await registry.get_or_create("chat-1")
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_apply_is_rejected_when_embedder_locked(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            await registry.get_or_create("chat-1")
            # Seed a chunk so the chat "has ingested".
            await env["backbone"].sql_storage.upsert(
                CHUNK_TABLE_NAME,
                [
                    {
                        "chunk_id": "c1",
                        "source_id": "c1",
                        "parent_source_id": None,
                        "origin_source_id": "o1",
                        "plugin": "text",
                        "text": "hello",
                        "metadata": {},
                        "chat_id": "chat-1",
                        "key": None,
                    }
                ],
                conflict_columns=["chunk_id"],
            )
            with pytest.raises(ConfigConflictError):
                await registry.apply(
                    "chat-1",
                    PipelineConfigUpdate(text_embedder_model="other-model"),
                )
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_apply_embedder_change_allowed_before_ingest(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            await registry.get_or_create("chat-1")
            changed = await registry.apply(
                "chat-1", PipelineConfigUpdate(text_embedder_model="other-model")
            )
            assert changed.config.text_embedder_model == "other-model"
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_apply_mcp_server_change(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            await registry.get_or_create("chat-1")
            # Name-keyed update: adding a server (the default config has none
            # here, so this is purely an add). The url is provided; the
            # transport falls back to the default.
            update = PipelineConfigUpdate(
                mcp_servers=[
                    McpServerConfigUpdate(name="parallel", url="https://example/api")
                ]
            )
            profile = await registry.apply("chat-1", update)
            assert profile.config.mcp_servers == [
                McpServerConfig(name="parallel", url="https://example/api")
            ]
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_mcp_update_merge_preserves_masked_headers():
    """A name-keyed update must not clobber the real headers it cannot see:
    a masked header value (****) keeps the existing one while the url stays
    the same, and the list reorders/adds/drops by name."""
    current = [
        McpServerConfig(
            name="a",
            url="https://a",
            transport="streamable_http",
            headers={"Authorization": "secret-a"},
        ),
        McpServerConfig(
            name="b", url="https://b", transport="sse", headers={"Token": "secret-b"}
        ),
    ]
    # Move b first, drop a, add c; leave b's token masked.
    updates = [
        McpServerConfigUpdate(name="b", headers={"Token": "****"}),
        McpServerConfigUpdate(name="c", url="https://c", transport="sse"),
    ]
    from app.api_schemas.config import _merge_mcp_servers

    merged = _merge_mcp_servers(current, updates)
    # Order follows the update; a is dropped.
    assert [s.name for s in merged] == ["b", "c"]
    b, c = merged
    assert b.url == "https://b"
    assert b.transport == "sse"  # kept from current (unset in update)
    assert b.headers == {"Token": "secret-b"}  # masked value preserved
    assert c.url == "https://c"
    assert c.transport == "sse"
    assert c.headers == {}
    # The merge never mutates the current list.
    assert current[1].headers == {"Token": "secret-b"}


def test_shared_checkpointer_forwards_the_saver_interface(tmp_path):
    # Regression: the shared checkpointer must implement every async method
    # LangGraph calls (notably aput_writes), or an agent run with tool calls
    # raises NotImplementedError mid-stream.
    from app.core.container import SharedCheckpointer

    saver = SharedCheckpointer(directory=str(tmp_path))
    cfg = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    checkpoint = {
        "v": 1,
        "id": "ck1",
        "ts": "2026-01-01T00:00:00",
        "channel_values": {"a": 1},
        "channels": {},
        "versions_seen": {},
        "pending_sends": [],
    }

    async def run():
        assert await saver.aget_tuple(cfg) is None
        new_cfg = await saver.aput(cfg, checkpoint, {"step": 0, "source": "input"}, {})
        await saver.aput_writes(new_cfg, [("last", {"b": 2})], "task-1")
        snap = await saver.aget_tuple(cfg)
        assert snap is not None
        assert snap.checkpoint["channel_values"]["a"] == 1
        await saver.adelete_thread("t1")
        assert await saver.aget_tuple(cfg) is None
        await saver.close()
        await saver.close()  # idempotent

    asyncio.run(run())


def test_dispose_drops_collections(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            registry = env["registry"]
            await registry.get_or_create("chat-1")
            profile = env["built"][-1]
            await registry.dispose("chat-1", drop_collections=True)
            assert profile.disposed is True and profile.drop_collections is True
            assert "chat-1" not in dict(registry.live_profiles())
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_build_profile_wires_the_pipeline(tmp_path):
    import chromadb

    settings = _make_settings(tmp_path)
    backbone = Backbone.__new__(Backbone)  # no real storages; stub the models
    backbone.settings = settings
    backbone.file_storage = object()
    backbone.sql_storage = object()
    backbone.chroma_client = chromadb.EphemeralClient()  # in-memory, no models
    backbone.auth_service = object()
    backbone.chat_service = object()
    backbone.checkpointer = object()
    backbone.ingest_queue = None  # the RagService falls back to a private queue
    backbone.model_cache_dir = str(tmp_path / "models")
    backbone._text_embedders = {}
    backbone._image_embedders = {}
    backbone._rerankers = {}
    backbone.get_text_embedder = lambda m, b: ("text_embedder", m)
    backbone.get_image_embedder = lambda m: ("image_embedder", m)
    backbone.get_reranker = lambda m: ("reranker", m)

    config = _default_config(settings)
    profile = build_profile(config, backbone, "chat-x")

    # Per-chat collections were requested from the shared client.
    assert profile.text_vector_storage.collection_name == collection_name(
        "chat-x", "text"
    )
    assert profile.image_vector_storage.collection_name == collection_name(
        "chat-x", "image"
    )
    # The profile's RAG service and agent are the real ones (not fakes).
    assert isinstance(profile.rag_service, RagService)
    assert isinstance(profile.agent_service, RagAgentService)
    # MCP: no servers configured, so no client.
    assert profile.mcp_client is None
    # The agent got the backbone checkpointer and the max rounds.
    assert profile.agent_service._checkpointer is backbone.checkpointer
    assert profile.agent_service._max_tool_rounds == config.agent_max_tool_rounds


def test_config_endpoints(tmp_path):

    async def run():
        env = await _env(tmp_path)
        try:
            app = create_app(backbone=env["backbone"])
            app.state.backbone = env["backbone"]
            app.state.registry = env["registry"]
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                r = await client.post(
                    "/auth/login",
                    json={"username": "alice", "password": "secret123"},
                )
                assert r.status_code == 200, r.text
                r = await client.post("/chats")
                assert r.status_code == 201, r.text
                chat_id = r.json()["chat_id"]

                # GET the config: defaults, masked.
                r = await client.get(f"/chats/{chat_id}/config")
                assert r.status_code == 200, r.text
                body = r.json()
                assert body["chat_id"] == chat_id
                assert "llm" in body["config"]

                # PUT a config change: top_k + llm model.
                r = await client.put(
                    f"/chats/{chat_id}/config",
                    json={"retrieval_top_k": 8, "llm": {"model": "gpt-4o-mini"}},
                )
                assert r.status_code == 200, r.text
                assert r.json()["config"]["retrieval_top_k"] == 8
                assert r.json()["config"]["llm"]["model"] == "gpt-4o-mini"

                # GET reflects the change.
                r = await client.get(f"/chats/{chat_id}/config")
                assert r.json()["config"]["retrieval_top_k"] == 8

                # 404 for an unknown chat.
                r = await client.get("/chats/does-not-exist/config")
                assert r.status_code == 404

                # 403 for another user's chat.
                await env["backbone"].auth_service.register("bob", "secret123")
                r = await client.post(
                    "/auth/login",
                    json={"username": "bob", "password": "secret123"},
                )
                assert r.status_code == 200
                r = await client.get(f"/chats/{chat_id}/config")
                assert r.status_code == 403
        finally:
            await env["backbone"].close()

    asyncio.run(run())
