"""Profile registry lifecycle: failed rebuilds, ingest-time locks, chat
deletion, the LRU cap, and model validation."""

import asyncio

import pytest
from test_profiles import _env, _fake_build_profile

from app.api_schemas.config import PipelineConfig, PipelineConfigUpdate
from app.core.container import validate_model_names
from app.core.profiles import ProfileRegistry
from app.database import (
    CHAT_CONFIGS_TABLE_NAME,
    CHUNK_TABLE_NAME,
    DOCUMENT_METADATA_TABLE_NAME,
)
from app.errors.config import ConfigConflictError, ConfigError


def test_a_failed_rebuild_keeps_the_old_profile(tmp_path):
    async def run():
        env = await _env(tmp_path)
        registry = env["registry"]
        try:
            old = await registry.get_or_create("chat-1")
            builder = registry._build_profile

            def failing(config, backbone, chat_id):
                raise RuntimeError("model download failed")

            registry._build_profile = failing
            with pytest.raises(ConfigError):
                await registry.apply("chat-1", PipelineConfigUpdate(retrieval_top_k=9))
            registry._build_profile = builder

            assert await registry.get_or_create("chat-1") is old
            assert old.disposed is False
            assert (await registry.get_config("chat-1")).retrieval_top_k != 9
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_embedders_are_locked_while_ingesting(tmp_path):
    async def run():
        env = await _env(tmp_path)
        backbone = env["backbone"]
        try:
            release = asyncio.Event()

            async def slow(job):
                await release.wait()

            backbone.ingest_queue.enqueue(payload=None, group="chat-1", process=slow)
            await asyncio.sleep(0)
            with pytest.raises(ConfigConflictError):
                await env["registry"].apply(
                    "chat-1",
                    PipelineConfigUpdate(text_embedder_model="BAAI/bge-base-en-v1.5"),
                )
            release.set()
            await backbone.ingest_queue.join()
            # Allowed once the ingest finished (no chunks were committed).
            await env["registry"].apply(
                "chat-1",
                PipelineConfigUpdate(text_embedder_model="BAAI/bge-base-en-v1.5"),
            )
        finally:
            await backbone.close()

    asyncio.run(run())


def test_delete_chat_removes_everything_without_building_a_profile(tmp_path):
    async def run():
        env = await _env(tmp_path)
        backbone, registry, built = env["backbone"], env["registry"], env["built"]
        sql = backbone.sql_storage
        try:
            await registry.get_or_create("chat-1")
            path = tmp_path / "file" / "doc.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
            await sql.upsert(
                DOCUMENT_METADATA_TABLE_NAME,
                [
                    {
                        "source_id": "s",
                        "file_path": str(path),
                        "file_content_type": "text/plain",
                        "file_filename": "doc.txt",
                        "file_orig_filename": "doc.txt",
                        "is_origin": True,
                        "chat_id": "chat-1",
                    }
                ],
            )
            await sql.upsert(
                CHUNK_TABLE_NAME,
                [
                    {
                        "chunk_id": "c",
                        "source_id": "s",
                        "origin_source_id": "s",
                        "plugin": "text",
                        "text": "t",
                        "metadata": {},
                        "chat_id": "chat-1",
                    }
                ],
            )
            await registry.dispose("chat-1", drop_collections=False)
            builds = len(built)

            await registry.delete_chat("chat-1")

            assert len(built) == builds  # no profile was built to delete
            assert not path.exists()
            for table in (
                CHUNK_TABLE_NAME,
                DOCUMENT_METADATA_TABLE_NAME,
                CHAT_CONFIGS_TABLE_NAME,
            ):
                assert (
                    await sql.get_all(
                        table, condition=lambda t: t.c.chat_id == "chat-1"
                    )
                    == []
                )
        finally:
            await backbone.close()

    asyncio.run(run())


def test_idle_profiles_beyond_the_cap_are_retired(tmp_path):
    async def run():
        env = await _env(tmp_path)
        backbone = env["backbone"]
        builder, built = _fake_build_profile()
        registry = ProfileRegistry(
            backbone=backbone,
            sql_storage=backbone.sql_storage,
            build_profile=builder,
            max_profiles=2,
        )
        try:
            for chat in ("a", "b", "c"):
                await registry.get_or_create(chat)
            await asyncio.sleep(0)
            assert [chat for chat, _ in registry.live_profiles()] == ["b", "c"]
            assert built[0].disposed is True
        finally:
            await backbone.close()

    asyncio.run(run())


def test_model_names_are_validated(tmp_path):
    from test_profiles import _make_settings

    config = PipelineConfig.default(_make_settings(tmp_path))
    validate_model_names(config)
    for field, value in (
        ("text_embedder_model", "attacker/huge-model"),
        ("reranker_model", "nope"),
        ("image_embedder_model", "Qdrant/resnet50-onnx"),  # no text encoder
    ):
        with pytest.raises(ConfigError):
            validate_model_names(config.model_copy(update={field: value}))


def test_text_embedder_is_shared_across_batch_sizes(tmp_path, monkeypatch):
    from test_profiles import _make_settings

    import app.core.container as container

    loads = []

    class StubEmbedder:
        def __init__(self, **kwargs):
            loads.append(kwargs["model_name"])

        def with_batch_size(self, batch_size):
            return (self, batch_size)

    monkeypatch.setattr(container, "FastEmbedder", StubEmbedder)
    backbone = container.Backbone(_make_settings(tmp_path))
    a = backbone.get_text_embedder("m", 8)
    b = backbone.get_text_embedder("m", 64)
    assert loads == ["m"]
    assert a[0] is b[0] and (a[1], b[1]) == (8, 64)


def test_a_slow_model_load_does_not_block_other_models(tmp_path, monkeypatch):
    import threading

    from test_profiles import _make_settings

    import app.core.container as container

    release = threading.Event()

    class SlowReranker:
        def __init__(self, **kwargs):
            release.wait(5)

    class QuickEmbedder:
        def __init__(self, **kwargs):
            pass

        def with_batch_size(self, batch_size):
            return self

    monkeypatch.setattr(container, "FastReranker", SlowReranker)
    monkeypatch.setattr(container, "FastEmbedder", QuickEmbedder)
    backbone = container.Backbone(_make_settings(tmp_path))

    slow = threading.Thread(target=backbone.get_reranker, args=("r",))
    slow.start()
    done = threading.Event()
    threading.Thread(
        target=lambda: (backbone.get_text_embedder("t", 8), done.set())
    ).start()
    assert done.wait(2), "the embedder waited for the reranker's download"
    release.set()
    slow.join(5)
