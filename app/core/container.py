"""Composition root for the RAG server.

The app is split into two layers with different lifetimes:

- The **Backbone** is built once at startup and shared by every chat: the
  storages (file, SQL, Chroma), the auth and chat services, the shared agent
  checkpointer, and a small cache of heavy model instances (embedders and the
  reranker) keyed by model name so chats that use the same model share one
  loaded model instead of each downloading and loading it.

- A **Profile** is one chat's pipeline: its LLM, plugins, retrievers,
  `RagService`, `McpClient`, and `RagAgentService`, plus its own per-chat
  Chroma collections (so different chats can use different embedder models in
  the same database). Profiles are built from a `PipelineConfig` by
  `build_profile`.

`create_backbone` and `build_profile` are the factory functions;
`app.core.main` wires them into the FastAPI app, and `app.core.profiles`
manages the per-chat profile cache.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import aiosqlite
import chromadb
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.agent_tools import RAG_TOOLSET
from app.api_schemas.config import (
    PipelineConfig,
    collection_name,
    effective_llm,
    effective_unstructured_api_key,
)
from app.core.config import Settings
from app.core.config import settings as default_settings
from app.embedders.base import TextEmbedder
from app.embedders.clip import ClipImageEmbedder
from app.embedders.fastembed import FastEmbedder
from app.errors.config import ConfigError
from app.llm.openai import OpenAIProvider
from app.mcp import McpClient
from app.mcp.server import McpServer
from app.plugins.image import ImagePlugin
from app.plugins.table import TablePlugin
from app.plugins.text import TextPlugin
from app.rerankers.fastembed import FastReranker
from app.retrievers.hybrid import HybridRetriever
from app.retrievers.image_vector import ImageVectorRetriever
from app.retrievers.sparse import SparseRetriever
from app.retrievers.text_vector import TextVectorRetriever
from app.services.auth import AuthService
from app.services.chat import ChatService
from app.services.rag import RagService, make_ingest_queue
from app.services.rag_agent import RagAgentService
from app.store_file.local import LocalFileStorage
from app.store_sql.local import LocalSqlStorage
from app.store_vector.local import LocalVectorStorage

logger = logging.getLogger(__name__)

# The shared agent checkpointer's database file name, inside the agent dir.
CHECKPOINT_DB_FILENAME = "checkpoints.sqlite"

# Image models the pipeline can use, with the text encoder that embeds
# queries into the same space. Other fastembed image models (ResNet, ...)
# have no text side, so text queries could never match their vectors.
CLIP_TEXT_MODELS = {
    "Qdrant/clip-ViT-B-32-vision": "Qdrant/clip-ViT-B-32-text",
}


@cache
def _supported_models() -> dict[str, frozenset[str]]:
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return {
        "text": frozenset(m["model"] for m in TextEmbedding.list_supported_models()),
        "reranker": frozenset(
            m["model"] for m in TextCrossEncoder.list_supported_models()
        ),
    }


def validate_model_names(config: PipelineConfig) -> None:
    """Reject model names the pipeline can't load, before anything is
    downloaded. Raises ConfigError."""
    supported = _supported_models()
    if config.text_embedder_model not in supported["text"]:
        raise ConfigError(
            f"Unsupported text embedder model: {config.text_embedder_model!r}."
        )
    if config.reranker_model not in supported["reranker"]:
        raise ConfigError(f"Unsupported reranker model: {config.reranker_model!r}.")
    if config.image_embedder_model not in CLIP_TEXT_MODELS:
        raise ConfigError(
            f"Unsupported image embedder model: {config.image_embedder_model!r} "
            f"(supported: {', '.join(CLIP_TEXT_MODELS)})."
        )


class SharedCheckpointer(BaseCheckpointSaver):
    """One durable agent checkpointer shared by every profile.

    Forwards the `BaseCheckpointSaver` interface to a single lazily-opened
    `AsyncSqliteSaver`. All profiles' `RagAgentService`s run on this one
    saver, keyed by `thread_id` (the chat id), so every chat's conversation
    persists in one database and no profile owns it exclusively. `close()` is
    the interface method a profile's agent service calls on shutdown; the
    backbone also calls it once, at application shutdown.
    """

    def __init__(self, directory: str) -> None:
        self._db_path = str(Path(directory) / CHECKPOINT_DB_FILENAME)
        self._conn: aiosqlite.Connection | None = None
        self._saver: AsyncSqliteSaver | None = None
        self._lock = asyncio.Lock()

    async def _get(self) -> AsyncSqliteSaver:
        async with self._lock:
            if self._saver is None:
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
                self._conn = await aiosqlite.connect(self._db_path)
                saver = AsyncSqliteSaver(self._conn)
                await saver.setup()
                self._saver = saver
            return self._saver

    # BaseCheckpointSaver interface, forwarded to the backing saver.
    async def aget_tuple(self, config: Any) -> Any:
        return await (await self._get()).aget_tuple(config)

    async def aput(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        return await (await self._get()).aput(
            config, checkpoint, metadata, new_versions
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await (await self._get()).adelete_thread(thread_id)

    async def aput_writes(
        self,
        config: Any,
        writes: list[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await (await self._get()).aput_writes(config, writes, task_id, task_path)

    def put(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        raise NotImplementedError("Use aput; the shared checkpointer is async.")

    async def alist(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any | None = None,
        limit: int | None = None,
    ) -> Any:
        saver = await self._get()
        async for item in saver.alist(
            config, filter=filter, before=before, limit=limit
        ):
            yield item

    def list(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any | None = None,
        limit: int | None = None,
    ) -> Any:
        raise NotImplementedError("Use alist; the shared checkpointer is async.")

    async def close(self) -> None:
        """Close the backing connection. Safe to call from both a profile's
        agent service (at shutdown) and the backbone (at shutdown): the second
        call is a no-op."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
                self._saver = None


class Backbone:
    """The shared, once-built part of the application."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or default_settings
        s = self.settings

        self.file_storage = LocalFileStorage(storage_dir=s.FILE_LOCAL_STORAGE_DIR)
        self.sql_storage = LocalSqlStorage(storage_dir=s.SQL_LOCAL_STORAGE_DIR)
        self.chroma_client = chromadb.PersistentClient(
            path=str(Path(s.VECTOR_LOCAL_STORAGE_DIR))
        )
        self.auth_service = AuthService(
            sql_storage=self.sql_storage,
            session_ttl_seconds=s.SESSION_TTL_SECONDS,
        )
        self.chat_service = ChatService(sql_storage=self.sql_storage)
        self.checkpointer = SharedCheckpointer(directory=s.AGENT_LOCAL_STORAGE_DIR)
        self.model_cache_dir = s.MODEL_CACHE_DIR
        # One ingest queue for every chat (concurrency is bounded per chat),
        # so jobs survive a chat's profile being rebuilt.
        self.ingest_queue = make_ingest_queue(s.INGEST_WORKERS)

        # Heavy model instances, shared across profiles by (type, model).
        # Profiles are built in worker threads, hence the locks: one per
        # model, so a slow download of one model doesn't hold up the others.
        self._text_embedders: dict[str, FastEmbedder] = {}
        self._image_embedders: dict[str, ClipImageEmbedder] = {}
        self._rerankers: dict[str, FastReranker] = {}
        self._model_locks: dict[tuple[str, str], threading.Lock] = {}
        self._model_locks_guard = threading.Lock()

    async def start(self) -> None:
        """Create the schema (every table, including chat configs) and start
        the ingest queue."""
        await self.sql_storage.create_tables()
        await self.ingest_queue.start()

    def preload_default_models(self) -> None:
        """Load the server-default embedders and reranker (downloading them
        the first time), so the first chat doesn't wait minutes for them.
        Blocking: run it in a worker thread. A failure only logs; the models
        then load on first use as before."""
        s = self.settings
        try:
            self.get_text_embedder(s.FASTEMBED_MODEL, s.EMBEDDING_BATCH_SIZE)
            self.get_image_embedder(s.CLIP_IMAGE_MODEL)
            self.get_reranker(s.FASTEMBED_RERANK_MODEL)
        except Exception:
            logger.warning("Preloading the default models failed", exc_info=True)

    async def close(self) -> None:
        await self.ingest_queue.stop()
        await self.checkpointer.close()
        await self.sql_storage.close()
        # Chroma has no explicit close; the PersistentClient is released on GC.

    def _model_lock(self, kind: str, model_name: str) -> threading.Lock:
        with self._model_locks_guard:
            return self._model_locks.setdefault((kind, model_name), threading.Lock())

    def get_text_embedder(self, model_name: str, batch_size: int) -> TextEmbedder:
        """The shared FastEmbedder for a model (loaded once per model), at the
        given batch size."""
        with self._model_lock("text", model_name):
            if model_name not in self._text_embedders:
                self._text_embedders[model_name] = FastEmbedder(
                    model_name=model_name,
                    batch_size=batch_size,
                    cache_dir=self.model_cache_dir,
                )
            return self._text_embedders[model_name].with_batch_size(batch_size)

    def get_image_embedder(self, image_model: str) -> ClipImageEmbedder:
        """A shared CLIP image embedder (one per image model, cached), paired
        with the text encoder of the same CLIP model."""
        with self._model_lock("image", image_model):
            if image_model not in self._image_embedders:
                self._image_embedders[image_model] = ClipImageEmbedder(
                    text_model=CLIP_TEXT_MODELS.get(
                        image_model, self.settings.CLIP_TEXT_MODEL
                    ),
                    image_model=image_model,
                    cache_dir=self.model_cache_dir,
                )
            return self._image_embedders[image_model]

    def get_reranker(self, model_name: str) -> FastReranker:
        """A shared reranker (one per model, cached)."""
        with self._model_lock("reranker", model_name):
            if model_name not in self._rerankers:
                self._rerankers[model_name] = FastReranker(
                    model_name=model_name,
                    cache_dir=self.model_cache_dir,
                )
            return self._rerankers[model_name]


@dataclass
class Profile:
    """One chat's pipeline, built from a `PipelineConfig`.

    Owns the per-chat Chroma collections and the lightweight service graph
    (LLM, plugins, retrievers, `RagService`, `McpClient`, `RagAgentService`).
    The heavy shared parts (storages, checkpointer, model instances) come from
    the `Backbone` it was built on.
    """

    chat_id: str
    config: PipelineConfig
    backbone: Backbone
    llm: OpenAIProvider
    rag_service: RagService
    agent_service: RagAgentService
    mcp_client: McpClient | None
    text_vector_storage: LocalVectorStorage
    image_vector_storage: LocalVectorStorage
    # The shared model instances this profile references (kept for the record;
    # they are owned by the backbone and must not be unloaded per profile).
    text_embedder: TextEmbedder = field(repr=False)
    image_embedder: ClipImageEmbedder = field(repr=False)
    reranker: FastReranker | None = field(default=None, repr=False)

    async def start(self) -> None:
        """Connect MCP (if any) and bake the agent's MCP tools."""
        if self.mcp_client is not None:
            await self.mcp_client.connect()
        await self.agent_service.initialize()
        await self.rag_service.start_ingest_queue()

    async def dispose(self, *, drop_collections: bool = False) -> None:
        """Release the profile's own resources.

        Closes the agent (a no-op for the shared checkpointer) and the MCP
        client. Ingest jobs live on the backbone's queue and are unaffected. The per-chat Chroma
        collections are dropped only when `drop_collections` is set (the chat
        was deleted); otherwise they persist for the next profile that reads
        this chat.
        """
        await self.rag_service.stop_ingest_queue()
        await self.agent_service.close()
        if self.mcp_client is not None:
            await self.mcp_client.close()
        if drop_collections:
            self.text_vector_storage.delete_collection()
            self.image_vector_storage.delete_collection()


def build_profile(config: PipelineConfig, backbone: Backbone, chat_id: str) -> Profile:
    """Build a chat's profile from a `PipelineConfig` on a `Backbone`.

    The per-chat Chroma collections and the `RagService`/`RagAgentService` are
    profile-owned; everything heavy (storages, checkpointer, model instances)
    is pulled from the backbone. Raises ConfigError for model names the
    pipeline can't load.
    """
    validate_model_names(config)
    text_vector_storage = LocalVectorStorage(
        collection_name=collection_name(chat_id, "text"),
        client=backbone.chroma_client,
    )
    image_vector_storage = LocalVectorStorage(
        collection_name=collection_name(chat_id, "image"),
        client=backbone.chroma_client,
    )

    llm_settings = effective_llm(config, backbone.settings)
    llm = OpenAIProvider(
        api_key=llm_settings.api_key,
        model=llm_settings.model,
        base_url=llm_settings.base_url,
    )
    text_embedder = backbone.get_text_embedder(
        config.text_embedder_model, config.embedding_batch_size
    )
    image_embedder = backbone.get_image_embedder(config.image_embedder_model)
    reranker = backbone.get_reranker(config.reranker_model)

    text_vector_retriever = TextVectorRetriever(
        embedder=text_embedder,
        text_vector_storage=text_vector_storage,
        sql_storage=backbone.sql_storage,
        top_k=config.candidate_pool_size,
    )
    image_vector_retriever = ImageVectorRetriever(
        embedder=image_embedder,
        image_vector_storage=image_vector_storage,
        sql_storage=backbone.sql_storage,
        top_k=config.candidate_pool_size,
    )
    sparse_retriever = SparseRetriever(
        sql_storage=backbone.sql_storage,
        top_k=config.candidate_pool_size,
    )
    hybrid_retriever = HybridRetriever(
        retrievers=[text_vector_retriever, image_vector_retriever, sparse_retriever],
        top_k=config.candidate_pool_size,
    )

    rag_service = RagService(
        llm=llm,
        text_embedder=text_embedder,
        image_embedder=image_embedder,
        retriever=hybrid_retriever,
        reranker=reranker,
        retrieval_top_k=config.retrieval_top_k,
        ingest_queue=backbone.ingest_queue,
        text_vector_storage=text_vector_storage,
        image_vector_storage=image_vector_storage,
        sql_storage=backbone.sql_storage,
        file_storage=backbone.file_storage,
        plugins=[
            TextPlugin(
                ignore_images=False,
                use_api=config.unstructured_use_api,
                api_key=effective_unstructured_api_key(config, backbone.settings),
                strategy=config.text_partition_strategy,
            ),
            TablePlugin(llm=llm),
            ImagePlugin(
                use_llm_description=config.image_use_llm_description,
                llm=llm,
            ),
        ],
    )

    mcp_client = (
        McpClient(
            [
                McpServer(
                    name=server.name,
                    url=server.url,
                    headers=server.headers or None,
                    transport=server.transport,
                )
                for server in config.mcp_servers
            ]
        )
        if config.mcp_servers
        else None
    )

    agent_service = RagAgentService(
        rag_service=rag_service,
        tools=[RAG_TOOLSET],
        checkpointer=backbone.checkpointer,
        mcp_client=mcp_client,
        max_tool_rounds=config.agent_max_tool_rounds,
    )

    return Profile(
        chat_id=chat_id,
        config=config,
        backbone=backbone,
        llm=llm,
        rag_service=rag_service,
        agent_service=agent_service,
        mcp_client=mcp_client,
        text_vector_storage=text_vector_storage,
        image_vector_storage=image_vector_storage,
        text_embedder=text_embedder,
        image_embedder=image_embedder,
        reranker=reranker,
    )
