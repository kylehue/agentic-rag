"""Compose the RAG pipeline for evaluation, isolated from the app.

Reuses the same pipeline classes and configured models that ``app/core/container.py`` wires up, but with its own storage under ``eval/data/work`` and a couple of deliberate, documented simplifications so the run stays self-contained:

- No MCP servers.
- The image retrieval leg and image plugin are dropped: the eval corpus (SQuAD passages + Spider tables) has no images, so that leg would always be empty and only costs the CLIP model loads.
- Its own checkpoint dir for the agent, so app state is never touched.

A chat per dataset is the scope; ingestion stamps each file with it and retrieval/agent tools are bounded to it at the index.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import chromadb

from app.agent_tools import RAG_TOOLSET
from app.core.config import settings
from app.embedders.base import ImageEmbedder
from app.embedders.fastembed import FastEmbedder
from app.llm.openai import OpenAIProvider
from app.models.content import ImageContent
from app.plugins.table import TablePlugin
from app.plugins.text import TextPlugin
from app.rerankers.fastembed import FastReranker
from app.retrievers.hybrid import HybridRetriever
from app.retrievers.sparse import SparseRetriever
from app.retrievers.text_vector import TextVectorRetriever
from app.services.rag import RagService
from app.services.rag_agent import RagAgentService
from app.store_file.local import LocalFileStorage
from app.store_sql.local import LocalSqlStorage
from app.store_vector.local import LocalVectorStorage

from eval.src.corpus import CORPUS_SQUAD_DIR, CORPUS_SPIDER_DIR

WORK_DIR = Path(__file__).resolve().parents[1] / "data" / "work"
MAPPING_PATH = WORK_DIR / "mapping.json"

SQUAD_CHAT = "squad_eval"
SPIDER_CHAT = "spider_eval"


def _content_type(filename: str) -> str:
    if filename.endswith(".txt"):
        return "text/plain"
    if filename.endswith(".csv"):
        return "text/csv"
    return "application/octet-stream"


class NoOpImageEmbedder(ImageEmbedder):
    """A zero-vector image embedder.

    The eval corpus has no images, so the image collection is always empty and
    the image retrieval leg always returns nothing. This stub satisfies the
    `ImageEmbedder` interface without loading the CLIP text/vision models
    (a few hundred MB of pure overhead for a leg we never use)."""

    _DIM = 384

    def _zeros(self, n: int) -> list[list[float]]:
        return [[0.0] * self._DIM for _ in range(n)]

    async def embed_text(self, texts) -> list[list[float]]:
        return self._zeros(len(texts))

    async def embed_images(self, images) -> list[list[float]]:
        return self._zeros(len(images))


class Pipeline:
    def __init__(self) -> None:
        file_storage = LocalFileStorage(storage_dir=WORK_DIR / "file")
        sql_storage = LocalSqlStorage(storage_dir=WORK_DIR / "sql")
        # One Chroma client for both collections: two clients on the same
        # directory don't see each other's writes.
        (WORK_DIR / "vector").mkdir(parents=True, exist_ok=True)
        chroma = chromadb.PersistentClient(path=str(WORK_DIR / "vector"))
        text_vector = LocalVectorStorage(collection_name="eval_text", client=chroma)
        image_vector = LocalVectorStorage(collection_name="eval_image", client=chroma)

        llm = OpenAIProvider(
            api_key=settings.OPENAI_API_KEY,
            model=settings.OPENAI_MODEL,
            base_url=settings.OPENAI_BASE_URL,
        )
        text_embedder = FastEmbedder(
            model_name=settings.FASTEMBED_MODEL,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            cache_dir=settings.MODEL_CACHE_DIR,
        )
        # The corpus has no images; a stub keeps the interface satisfied without
        # loading the CLIP models (and the image retrieval leg is not wired in).
        image_embedder = NoOpImageEmbedder()

        text_retriever = TextVectorRetriever(
            embedder=text_embedder,
            text_vector_storage=text_vector,
            sql_storage=sql_storage,
            top_k=50,
        )
        sparse_retriever = SparseRetriever(sql_storage=sql_storage, top_k=50)
        hybrid = HybridRetriever(
            retrievers=[text_retriever, sparse_retriever], top_k=50
        )
        reranker = FastReranker(
            model_name=settings.FASTEMBED_RERANK_MODEL,
            cache_dir=settings.MODEL_CACHE_DIR,
        )

        self._rag = RagService(
            llm=llm,
            text_embedder=text_embedder,
            image_embedder=image_embedder,
            retriever=hybrid,
            reranker=reranker,
            retrieval_top_k=settings.RETRIEVAL_TOP_K,
            text_vector_storage=text_vector,
            image_vector_storage=image_vector,
            sql_storage=sql_storage,
            file_storage=file_storage,
            plugins=[
                TextPlugin(
                    use_api=settings.UNSTRUCTURED_USE_API,
                    api_key=settings.UNSTRUCTURED_API_KEY,
                    strategy=settings.TEXT_PARTITION_STRATEGY,
                ),
                TablePlugin(llm=llm),
            ],
        )
        self._agent = RagAgentService(
            rag_service=self._rag,
            tools=[RAG_TOOLSET],
            checkpoint_dir=str(WORK_DIR / "agent"),
            max_tool_rounds=settings.AGENT_MAX_TOOL_ROUNDS,
        )
        self._sql_storage = sql_storage
        self._llm = llm

    @property
    def rag(self) -> RagService:
        return self._rag

    @property
    def agent(self) -> RagAgentService:
        return self._agent

    @property
    def llm(self) -> OpenAIProvider:
        return self._llm

    async def setup(self) -> None:
        await self._sql_storage.create_tables()
        await self._agent.initialize()

    async def ingest_corpus(self, reingest: bool = False) -> dict[str, str]:
        """Ingest every corpus file into its dataset chat and return the
        filename -> origin_source_id mapping.

        Idempotent and self-healing: with `reingest` it wipes both chats and
        starts fresh; otherwise it loads the existing mapping and ingests only
        the files missing from it. The mapping is persisted after each file,
        so a run that dies mid-ingestion leaves a usable partial mapping (the
        next run picks up where it stopped). Because the mapping is the source
        of truth for which files are ingested, a `--no-rebuild` run that finds
        gaps simply fills them rather than scoring against an empty gold set."""
        mapping = {}
        if reingest:
            await self._wipe_chat(SQUAD_CHAT)
            await self._wipe_chat(SPIDER_CHAT)
        else:
            mapping = self._load_mapping()

        for chat_id, corpus_dir in (
            (SQUAD_CHAT, CORPUS_SQUAD_DIR),
            (SPIDER_CHAT, CORPUS_SPIDER_DIR),
        ):
            files = sorted(corpus_dir.glob("*"))
            missing = [path for path in files if path.name not in mapping]
            print(
                f"  {chat_id}: {len(files)} files, {len(missing)} to ingest", flush=True
            )
            for n, path in enumerate(missing, 1):
                source_id, _ = await self._rag.ingest(
                    file_bytes=path.read_bytes(),
                    filename=path.name,
                    content_type=_content_type(path.name),
                    chat_id=chat_id,
                )
                mapping[path.name] = source_id
                self._persist_mapping(mapping)  # persist per file: crash-safe
                if n % 5 == 0 or n == len(missing):
                    print(f"    {chat_id} {n}/{len(missing)}", flush=True)
        return mapping

    async def _wipe_chat(self, chat_id: str) -> None:
        await self._rag.delete_chat(chat_id)

    def _load_mapping(self) -> dict[str, str]:
        if not MAPPING_PATH.exists():
            return {}
        return json.loads(MAPPING_PATH.read_text(encoding="utf-8"))

    @staticmethod
    def _persist_mapping(mapping: dict[str, str]) -> None:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        MAPPING_PATH.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    def source_id_for(self, filename: str, mapping: dict[str, str]) -> str | None:
        return mapping.get(filename)

    async def reset_conversation(self, chat_id: str) -> None:
        """Reset a chat's agent conversation thread (checkpoint only).

        The RAG corpus (chunks / vectors / files) is keyed by the same chat id
        and must survive across questions, so this deletes only the
        checkpointer's thread, not the whole chat (which would wipe the
        corpus). Each question is then answered with a fresh conversation."""
        await self._agent.clear_history(chat_id)

    async def close(self) -> None:
        await self._agent.close()
        await self._sql_storage.close()


def run(coro):
    return asyncio.run(coro)
