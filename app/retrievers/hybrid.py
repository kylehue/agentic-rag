import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace

from app.models.chunk import RetrievedChunk
from app.retrievers.base import Retriever
from app.utils.ranking import rrf


logger = logging.getLogger(__name__)


class HybridRetriever(Retriever):
    def __init__(
        self,
        retrievers: Sequence[Retriever],
        top_k: int,
    ):
        self._retrievers = retrievers
        self._top_k = top_k

    async def retrieve(self, user_query, where: dict | None = None):
        tasks = [
            retriever.retrieve(user_query, where) for retriever in self._retrievers
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # One failing leg (say, the image embedder) degrades the search
        # instead of failing it; if every leg fails, the error surfaces.
        rankings = []
        for retriever, result in zip(self._retrievers, results):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning(
                    "%s failed; continuing without it", type(retriever).__name__,
                    exc_info=result,
                )
                continue
            rankings.append(result)
        if not rankings and results:
            first_error = next(r for r in results if isinstance(r, BaseException))
            raise first_error

        fused = rrf(
            rankings,
            id_fn=lambda chunk: chunk.chunk_id,
        )

        return [replace(chunk, score=score) for chunk, score in fused[: self._top_k]]
