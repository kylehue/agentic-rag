from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.api.auth import require_user
from app.api.sse import sse_frame
from app.api_schemas.chunk import RetrievedChunkSchema
from app.api_schemas.rag import (
    DeleteFileResponseSchema,
    FileMetadataSchema,
    FileSchema,
    IngestJobEventSchema,
    IngestJobInfoSchema,
    IngestJobSchema,
    IngestJobsResponseSchema,
    ListFileChunksResponseSchema,
    ListFilesResponseSchema,
    ListIngestJobsResponseSchema,
    RetrieveResponseSchema,
    StoredChunkSchema,
)
from app.core.container import Profile
from app.database import DOCUMENT_METADATA_TABLE_NAME
from app.dependencies import find_ingest_job, get_backbone, get_registry, resolve_profile
from app.plugin.context import IngestionFile

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post(
    "/ingest",
    response_model=IngestJobsResponseSchema,
)
async def ingest_documents(
    request: Request,
    files: list[UploadFile] | None = File(None),
    file: UploadFile | None = File(None),
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    """Queue one or more files for background ingestion and return their jobs.

    Send multiple files as repeated `files` parts (a single legacy `file`
    part is also accepted). Each file becomes its own job, so a batch ingests
    in parallel (bounded by `INGEST_WORKERS`); watch each with
    `GET /rag/ingest/stream?job_id=...`. The chat is created if not given;
    ingesting stamps the chat id onto the files and their chunks.
    """
    profile = await resolve_profile(request, user, chat_id=chat_id)
    uploads = (files or []) + ([file] if file is not None else [])
    if not uploads:
        raise HTTPException(status_code=400, detail="No files provided.")
    ingestion_files = [
        IngestionFile(
            filename=upload.filename or "",
            content_type=upload.content_type or "",
            file_bytes=await upload.read(),
        )
        for upload in uploads
    ]
    jobs = profile.rag_service.enqueue_ingest(ingestion_files, profile.chat_id)
    return IngestJobsResponseSchema(
        chat_id=profile.chat_id,
        jobs=[
            IngestJobSchema(job_id=job.job_id, status=job.status, file=job.payload.filename)
            for job in jobs
        ],
    )


@router.get("/ingest/stream")
async def ingest_stream(
    request: Request,
    job_id: str,
    user: str = Depends(require_user),
):
    """An ingest job's progress as a server-sent event stream (one job per file).

    Frames: a `chat` frame naming the chat, a `queued` frame for the file,
    then a `started` frame, `stage` frames (processing / saving / embedding),
    `plugin_state` frames (the plugins' fine-grained states), and a
    `file_done` frame; the stream ends with a `done` frame (or an `error`
    frame). Late subscribers replay the frames already emitted.
    """
    registry = get_registry(request)
    located = find_ingest_job(registry, job_id)
    if located is None:
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    chat_id, job = located
    owner = await registry.backbone.chat_service.username_of(chat_id)
    if owner != user:
        raise HTTPException(status_code=403, detail="Not your ingest job.")

    async def generate():
        async for event in job.events.subscribe():
            yield sse_frame(event.name, event.payload)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/ingest/jobs", response_model=ListIngestJobsResponseSchema)
async def list_ingest_jobs(
    request: Request,
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    """The chat's ingest jobs (queued, running, and finished), one per file,
    each with the progress events buffered so far.

    This is how a returning client sees where its ingests stand: a job still
    running shows its progress up to now (and its stream can be re-attached
    via `/rag/ingest/stream?job_id=...`), and a finished one shows its full
    progress. The chat is created if none is given.
    """
    profile = await resolve_profile(request, user, chat_id=chat_id)
    jobs = profile.rag_service.list_ingest_jobs(profile.chat_id)
    return ListIngestJobsResponseSchema(
        chat_id=profile.chat_id,
        jobs=[
            IngestJobInfoSchema(
                job_id=job.job_id,
                status=job.status,
                file=job.payload.filename,
                created_at=job.created_at,
                events=[
                    IngestJobEventSchema(name=event.name, payload=event.payload)
                    for event in job.events.events
                ],
            )
            for job in jobs
        ],
    )


@router.post(
    "/retrieve",
    response_model=RetrieveResponseSchema,
)
async def retrieve(
    request: Request,
    user_query: str,
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    # Retrieval is bounded to the chat's chunks (applied at the index).
    profile = await resolve_profile(request, user, chat_id=chat_id)
    chunks = await profile.rag_service.retrieve(user_query, profile.chat_id)
    return RetrieveResponseSchema(
        chat_id=profile.chat_id,
        chunks=[RetrievedChunkSchema.model_validate(chunk) for chunk in chunks],
    )


@router.get(
    "/files",
    response_model=ListFilesResponseSchema,
)
async def list_files(
    request: Request,
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    # Only origin files (user uploads), scoped to the chat.
    profile = await resolve_profile(request, user, chat_id=chat_id)
    documents = await profile.rag_service.list_files(profile.chat_id)
    return ListFilesResponseSchema(
        chat_id=profile.chat_id,
        files=[
            FileSchema(
                source_id=doc["source_id"],
                filename=doc["file_orig_filename"],
                content_type=doc["file_content_type"],
                chat_id=doc["chat_id"],
            )
            for doc in documents
        ],
    )


@router.get(
    "/files/{source_id}",
    response_model=FileMetadataSchema,
)
async def get_file(
    request: Request,
    source_id: str,
    user: str = Depends(require_user),
):
    # The file's metadata and the link to retrieve it, for a file the user
    # owns. 404 for a missing file or one that belongs to someone else.
    # No chat is given: the document's chat_id names it. Resolve that chat's
    # profile for the metadata + link (both read the shared storages).
    backbone = get_backbone(request)
    document = await backbone.sql_storage.get(
        DOCUMENT_METADATA_TABLE_NAME,
        condition=lambda t: t.c.source_id == source_id,
    )
    if document is None or document.get("chat_id") is None:
        raise HTTPException(status_code=404, detail="File not found.")
    owner = await backbone.chat_service.username_of(document["chat_id"])
    if owner != user:
        raise HTTPException(status_code=404, detail="File not found.")
    profile = await get_registry(request).get_or_create(document["chat_id"])
    link = await profile.rag_service.get_file_link(source_id)
    if link is None:
        raise HTTPException(status_code=404, detail="File not found.")
    return FileMetadataSchema(
        source_id=source_id,
        filename=document["file_orig_filename"],
        content_type=document["file_content_type"],
        is_origin=bool(document["is_origin"]),
        chat_id=document["chat_id"],
        link=link,
    )


@router.get(
    "/files/{origin_source_id}/chunks",
    response_model=ListFileChunksResponseSchema,
)
async def list_file_chunks(
    request: Request,
    origin_source_id: str,
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    # All chunks of the file's emission tree (origin + emitted descendants),
    # bounded to the chat.
    profile = await resolve_profile(request, user, chat_id=chat_id)
    rows = await profile.rag_service.list_file_chunks(origin_source_id, profile.chat_id)
    return ListFileChunksResponseSchema(
        chat_id=profile.chat_id,
        origin_source_id=origin_source_id,
        chunks=[StoredChunkSchema.model_validate(row) for row in rows],
    )


@router.delete(
    "/files/{origin_source_id}",
    response_model=DeleteFileResponseSchema,
)
async def delete_file(
    request: Request,
    origin_source_id: str,
    chat_id: str | None = Query(None),
    user: str = Depends(require_user),
):
    # Reverse ingestion for the file's whole emission tree, bounded to the
    # chat (a file not in this chat is a 404, not a silent no-op).
    profile = await resolve_profile(request, user, chat_id=chat_id)
    deleted = await profile.rag_service.delete_file(origin_source_id, profile.chat_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="File not found in this chat.")
    return DeleteFileResponseSchema(
        chat_id=profile.chat_id,
        origin_source_id=origin_source_id,
        deleted_files=deleted,
    )
