from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api_schemas.chunk import RetrievedChunkSchema


class RagAnswerRequestSchema(BaseModel):
    """The question, and the chat it belongs to.

    A missing `chat_id` creates a new chat; the prior conversation lives in
    the chat, not in the request.
    """

    query: str = Field(min_length=1, max_length=8000)
    chat_id: str | None = None

    @field_validator("query")
    @classmethod
    def _not_blank(cls, query: str) -> str:
        query = query.strip()
        if not query:
            raise ValueError("the question can't be blank")
        return query


class RagAnswerSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    query: str
    answer: str
    # Only the chunks the answer actually cites, keyed by their #[1] marker.
    chunk_refs: dict[str, dict[str, str]]


class ChatAnswerSchema(RagAnswerSchema):
    # The chat the answer ran on (created if the request had none).
    chat_id: str


class RagStopRequestSchema(BaseModel):
    """The chat whose in-flight answer should be interrupted. Unlike the
    answer request, a missing chat is an error (there is nothing to create)."""

    chat_id: str


class RagStopResponseSchema(BaseModel):
    chat_id: str
    # True when a run was in flight and got interrupted; False when the chat
    # had no run to stop.
    stopped: bool


class IngestJobSchema(BaseModel):
    """One file's ingest job: its id addresses that file's progress stream,
    not the (not-yet-done) chunks."""

    job_id: str
    status: str
    file: str


class IngestJobsResponseSchema(BaseModel):
    """The acknowledgement for a queued (background) ingestion: one job per
    file, so a batch's files ingest in parallel."""

    chat_id: str
    jobs: list[IngestJobSchema]


class IngestJobEventSchema(BaseModel):
    """One buffered progress event of an ingest job (name + payload)."""

    name: str
    payload: dict


class IngestJobInfoSchema(BaseModel):
    """An ingest job's current state: its status, files, and the progress
    events buffered so far (the same frames the stream would replay)."""

    job_id: str
    status: str
    file: str
    created_at: float
    events: list[IngestJobEventSchema]


class ListIngestJobsResponseSchema(BaseModel):
    chat_id: str
    jobs: list[IngestJobInfoSchema]


class RetrieveResponseSchema(BaseModel):
    chat_id: str
    chunks: list[RetrievedChunkSchema]


class FileSchema(BaseModel):
    """An origin file the user ingested (not a plugin-emitted file)."""

    source_id: str
    filename: str
    content_type: str
    chat_id: str | None


class FileMetadataSchema(BaseModel):
    """The metadata of one stored file, with the link to retrieve it."""

    source_id: str
    filename: str
    content_type: str
    is_origin: bool
    chat_id: str | None
    link: str


class ListFilesResponseSchema(BaseModel):
    chat_id: str
    files: list[FileSchema]


class StoredChunkSchema(BaseModel):
    """A stored chunk row (from the SQL store, not a retrieval result)."""

    chunk_id: str
    source_id: str
    parent_source_id: str | None
    origin_source_id: str
    plugin: str
    text: str
    metadata: dict
    chat_id: str | None


class ListFileChunksResponseSchema(BaseModel):
    chat_id: str
    origin_source_id: str
    chunks: list[StoredChunkSchema]


class DeleteFileResponseSchema(BaseModel):
    chat_id: str
    origin_source_id: str
    deleted_files: int
