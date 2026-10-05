from pydantic import BaseModel, Field

from app.core.config import Settings
from app.plugins.text import PartitionStrategy

# A collection-name fragment derived from a chat id. Chat ids are hex, but be
# defensive: Chroma collection names are constrained (lowercase alphanumerics
# and dashes, <= 63 chars).
_COLLECTION_SAFE = set("abcdefghijklmnopqrstuvwxyz0123456789-")


def collection_name(chat_id: str, suffix: str) -> str:
    """A valid Chroma collection name for one chat's vector leg."""
    stem = "".join(ch for ch in chat_id.lower() if ch in _COLLECTION_SAFE) or "chat"
    return f"{stem}-{suffix}"[:63]


class LlmConfig(BaseModel):
    """The pipeline's LLM, addressed by an OpenAI-compatible endpoint.

    A "gemini" or any other model is just a different `base_url` + `model` +
    `api_key` here; the OpenAI provider talks to every OpenAI-compatible
    server.
    """

    model: str
    base_url: str
    api_key: str


class LlmConfigUpdate(BaseModel):
    """A partial LLM change: set only the fields you want to change."""

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None


class McpServerConfig(BaseModel):
    """One MCP server the agent connects to (client direction)."""

    name: str
    url: str
    transport: str = "streamable_http"
    headers: dict[str, str] = Field(default_factory=dict)


class McpServerConfigUpdate(BaseModel):
    """A name-keyed MCP server change.

    The client only ever sees masked headers (secrets), so it cannot resend a
    full `McpServerConfig` without clobbering the real header values. This
    update is merged by `name` against the current list: `url`/`transport`/
    `headers` are optional and applied only when provided (a provided header
    map overwrites only the keys it contains), and a server is dropped only if
    its name is absent from the list.
    """

    name: str
    url: str | None = None
    transport: str | None = None
    headers: dict[str, str] | None = None


class PipelineConfig(BaseModel):
    """The full, effective pipeline configuration for one chat.

    Every field is concrete (no optional). A profile is built from this
    directly. Persisted per chat as JSON; a fresh chat starts from the
    server defaults (`default`).
    """

    llm: LlmConfig
    mcp_servers: list[McpServerConfig] = Field(default_factory=list)
    # Retrieval
    retrieval_top_k: int = 5
    candidate_pool_size: int = 50
    # Ingestion
    text_partition_strategy: PartitionStrategy = "fast"
    unstructured_use_api: bool = False
    unstructured_api_key: str = ""
    # Agent
    agent_max_tool_rounds: int = 24
    # Image
    image_use_llm_description: bool = False
    # Models (locked per chat after its first ingest: the collection is
    # homogeneous, so a different model would embed new chunks into the
    # wrong space)
    text_embedder_model: str
    image_embedder_model: str
    reranker_model: str
    embedding_batch_size: int = 100

    @classmethod
    def default(cls, settings: Settings) -> "PipelineConfig":
        """The server-default config a brand-new chat starts from."""
        return cls(
            llm=LlmConfig(
                model=settings.OPENAI_MODEL,
                base_url=settings.OPENAI_BASE_URL,
                api_key=settings.OPENAI_API_KEY,
            ),
            mcp_servers=[
                McpServerConfig(
                    name=server.name,
                    url=server.url,
                    transport=server.transport,
                    headers=server.headers,
                )
                for server in settings.MCP_SERVERS
            ],
            retrieval_top_k=settings.RETRIEVAL_TOP_K,
            text_partition_strategy=settings.TEXT_PARTITION_STRATEGY,
            unstructured_use_api=settings.UNSTRUCTURED_USE_API,
            unstructured_api_key=settings.UNSTRUCTURED_API_KEY,
            agent_max_tool_rounds=settings.AGENT_MAX_TOOL_ROUNDS,
            image_use_llm_description=settings.IMAGE_USE_LLM_DESCRIPTION,
            text_embedder_model=settings.FASTEMBED_MODEL,
            image_embedder_model=settings.CLIP_IMAGE_MODEL,
            reranker_model=settings.FASTEMBED_RERANK_MODEL,
            embedding_batch_size=settings.EMBEDDING_BATCH_SIZE,
        )

    def masked(self) -> "PipelineConfig":
        """A copy with secrets hidden, for API responses."""
        clone = self.model_copy(deep=True)
        if clone.llm.api_key:
            clone.llm.api_key = "****"
        if clone.unstructured_api_key:
            clone.unstructured_api_key = "****"
        for server in clone.mcp_servers:
            server.headers = {key: "****" for key in server.headers}
        return clone


class PipelineConfigUpdate(BaseModel):
    """A partial pipeline change (the `PUT /chats/{chat_id}/config` body).

    Every field is optional; the provided ones overlay the chat's current
    effective config. Semantics:
    - scalars / `text_embedder_model` / `reranker_model`: replace when set.
    - `llm`: `LlmConfigUpdate` merged over the current LLM (change only what
      you set).
    - `mcp_servers`: when provided, replaces the whole list.
    - `unstructured_api_key`: replace when set.
    """

    llm: LlmConfigUpdate | None = None
    mcp_servers: list[McpServerConfigUpdate] | None = None
    retrieval_top_k: int | None = Field(default=None, ge=1)
    candidate_pool_size: int | None = Field(default=None, ge=1)
    text_partition_strategy: PartitionStrategy | None = None
    unstructured_use_api: bool | None = None
    unstructured_api_key: str | None = None
    agent_max_tool_rounds: int | None = Field(default=None, ge=1)
    image_use_llm_description: bool | None = None
    text_embedder_model: str | None = None
    image_embedder_model: str | None = None
    reranker_model: str | None = None
    embedding_batch_size: int | None = Field(default=None, ge=1)

    def applies_to(self, current: PipelineConfig) -> PipelineConfig:
        """The new effective config: `current` with this update's fields set."""
        clone = current.model_copy(deep=True)

        if self.llm is not None:
            if self.llm.model is not None:
                clone.llm.model = self.llm.model
            if self.llm.base_url is not None:
                clone.llm.base_url = self.llm.base_url
            if self.llm.api_key is not None:
                clone.llm.api_key = self.llm.api_key

        if self.mcp_servers is not None:
            clone.mcp_servers = _merge_mcp_servers(
                clone.mcp_servers, self.mcp_servers
            )

        if self.retrieval_top_k is not None:
            clone.retrieval_top_k = self.retrieval_top_k
        if self.candidate_pool_size is not None:
            clone.candidate_pool_size = self.candidate_pool_size
        if self.text_partition_strategy is not None:
            clone.text_partition_strategy = self.text_partition_strategy
        if self.unstructured_use_api is not None:
            clone.unstructured_use_api = self.unstructured_use_api
        if self.unstructured_api_key is not None:
            clone.unstructured_api_key = self.unstructured_api_key
        if self.agent_max_tool_rounds is not None:
            clone.agent_max_tool_rounds = self.agent_max_tool_rounds
        if self.image_use_llm_description is not None:
            clone.image_use_llm_description = self.image_use_llm_description
        if self.text_embedder_model is not None:
            clone.text_embedder_model = self.text_embedder_model
        if self.image_embedder_model is not None:
            clone.image_embedder_model = self.image_embedder_model
        if self.reranker_model is not None:
            clone.reranker_model = self.reranker_model
        if self.embedding_batch_size is not None:
            clone.embedding_batch_size = self.embedding_batch_size

        return clone


def _merge_mcp_servers(
    current: list[McpServerConfig], updates: list[McpServerConfigUpdate]
) -> list[McpServerConfig]:
    """Merge a name-keyed update over the current MCP server list.

    The client only ever sees masked secrets, so it cannot resend a full
    `McpServerConfig` without clobbering the real values. The merge:
    - reorders the list to the update's order (so the UI can reorder servers);
    - keeps a server's real `url`/`transport`/`headers` when the update leaves
      them unset, and applies the provided ones;
    - a header value of the mask sentinel "****" means "unchanged": the existing
      real value is kept;
    - drops any current server whose name is absent from the update list, and
      adds any new one.
    """
    by_name = {server.name: server for server in current}
    result: list[McpServerConfig] = []
    for update in updates:
        existing = by_name.get(update.name)
        if existing is not None:
            if update.url is not None:
                existing.url = update.url
            if update.transport is not None:
                existing.transport = update.transport
            if update.headers is not None:
                for key, value in update.headers.items():
                    if value == "****":
                        continue
                    existing.headers[key] = value
            result.append(existing)
        else:
            headers = {
                key: value
                for key, value in (update.headers or {}).items()
                if value != "****"
            }
            result.append(
                McpServerConfig(
                    name=update.name,
                    url=update.url or "",
                    transport=update.transport or "streamable_http",
                    headers=headers,
                )
            )
    return result


class ChatConfigResponse(BaseModel):
    """`GET /chats/{chat_id}/config`: the chat's effective config (masked)."""

    chat_id: str
    config: PipelineConfig
