from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.plugins.text import PartitionStrategy

# What secrets look like in API responses. A client that echoes it back means
# "unchanged", never "set the secret to this string".
MASK = "****"

McpTransport = Literal["streamable_http", "sse"]

# MCP tool names are namespaced as `{server}__{tool}`, and providers only
# accept [A-Za-z0-9_-] in tool names.
MCP_SERVER_NAME_PATTERN = r"^[A-Za-z0-9_-]{1,40}$"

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

    Empty fields mean "the server default" (OPENAI_MODEL, OPENAI_BASE_URL,
    OPENAI_API_KEY), so a chat that never changed its LLM follows the
    server's settings when they change. See `effective_llm`.
    """

    model: str = ""
    base_url: str = ""
    api_key: str = ""


class LlmConfigUpdate(BaseModel):
    """A partial LLM change: set only the fields you want to change."""

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None


class McpServerConfig(BaseModel):
    """One MCP server the agent connects to (client direction)."""

    name: str = Field(pattern=MCP_SERVER_NAME_PATTERN)
    url: str
    transport: McpTransport = "streamable_http"
    headers: dict[str, str] = Field(default_factory=dict)


class McpServerConfigUpdate(BaseModel):
    """A name-keyed MCP server change.

    The client only ever sees masked headers (secrets), so it cannot resend a
    full `McpServerConfig` without clobbering the real header values. This
    update is merged by `name` against the current list (see
    `_merge_mcp_servers`): `url`/`transport` are optional, a provided header
    map is the server's full header set (masked values mean "keep"), and a
    server is dropped only if its name is absent from the list.
    """

    name: str = Field(pattern=MCP_SERVER_NAME_PATTERN)
    url: str | None = None
    transport: McpTransport | None = None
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
            # The LLM is left at the server defaults (empty fields), resolved
            # when the profile is built (see `effective_llm`): server secrets
            # are never copied into a chat's config, and the chat follows
            # the server's LLM settings when they change.
            llm=LlmConfig(),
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
            clone.llm.api_key = MASK
        if clone.unstructured_api_key:
            clone.unstructured_api_key = MASK
        for server in clone.mcp_servers:
            server.headers = {key: MASK for key in server.headers}
        return clone

    def without_server_secrets(self, settings: Settings) -> "PipelineConfig":
        """A copy with server values replaced by the "server default" marker
        (empty). Configs persisted by older versions stored the real server
        key, endpoint and model: the key must not follow the chat to another
        endpoint, and a chat on the server's endpoint should keep following
        it when the server's settings change."""
        clone = self.model_copy(deep=True)
        if settings.OPENAI_API_KEY and clone.llm.api_key == settings.OPENAI_API_KEY:
            # The chat was using the server's key, so it was on the server's
            # endpoint when it was saved.
            clone.llm.api_key = ""
            clone.llm.base_url = ""
        if clone.llm.base_url and _same_url(clone.llm.base_url, settings.OPENAI_BASE_URL):
            clone.llm.base_url = ""
        if clone.llm.model == settings.OPENAI_MODEL:
            clone.llm.model = ""
        if (
            settings.UNSTRUCTURED_API_KEY
            and clone.unstructured_api_key == settings.UNSTRUCTURED_API_KEY
        ):
            clone.unstructured_api_key = ""
        return clone


def effective_llm(config: PipelineConfig, settings: Settings) -> LlmConfig:
    """The model, endpoint and key to call the chat's LLM with.

    Empty fields fall back to the server's settings. A chat's own key always
    wins; without one, the server's key is used only while the chat talks to
    the server's endpoint, so pointing a chat at another URL can never send
    the server's key there.
    """
    base_url = config.llm.base_url or settings.OPENAI_BASE_URL
    if config.llm.api_key:
        api_key = config.llm.api_key
    elif _same_url(base_url, settings.OPENAI_BASE_URL):
        api_key = settings.OPENAI_API_KEY
    else:
        api_key = ""
    return LlmConfig(
        model=config.llm.model or settings.OPENAI_MODEL,
        base_url=base_url,
        api_key=api_key,
    )


def effective_llm_api_key(config: PipelineConfig, settings: Settings) -> str:
    return effective_llm(config, settings).api_key


def for_display(config: PipelineConfig, settings: Settings) -> PipelineConfig:
    """The masked config with server defaults filled in, for API responses
    (a client should see which model and endpoint the chat uses)."""
    shown = config.masked()
    shown.llm.model = shown.llm.model or settings.OPENAI_MODEL
    shown.llm.base_url = shown.llm.base_url or settings.OPENAI_BASE_URL
    return shown


def effective_unstructured_api_key(config: PipelineConfig, settings: Settings) -> str:
    # The Unstructured endpoint is fixed in code, so the server key can't be
    # redirected; it is still kept out of the persisted config.
    return config.unstructured_api_key or settings.UNSTRUCTURED_API_KEY


def _same_url(a: str, b: str) -> bool:
    return a.strip().rstrip("/") == b.strip().rstrip("/")


class PipelineConfigUpdate(BaseModel):
    """A partial pipeline change (the `PUT /chats/{chat_id}/config` body).

    Every field is optional; the provided ones overlay the chat's current
    effective config. Semantics:
    - scalars / `text_embedder_model` / `reranker_model`: replace when set.
    - `llm`: `LlmConfigUpdate` merged over the current LLM (change only what
      you set). Changing `base_url` drops the stored key unless a new one is
      sent with it.
    - `mcp_servers`: when provided, replaces the whole list (merged by name).
    - `unstructured_api_key`: replace when set.
    - Secrets sent back as the mask are ignored.
    """

    llm: LlmConfigUpdate | None = None
    mcp_servers: list[McpServerConfigUpdate] | None = None
    retrieval_top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_pool_size: int | None = Field(default=None, ge=1, le=500)
    text_partition_strategy: PartitionStrategy | None = None
    unstructured_use_api: bool | None = None
    unstructured_api_key: str | None = None
    agent_max_tool_rounds: int | None = Field(default=None, ge=1, le=50)
    image_use_llm_description: bool | None = None
    text_embedder_model: str | None = None
    image_embedder_model: str | None = None
    reranker_model: str | None = None
    embedding_batch_size: int | None = Field(default=None, ge=1, le=512)

    def applies_to(self, current: PipelineConfig) -> PipelineConfig:
        """The new effective config: `current` with this update's fields set."""
        clone = current.model_copy(deep=True)

        if self.llm is not None:
            new_key = self.llm.api_key if self.llm.api_key != MASK else None
            if self.llm.model is not None:
                clone.llm.model = self.llm.model
            if self.llm.base_url is not None and (
                not clone.llm.base_url
                or not _same_url(self.llm.base_url, clone.llm.base_url)
            ):
                clone.llm.base_url = self.llm.base_url
                # A key belongs to the endpoint it was given for. Moving the
                # chat to another URL drops it unless a new one comes along.
                if new_key is None:
                    clone.llm.api_key = ""
            if new_key is not None:
                clone.llm.api_key = new_key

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
        if self.unstructured_api_key is not None and self.unstructured_api_key != MASK:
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
    - keeps a server's `transport` when the update leaves it unset;
    - a header value of the mask means "unchanged", and a header missing from
      a provided header map is removed;
    - when a server's `url` changes, its stored headers are dropped unless the
      update gives them again with real values, so secrets meant for one host
      are never sent to another;
    - drops any current server whose name is absent from the update list, and
      adds any new one (a new server can't inherit masked values).
    """
    by_name = {server.name: server for server in current}
    result: list[McpServerConfig] = []
    for update in updates:
        existing = by_name.get(update.name)
        if existing is None:
            result.append(
                McpServerConfig(
                    name=update.name,
                    url=update.url or "",
                    transport=update.transport or "streamable_http",
                    headers={
                        key: value
                        for key, value in (update.headers or {}).items()
                        if value != MASK
                    },
                )
            )
            continue

        server = existing.model_copy(deep=True)
        url_changed = update.url is not None and update.url != server.url
        if update.url is not None:
            server.url = update.url
        if update.transport is not None:
            server.transport = update.transport

        old_headers = {} if url_changed else server.headers
        if update.headers is not None:
            server.headers = {
                key: (old_headers[key] if value == MASK else value)
                for key, value in update.headers.items()
                if value != MASK or key in old_headers
            }
        else:
            server.headers = dict(old_headers)
        result.append(server)
    return result


class ChatConfigResponse(BaseModel):
    """`GET /chats/{chat_id}/config`: the chat's effective config (masked)."""

    chat_id: str
    config: PipelineConfig
