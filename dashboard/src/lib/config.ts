import type {
    LlmConfigUpdate,
    McpServerConfigUpdate,
    PipelineConfig,
    PipelineConfigUpdate,
} from "@/api/types";

// The sentinel the server uses for masked secrets (see PipelineConfig.masked).
const MASK = "****";

export interface McpDraft {
    name: string;
    url: string;
    transport: string;
    // A JSON string of the headers object. For an existing server this is the
    // masked value (e.g. {"Authorization": "****"}); keys left at "****" are
    // preserved server-side on save.
    headersJson: string;
}

export interface DraftConfig {
    llm: { model: string; base_url: string; api_key: string };
    retrievalTopK: number | null;
    candidatePoolSize: number | null;
    textPartitionStrategy: string;
    unstructuredUseApi: boolean;
    unstructuredApiKey: string;
    agentMaxToolRounds: number | null;
    imageUseLlmDescription: boolean;
    textEmbedderModel: string;
    imageEmbedderModel: string;
    rerankerModel: string;
    embeddingBatchSize: number | null;
    mcpServers: McpDraft[];
}

// A fresh, editable draft from a (masked) config. Secrets arrive masked; the
// draft keeps them as-is so an unchanged save is a no-op for that field.
export function toDraft(config: PipelineConfig): DraftConfig {
    return {
        llm: {
            model: config.llm.model,
            base_url: config.llm.base_url,
            api_key: config.llm.api_key,
        },
        retrievalTopK: config.retrieval_top_k,
        candidatePoolSize: config.candidate_pool_size,
        textPartitionStrategy: config.text_partition_strategy,
        unstructuredUseApi: config.unstructured_use_api,
        unstructuredApiKey: config.unstructured_api_key,
        agentMaxToolRounds: config.agent_max_tool_rounds,
        imageUseLlmDescription: config.image_use_llm_description,
        textEmbedderModel: config.text_embedder_model,
        imageEmbedderModel: config.image_embedder_model,
        rerankerModel: config.reranker_model,
        embeddingBatchSize: config.embedding_batch_size,
        mcpServers: config.mcp_servers.map((s) => ({
            name: s.name,
            url: s.url,
            transport: s.transport,
            headersJson: s.headers ? JSON.stringify(s.headers) : "",
        })),
    };
}

// The minimal update body: only the fields that actually changed. This keeps a
// save that touched nothing a no-op, and lets the server merge partial changes
// over the current config.
export function buildUpdate(
    original: PipelineConfig,
    draft: DraftConfig,
): PipelineConfigUpdate {
    const update: PipelineConfigUpdate = {};

    // LLM: model / base_url when changed; api_key only when the user entered a
    // real (non-masked) value.
    const llm: LlmConfigUpdate = {};
    if (draft.llm.model !== original.llm.model) llm.model = draft.llm.model;
    if (draft.llm.base_url !== original.llm.base_url)
        llm.base_url = draft.llm.base_url;
    if (
        draft.llm.api_key &&
        draft.llm.api_key !== MASK &&
        draft.llm.api_key !== original.llm.api_key
    )
        llm.api_key = draft.llm.api_key;
    if (Object.keys(llm).length > 0) update.llm = llm;

    // Scalars / booleans.
    if (draft.retrievalTopK !== original.retrieval_top_k)
        update.retrieval_top_k = draft.retrievalTopK ?? undefined;
    if (draft.candidatePoolSize !== original.candidate_pool_size)
        update.candidate_pool_size = draft.candidatePoolSize ?? undefined;
    if (draft.textPartitionStrategy !== original.text_partition_strategy)
        update.text_partition_strategy = draft.textPartitionStrategy;
    if (draft.unstructuredUseApi !== original.unstructured_use_api)
        update.unstructured_use_api = draft.unstructuredUseApi;
    if (draft.unstructuredApiKey !== original.unstructured_api_key)
        update.unstructured_api_key = draft.unstructuredApiKey;
    if (draft.agentMaxToolRounds !== original.agent_max_tool_rounds)
        update.agent_max_tool_rounds = draft.agentMaxToolRounds ?? undefined;
    if (draft.imageUseLlmDescription !== original.image_use_llm_description)
        update.image_use_llm_description = draft.imageUseLlmDescription;
    if (draft.textEmbedderModel !== original.text_embedder_model)
        update.text_embedder_model = draft.textEmbedderModel;
    if (draft.imageEmbedderModel !== original.image_embedder_model)
        update.image_embedder_model = draft.imageEmbedderModel;
    if (draft.rerankerModel !== original.reranker_model)
        update.reranker_model = draft.rerankerModel;
    if (draft.embeddingBatchSize !== original.embedding_batch_size)
        update.embedding_batch_size = draft.embeddingBatchSize ?? undefined;

    // MCP servers: name-keyed. Only sent when the set of (name, url, transport)
    // changed, so reordering or adding/removing/renaming triggers a save.
    // Headers echo the masked values for untouched servers, which the server
    // preserves.
    const originalSig = mcpSignature(original.mcp_servers);
    const draftSig = mcpSignatureFromDraft(draft.mcpServers);
    if (originalSig !== draftSig) {
        update.mcp_servers = draft.mcpServers.map((s): McpServerConfigUpdate => {
            const out: McpServerConfigUpdate = { name: s.name };
            if (s.url) out.url = s.url;
            if (s.transport) out.transport = s.transport;
            const headers = parseHeaders(s.headersJson);
            if (headers && Object.keys(headers).length > 0)
                out.headers = headers;
            return out;
        });
    }

    return update;
}

function mcpSignature(servers: { name: string; url: string; transport: string }[]): string {
    return servers.map((s) => `${s.name}|${s.url}|${s.transport}`).join(";");
}

function mcpSignatureFromDraft(draft: McpDraft[]): string {
    return mcpSignature(draft);
}

export function parseHeaders(json: string): Record<string, string> | null {
    if (!json || !json.trim()) return null;
    try {
        const parsed: unknown = JSON.parse(json);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            return parsed as Record<string, string>;
        }
        return null;
    } catch {
        return null;
    }
}
