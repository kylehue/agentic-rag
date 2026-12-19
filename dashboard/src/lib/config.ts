import type {
    LlmConfigUpdate,
    McpServerConfigUpdate,
    PipelineConfig,
    PipelineConfigUpdate,
} from "@/api/types";

// The sentinel the server uses for masked secrets (see PipelineConfig.masked).
export const MASK = "****";

// Mirrors the server's PipelineConfigUpdate limits.
export const LIMITS = {
    retrievalTopK: { min: 1, max: 50, label: "Top K" },
    candidatePoolSize: { min: 1, max: 500, label: "Candidate pool size" },
    agentMaxToolRounds: { min: 1, max: 50, label: "Agent tool rounds" },
    embeddingBatchSize: { min: 1, max: 512, label: "Embedding batch size" },
} as const;

const MCP_NAME = /^[A-Za-z0-9_-]{1,40}$/;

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

    // Scalars / booleans. An empty number field is a validation error (see
    // validateDraft), never an omitted field.
    if (
        draft.retrievalTopK !== null &&
        draft.retrievalTopK !== original.retrieval_top_k
    )
        update.retrieval_top_k = draft.retrievalTopK;
    if (
        draft.candidatePoolSize !== null &&
        draft.candidatePoolSize !== original.candidate_pool_size
    )
        update.candidate_pool_size = draft.candidatePoolSize;
    if (draft.textPartitionStrategy !== original.text_partition_strategy)
        update.text_partition_strategy = draft.textPartitionStrategy;
    if (draft.unstructuredUseApi !== original.unstructured_use_api)
        update.unstructured_use_api = draft.unstructuredUseApi;
    if (
        draft.unstructuredApiKey !== original.unstructured_api_key &&
        draft.unstructuredApiKey !== MASK
    )
        update.unstructured_api_key = draft.unstructuredApiKey;
    if (
        draft.agentMaxToolRounds !== null &&
        draft.agentMaxToolRounds !== original.agent_max_tool_rounds
    )
        update.agent_max_tool_rounds = draft.agentMaxToolRounds;
    if (draft.imageUseLlmDescription !== original.image_use_llm_description)
        update.image_use_llm_description = draft.imageUseLlmDescription;
    if (draft.textEmbedderModel !== original.text_embedder_model)
        update.text_embedder_model = draft.textEmbedderModel;
    if (draft.imageEmbedderModel !== original.image_embedder_model)
        update.image_embedder_model = draft.imageEmbedderModel;
    if (draft.rerankerModel !== original.reranker_model)
        update.reranker_model = draft.rerankerModel;
    if (
        draft.embeddingBatchSize !== null &&
        draft.embeddingBatchSize !== original.embedding_batch_size
    )
        update.embedding_batch_size = draft.embeddingBatchSize;

    // MCP servers: name-keyed, sent whole when anything about them changed
    // (order, names, urls, transports or headers). Each server's headers are
    // its full header set: masked values mean "keep", a removed key is
    // removed.
    const originalSig = mcpSignature(
        original.mcp_servers.map((s) => ({ ...s, headers: s.headers ?? {} })),
    );
    const draftSig = mcpSignature(
        draft.mcpServers.map((s) => ({
            ...s,
            headers: parseHeaders(s.headersJson) ?? {
                "invalid json": s.headersJson,
            },
        })),
    );
    if (originalSig !== draftSig) {
        update.mcp_servers = draft.mcpServers.map(
            (s): McpServerConfigUpdate => {
                const out: McpServerConfigUpdate = { name: s.name };
                if (s.url) out.url = s.url;
                if (s.transport) out.transport = s.transport;
                out.headers = parseHeaders(s.headersJson) ?? {};
                return out;
            },
        );
    }

    return update;
}

function mcpSignature(
    servers: {
        name: string;
        url: string;
        transport: string;
        headers: Record<string, string>;
    }[],
): string {
    return JSON.stringify(
        servers.map((s) => [
            s.name,
            s.url,
            s.transport,
            Object.entries(s.headers).sort(([a], [b]) => a.localeCompare(b)),
        ]),
    );
}

// Problems that would make a save fail or do something the user didn't
// mean. Save stays disabled while there are any.
export function validateDraft(
    original: PipelineConfig,
    draft: DraftConfig,
): string[] {
    const errors: string[] = [];
    for (const [key, limit] of Object.entries(LIMITS)) {
        const value = draft[key as keyof typeof LIMITS];
        if (value === null || !Number.isInteger(value))
            errors.push(`${limit.label} must be a whole number.`);
        else if (value < limit.min || value > limit.max)
            errors.push(
                `${limit.label} must be between ${limit.min} and ${limit.max}.`,
            );
    }
    if (!draft.llm.model.trim()) errors.push("The LLM model is required.");
    if (!/^https?:\/\//.test(draft.llm.base_url.trim()))
        errors.push("The LLM base URL must start with http:// or https://.");

    const byName = new Map(original.mcp_servers.map((s) => [s.name, s]));
    const names = new Set<string>();
    for (const server of draft.mcpServers) {
        const label = server.name || "An MCP server";
        if (!MCP_NAME.test(server.name))
            errors.push(
                `${label}: names use letters, digits, dashes or underscores (up to 40).`,
            );
        if (names.has(server.name))
            errors.push(`${label}: the name is used twice.`);
        names.add(server.name);
        if (!/^https?:\/\//.test(server.url.trim()))
            errors.push(
                `${label}: the URL must start with http:// or https://.`,
            );
        const headers = parseHeaders(server.headersJson);
        if (server.headersJson.trim() && headers === null) {
            errors.push(`${label}: headers must be a JSON object of strings.`);
            continue;
        }
        const masked = Object.entries(headers ?? {})
            .filter(([, value]) => value === MASK)
            .map(([key]) => key);
        const existing = byName.get(server.name);
        const sameHost = existing !== undefined && existing.url === server.url;
        if (masked.length > 0 && !sameHost)
            errors.push(
                `${label}: saved header values (${masked.join(", ")}) can't move to a new name or URL. Enter them again.`,
            );
    }
    return errors;
}

// The headers object, {} for an empty field, or null when the text isn't a
// JSON object of string values.
export function parseHeaders(json: string): Record<string, string> | null {
    if (!json || !json.trim()) return {};
    try {
        const parsed: unknown = JSON.parse(json);
        if (
            parsed &&
            typeof parsed === "object" &&
            !Array.isArray(parsed) &&
            Object.values(parsed).every((v) => typeof v === "string")
        ) {
            return parsed as Record<string, string>;
        }
        return null;
    } catch {
        return null;
    }
}
