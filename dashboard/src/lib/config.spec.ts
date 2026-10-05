import { describe, expect, it } from "vitest";
import type { PipelineConfig } from "@/api/types";
import { buildUpdate, parseHeaders, toDraft } from "./config";

function sampleConfig(): PipelineConfig {
    return {
        llm: { model: "gpt-4o", base_url: "https://api.example/v1", api_key: "****" },
        mcp_servers: [
            {
                name: "parallel",
                url: "https://mcp.example/sse",
                transport: "streamable_http",
                headers: { Authorization: "****" },
            },
        ],
        retrieval_top_k: 5,
        candidate_pool_size: 50,
        text_partition_strategy: "fast",
        unstructured_use_api: false,
        unstructured_api_key: "****",
        agent_max_tool_rounds: 24,
        image_use_llm_description: false,
        text_embedder_model: "bge-small-en-v1.5",
        image_embedder_model: "ViT-L/14",
        reranker_model: "minilm-v2",
        embedding_batch_size: 100,
    };
}

describe("toDraft", () => {
    it("round-trips a masked config into an editable draft", () => {
        const draft = toDraft(sampleConfig());
        expect(draft.llm.model).toBe("gpt-4o");
        expect(draft.llm.api_key).toBe("****");
        expect(draft.retrievalTopK).toBe(5);
        expect(draft.mcpServers[0].headersJson).toBe(
            JSON.stringify({ Authorization: "****" }),
        );
    });
});

describe("buildUpdate", () => {
    it("returns an empty update when nothing changed", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        expect(buildUpdate(original, draft)).toEqual({});
    });

    it("captures only the changed scalar fields", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.retrievalTopK = 9;
        draft.textPartitionStrategy = "hi_res";
        const update = buildUpdate(original, draft);
        expect(update).toEqual({
            retrieval_top_k: 9,
            text_partition_strategy: "hi_res",
        });
    });

    it("captures changed LLM model and base_url, but not the masked api_key", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.llm.model = "gpt-4o-mini";
        draft.llm.base_url = "https://other.example/v1";
        // Leave the api_key masked: it should not be sent.
        const update = buildUpdate(original, draft);
        expect(update.llm).toEqual({
            model: "gpt-4o-mini",
            base_url: "https://other.example/v1",
        });
    });

    it("sends a newly entered (non-masked) api_key", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.llm.api_key = "sk-real-123";
        const update = buildUpdate(original, draft);
        expect(update.llm?.api_key).toBe("sk-real-123");
    });

    it("detects an MCP server removal", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.mcpServers = [];
        const update = buildUpdate(original, draft);
        expect(update.mcp_servers).toEqual([]);
    });

    it("detects an MCP url change with preserved masked headers", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.mcpServers[0].url = "https://mcp2.example/sse";
        const update = buildUpdate(original, draft);
        expect(update.mcp_servers).toEqual([
            {
                name: "parallel",
                url: "https://mcp2.example/sse",
                transport: "streamable_http",
                headers: { Authorization: "****" },
            },
        ]);
    });

    it("adds a new MCP server", () => {
        const original = sampleConfig();
        const draft = toDraft(original);
        draft.mcpServers.push({
            name: "new",
            url: "https://new.example",
            transport: "sse",
            headersJson: "",
        });
        const update = buildUpdate(original, draft);
        expect(update.mcp_servers).toHaveLength(2);
        expect(update.mcp_servers?.[1]).toEqual({
            name: "new",
            url: "https://new.example",
            transport: "sse",
        });
    });
});

describe("parseHeaders", () => {
    it("parses a headers JSON object", () => {
        expect(parseHeaders('{"a":"b"}')).toEqual({ a: "b" });
    });
    it("returns null for empty or invalid input", () => {
        expect(parseHeaders("")).toBeNull();
        expect(parseHeaders("not json")).toBeNull();
        expect(parseHeaders("[1,2]")).toBeNull();
    });
});
