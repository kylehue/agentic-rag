import { beforeEach, describe, expect, it, vi } from "vitest";
import { createPinia, setActivePinia } from "pinia";
import { ApiError, api } from "@/api/client";
import type { PipelineConfig } from "@/api/types";
import { useAppStore } from "@/store/app";
import { useConfigStore } from "@/store/config";

vi.mock("@/api/client", async () => {
    const { mockClientFactory } = await import("../tests/mock-client");
    return mockClientFactory();
});

function configFixture(): PipelineConfig {
    return {
        llm: {
            model: "gpt-4o",
            base_url: "https://api.example/v1",
            api_key: "****",
        },
        mcp_servers: [],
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

describe("config store", () => {
    let store: ReturnType<typeof useConfigStore>;
    let app: ReturnType<typeof useAppStore>;

    beforeEach(() => {
        setActivePinia(createPinia());
        app = useAppStore();
        // Pre-set an active chat so ensureActiveChat short-circuits (no API).
        app.activeChatId = "c1";
        store = useConfigStore();
    });

    it("loads the masked config and seeds the draft", async () => {
        const fixture = configFixture();
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: fixture,
        });
        await store.load("c1");
        expect(store.original).toEqual(fixture);
        expect(store.draft?.retrievalTopK).toBe(5);
        expect(store.chatId).toBe("c1");
        expect(store.hasChanges).toBe(false);
    });

    it("marks the draft dirty when a field changes", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 9;
        expect(store.hasChanges).toBe(true);
    });

    it("saves only the changed fields and refreshes the baseline", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 9;
        const saved = configFixture();
        saved.retrieval_top_k = 9;
        vi.mocked(api.updateChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: saved,
        });
        await store.save();
        expect(api.updateChatConfig).toHaveBeenCalledWith("c1", {
            retrieval_top_k: 9,
        });
        expect(store.original?.retrieval_top_k).toBe(9);
        expect(store.hasChanges).toBe(false);
    });

    it("does not call the API when nothing changed", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        await store.save();
        expect(api.updateChatConfig).not.toHaveBeenCalled();
    });

    it("resets the draft to the saved baseline", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 9;
        expect(store.hasChanges).toBe(true);
        store.reset();
        expect(store.draft!.retrievalTopK).toBe(5);
        expect(store.hasChanges).toBe(false);
    });

    it("surfaces the server 409 detail when saving is rejected", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.textEmbedderModel = "bge-large-en-v1.5";
        vi.mocked(api.updateChatConfig).mockRejectedValue(
            new ApiError(409, "embedder locked"),
        );
        await store.save();
        expect(store.error).toBe("embedder locked");
        expect(store.saving).toBe(false);
    });

    it("never creates a chat, and drops the draft when the chat changes", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 9;

        app.activeChatId = null;
        await Promise.resolve();
        store.open();
        expect(api.createChat).not.toHaveBeenCalled();
        expect(store.isOpen).toBe(false);
        expect(store.draft).toBeNull();
        expect(store.chatId).toBeNull();
    });

    it("ignores a config that arrives after the user switched chats", async () => {
        let resolveSlow!: (value: {
            chat_id: string;
            config: PipelineConfig;
        }) => void;
        vi.mocked(api.getChatConfig)
            .mockImplementationOnce(() => new Promise((r) => (resolveSlow = r)))
            .mockResolvedValueOnce({
                chat_id: "c2",
                config: { ...configFixture(), retrieval_top_k: 7 },
            });
        const slow = store.load("c1");
        await store.load("c2");
        resolveSlow({ chat_id: "c1", config: configFixture() });
        await slow;
        expect(store.chatId).toBe("c2");
        expect(store.draft?.retrievalTopK).toBe(7);
    });

    it("an ingestion save sends only the ingestion fields", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 9; // an unsaved edit in Settings
        store.draft!.textPartitionStrategy = "hi_res";
        vi.mocked(api.updateChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: { ...configFixture(), text_partition_strategy: "hi_res" },
        });
        await store.saveIngestion();
        expect(api.updateChatConfig).toHaveBeenCalledWith("c1", {
            text_partition_strategy: "hi_res",
        });
        // The Settings edit is still pending, not lost.
        expect(store.draft!.retrievalTopK).toBe(9);
        expect(store.hasIngestionChanges).toBe(false);
    });

    it("blocks saving an invalid draft", async () => {
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
        await store.load("c1");
        store.draft!.retrievalTopK = 0;
        await store.save();
        expect(api.updateChatConfig).not.toHaveBeenCalled();
        expect(store.error).toContain("Top K");
    });
});
