import { beforeEach, describe, expect, it, vi } from "vitest";
import { createPinia, setActivePinia } from "pinia";
import { api } from "@/api/client";
import { useAppStore } from "@/store/app";
import { useConfigStore } from "@/store/config";
import SourcesPanel from "./SourcesPanel.vue";
import { mount } from "../tests/mount";

vi.mock("@/api/client", async () => {
    const { mockClientFactory } = await import("../tests/mock-client");
    return mockClientFactory();
});

describe("SourcesPanel", () => {
    let store: ReturnType<typeof useAppStore>;

    beforeEach(() => {
        window.localStorage.clear();
        setActivePinia(createPinia());
        store = useAppStore();
        store.authStatus = "authed";
        store.activeChatId = "c1";
    });

    it("shows the total count (in-flight plus durable)", () => {
        store.activeChatFiles = [
            {
                source_id: "s1",
                filename: "a.txt",
                content_type: "text/plain",
                chat_id: "c1",
            },
        ];
        store.ingests = {
            "b.txt": {
                filename: "b.txt",
                jobId: "j1",
                status: "running",
                stage: "embedding",
                pluginState: "text: partitioning",
                chunkCount: null,
                error: null,
                progress: 85,
            },
        };
        const wrapper = mount(SourcesPanel);
        expect(wrapper.find('[data-testid="sources-total"]').text()).toBe("2");
    });

    it("renders ingest rows with state, stage, and plugin detail", () => {
        store.ingests = {
            "b.txt": {
                filename: "b.txt",
                jobId: "j1",
                status: "running",
                stage: "embedding",
                pluginState: "text: partitioning",
                chunkCount: null,
                error: null,
                progress: 85,
            },
        };
        const wrapper = mount(SourcesPanel);
        const row = wrapper.find('[data-testid="ingest-row"]');
        expect(row.attributes("data-status")).toBe("running");
        expect(row.find('[data-testid="ingest-filename"]').text()).toBe(
            "b.txt",
        );
        expect(row.find('[data-testid="ingest-stage"]').text()).toBe(
            "embedding · text: partitioning",
        );
        expect(row.find('[data-testid="ingest-spinner"]').exists()).toBe(true);
    });

    it("renders failed rows with the error message", () => {
        store.ingests = {
            "bad.txt": {
                filename: "bad.txt",
                jobId: "j1",
                status: "error",
                stage: "failed",
                pluginState: null,
                chunkCount: null,
                error: "Invalid document.",
                progress: 100,
            },
        };
        const wrapper = mount(SourcesPanel);
        const row = wrapper.find('[data-testid="ingest-row"]');
        expect(row.attributes("data-status")).toBe("error");
        expect(row.find('[data-testid="ingest-cross"]').exists()).toBe(true);
        expect(row.find('[data-testid="ingest-error"]').text()).toBe(
            "Invalid document.",
        );
    });

    it("dismisses a failed row", async () => {
        store.ingests = {
            j1: {
                filename: "bad.txt",
                jobId: "j1",
                status: "error",
                stage: "failed",
                pluginState: null,
                chunkCount: null,
                error: "Invalid document.",
                progress: 100,
            },
        };
        const wrapper = mount(SourcesPanel);
        await wrapper.find('[data-testid="ingest-cross"]').trigger("click");
        expect(store.ingests).toEqual({});
    });

    it("renders file rows with kind label and short id", () => {
        store.activeChatFiles = [
            {
                source_id: "abcdef12-3456-7890",
                filename: "report.pdf",
                content_type: "application/pdf",
                chat_id: "c1",
            },
        ];
        const wrapper = mount(SourcesPanel);
        const row = wrapper.find('[data-testid="file-row"]');
        expect(row.find('[data-testid="file-name"]').text()).toBe("report.pdf");
        expect(row.find('[data-testid="file-kind"]').text()).toBe(
            "PDF · abcdef12",
        );
    });

    it("opens the preview when a filename is clicked", async () => {
        store.activeChatFiles = [
            {
                source_id: "s1",
                filename: "a.txt",
                content_type: "text/plain",
                chat_id: "c1",
            },
        ];
        const wrapper = mount(SourcesPanel);
        await wrapper.find('[data-testid="file-name"]').trigger("click");
        expect(store.filePreview).toEqual({ sourceId: "s1" });
    });

    it("asks for confirmation before deleting a file", async () => {
        store.activeChatFiles = [
            {
                source_id: "s1",
                filename: "a.txt",
                content_type: "text/plain",
                chat_id: "c1",
            },
        ];
        vi.mocked(api.deleteFile).mockResolvedValue({
            chat_id: "c1",
            origin_source_id: "s1",
            deleted_files: 1,
        });
        const wrapper = mount(SourcesPanel);
        await wrapper.find('[data-testid="file-delete"]').trigger("click");
        expect(store.confirm).toMatchObject({
            title: "Delete file",
            destructive: true,
        });
        await store.executeConfirm();
        expect(store.confirm).toBeNull();
        expect(vi.mocked(api.deleteFile)).toHaveBeenCalledWith("s1", "c1");
        expect(store.activeChatFiles).toEqual([]);
    });

    it("shows the empty state", () => {
        const wrapper = mount(SourcesPanel);
        expect(wrapper.text()).toContain("No files yet.");
    });

    it("shows the ingestion settings (strategy + explanation + API toggle)", async () => {
        const configStore = useConfigStore();
        // Pre-load the config store so the ingestion block renders (no API
        // round-trip needed for this assertion).
        const fixture = {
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
            text_embedder_model: "BAAI/bge-small-en-v1.5",
            image_embedder_model: "Qdrant/clip-ViT-B-32-vision",
            reranker_model: "Xenova/ms-marco-MiniLM-L-6-v2",
            embedding_batch_size: 100,
        };
        configStore.original = fixture;
        configStore.chatId = "c1"; // make ensureLoaded a no-op on mount
        configStore.draft = {
            llm: { ...fixture.llm },
            retrievalTopK: fixture.retrieval_top_k,
            candidatePoolSize: fixture.candidate_pool_size,
            textPartitionStrategy: fixture.text_partition_strategy,
            unstructuredUseApi: fixture.unstructured_use_api,
            unstructuredApiKey: fixture.unstructured_api_key,
            agentMaxToolRounds: fixture.agent_max_tool_rounds,
            imageUseLlmDescription: fixture.image_use_llm_description,
            textEmbedderModel: fixture.text_embedder_model,
            imageEmbedderModel: fixture.image_embedder_model,
            rerankerModel: fixture.reranker_model,
            embeddingBatchSize: fixture.embedding_batch_size,
            mcpServers: [],
        };
        const wrapper = mount(SourcesPanel);
        await wrapper.vm.$nextTick();
        // The strategy select + its explanation render.
        expect(wrapper.find('[data-testid="cfg-strategy"]').exists()).toBe(
            true,
        );
        expect(
            wrapper.find('[data-testid="cfg-strategy-desc"]').text(),
        ).toMatch(/fast/i);
        // The API toggle + the scoped save button render.
        expect(wrapper.find('[data-testid="cfg-use-api"]').exists()).toBe(true);
        expect(wrapper.find('[data-testid="cfg-ingest-save"]').exists()).toBe(
            true,
        );
    });
});
