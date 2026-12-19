import { beforeEach, describe, expect, it, vi } from "vitest";
import { createPinia, setActivePinia } from "pinia";
import { api } from "@/api/client";
import type { PipelineConfig } from "@/api/types";
import { useConfigStore } from "@/store/config";
import { useAppStore } from "@/store/app";
import ChatConfigSheet from "./ChatConfigSheet.vue";
import { mount } from "../tests/mount";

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
        text_embedder_model: "BAAI/bge-small-en-v1.5",
        image_embedder_model: "Qdrant/clip-ViT-B-32-vision",
        reranker_model: "Xenova/ms-marco-MiniLM-L-6-v2",
        embedding_batch_size: 100,
    };
}

describe("ChatConfigSheet", () => {
    let configStore: ReturnType<typeof useConfigStore>;
    let app: ReturnType<typeof useAppStore>;

    beforeEach(() => {
        window.localStorage.clear();
        setActivePinia(createPinia());
        app = useAppStore();
        app.authStatus = "authed";
        app.activeChatId = "c1";
        configStore = useConfigStore();
        vi.mocked(api.getChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: configFixture(),
        });
    });

    async function openAndLoad() {
        const wrapper = mount(ChatConfigSheet, { props: {} });
        configStore.isOpen = true;
        await configStore.load("c1");
        await wrapper.vm.$nextTick();
        return wrapper;
    }

    it("renders nothing while closed", async () => {
        const wrapper = mount(ChatConfigSheet);
        configStore.isOpen = false;
        await wrapper.vm.$nextTick();
        expect(wrapper.find('[data-testid="config-body"]').exists()).toBe(
            false,
        );
    });

    it("shows the form once loaded and open", async () => {
        const wrapper = await openAndLoad();
        await wrapper.vm.$nextTick();
        expect(wrapper.find('[data-testid="config-body"]').exists()).toBe(true);
        expect(
            (
                wrapper.find('[data-testid="cfg-llm-model"]')
                    .element as HTMLInputElement
            ).value,
        ).toBe("gpt-4o");
        expect(wrapper.find('[data-testid="cfg-topk"]').exists()).toBe(true);
        expect(wrapper.findAll('[data-testid="cfg-server"]').length).toBe(1);
    });

    it("renders the embedder/reranker model fields as dropdowns", async () => {
        const wrapper = await openAndLoad();
        await wrapper.vm.$nextTick();
        for (const id of ["cfg-text-emb", "cfg-image-emb", "cfg-reranker"]) {
            const el = wrapper.find(`[data-testid="${id}"]`)
                .element as HTMLSelectElement;
            expect(el.tagName).toBe("SELECT");
            // The current model is an option (included even if not curated).
            const options = [...el.options].map((o) => o.value);
            expect(options).toContain(el.value);
        }
        // The LLM model stays an input (free-form) but offers suggestions.
        const llm = wrapper.find('[data-testid="cfg-llm-model"]')
            .element as HTMLInputElement;
        expect(llm.tagName).toBe("INPUT");
        expect(llm.getAttribute("list")).toBe("cfg-llm-model-list");
    });

    it("shows a per-strategy explanation below the partition select", async () => {
        const wrapper = await openAndLoad();
        await wrapper.vm.$nextTick();
        expect(
            wrapper.find('[data-testid="cfg-strategy-desc"]').text(),
        ).toMatch(/fast/i);
        // Switching the strategy swaps the explanation.
        configStore.draft!.textPartitionStrategy = "hi_res";
        await wrapper.vm.$nextTick();
        expect(
            wrapper.find('[data-testid="cfg-strategy-desc"]').text(),
        ).toMatch(/layout/i);
    });

    it("disables the embedder/reranker dropdowns once files exist", async () => {
        const wrapper = await openAndLoad();
        // No files: the dropdowns are enabled.
        const textEmb = wrapper.find('[data-testid="cfg-text-emb"]')
            .element as HTMLSelectElement;
        expect(textEmb.disabled).toBe(false);
        expect(
            wrapper.find('[data-testid="cfg-embedders-locked"]').exists(),
        ).toBe(false);
        // Add a file: the lock note appears and the dropdowns disable.
        app.activeChatFiles = [
            {
                source_id: "s1",
                filename: "a.txt",
                content_type: "text/plain",
                chat_id: "c1",
            },
        ];
        await wrapper.vm.$nextTick();
        expect(
            wrapper.find('[data-testid="cfg-embedders-locked"]').exists(),
        ).toBe(true);
        expect(
            (
                wrapper.find('[data-testid="cfg-text-emb"]')
                    .element as HTMLSelectElement
            ).disabled,
        ).toBe(true);
        // The reranker only reorders results, so it is never locked.
        expect(
            (
                wrapper.find('[data-testid="cfg-reranker"]')
                    .element as HTMLSelectElement
            ).disabled,
        ).toBe(false);
    });

    it("the Save button is disabled when nothing changed", async () => {
        const wrapper = await openAndLoad();
        const saveEl = wrapper.find('[data-testid="cfg-save"]')
            .element as HTMLButtonElement;
        expect(saveEl.disabled).toBe(true);
    });

    it("enables Save when a field changes and sends only the change", async () => {
        const wrapper = await openAndLoad();
        const topk = wrapper.find('[data-testid="cfg-topk"]');
        (topk.element as HTMLInputElement).value = "9";
        await topk.trigger("input");
        await wrapper.vm.$nextTick();
        expect(configStore.hasChanges).toBe(true);

        const saveEl = wrapper.find('[data-testid="cfg-save"]')
            .element as HTMLButtonElement;
        expect(saveEl.disabled).toBe(false);

        const saved = configFixture();
        saved.retrieval_top_k = 9;
        vi.mocked(api.updateChatConfig).mockResolvedValue({
            chat_id: "c1",
            config: saved,
        });
        await saveEl.click();
        await wrapper.vm.$nextTick();
        expect(api.updateChatConfig).toHaveBeenCalledWith("c1", {
            retrieval_top_k: 9,
        });
    });

    it("shows the inline error when save is rejected (409 embedder lock)", async () => {
        const wrapper = await openAndLoad();
        configStore.draft!.textEmbedderModel = "bge-large-en-v1.5";
        await wrapper.vm.$nextTick();
        const { ApiError } = await import("@/api/client");
        vi.mocked(api.updateChatConfig).mockRejectedValue(
            new ApiError(409, "embedder locked"),
        );
        const saveEl = wrapper.find('[data-testid="cfg-save"]')
            .element as HTMLButtonElement;
        await saveEl.click();
        await wrapper.vm.$nextTick();
        expect(wrapper.find('[data-testid="config-error"]').text()).toContain(
            "embedder locked",
        );
    });

    it("adds and removes an MCP server", async () => {
        const wrapper = await openAndLoad();
        await (
            wrapper.find('[data-testid="cfg-add-server"]')
                .element as HTMLButtonElement
        ).click();
        await wrapper.vm.$nextTick();
        expect(wrapper.findAll('[data-testid="cfg-server"]').length).toBe(2);
        // Remove the last one.
        const removeButtons = wrapper.findAll(
            '[data-testid="cfg-server-remove"]',
        );
        await (
            removeButtons[removeButtons.length - 1].element as HTMLButtonElement
        ).click();
        await wrapper.vm.$nextTick();
        expect(wrapper.findAll('[data-testid="cfg-server"]').length).toBe(1);
    });

    it("Reset restores the draft to the saved baseline", async () => {
        const wrapper = await openAndLoad();
        configStore.draft!.retrievalTopK = 9;
        await wrapper.vm.$nextTick();
        expect(configStore.hasChanges).toBe(true);
        await (
            wrapper.find('[data-testid="cfg-reset"]')
                .element as HTMLButtonElement
        ).click();
        await wrapper.vm.$nextTick();
        expect(configStore.draft!.retrievalTopK).toBe(5);
        expect(configStore.hasChanges).toBe(false);
    });
});
