import { computed, ref } from "vue";
import { defineStore } from "pinia";
import { ApiError, api } from "@/api/client";
import type { PipelineConfig } from "@/api/types";
import { buildUpdate, toDraft, type DraftConfig } from "@/lib/config";
import { toast } from "@/components/ui/use-toast";
import { useAppStore } from "./app";

// The settings sheet's state: which chat it is editing, the masked baseline it
// diffs against, the live draft, and the load/save lifecycle. Kept separate
// from the app store because it is a self-contained feature (open, edit, save).
export const useConfigStore = defineStore("config", () => {
    const app = useAppStore();

    const isOpen = ref(false);
    const loading = ref(false);
    const saving = ref(false);
    const error = ref<string | null>(null);
    // The last server-confirmed config, masked. The diff baseline for save().
    const original = ref<PipelineConfig | null>(null);
    const draft = ref<DraftConfig | null>(null);
    // The chat this draft targets (resolved from the active chat on load).
    const chatId = ref<string | null>(null);

    const hasChanges = computed(() => {
        if (!original.value || !draft.value) return false;
        return Object.keys(buildUpdate(original.value, draft.value)).length > 0;
    });

    // Load a specific chat's config (the sources panel). `target` is the
    // active chat when omitted (the settings sheet path, which may mint one).
    async function load(target?: string): Promise<void> {
        error.value = null;
        loading.value = true;
        try {
            const id = target ?? (await app.ensureActiveChat());
            if (!id) return;
            chatId.value = id;
            const response = await api.getChatConfig(id);
            original.value = response.config;
            draft.value = toDraft(response.config);
        } catch (err) {
            error.value = detail(err);
        } finally {
            loading.value = false;
        }
    }

    // Ensure the current chat's config is loaded (no-op if already loaded for
    // that chat). When `mint` is set, an active chat is created if none
    // exists: the sources panel passes this because opening it establishes
    // the chat context (the same as uploading a file would). The settings
    // sheet does not mint from this path (its `open` has its own path).
    function ensureLoaded(mint = false): void {
        if (!app.activeChatId) {
            if (mint) void load();
            return;
        }
        if (chatId.value !== app.activeChatId && !loading.value)
            void load(app.activeChatId);
    }

    // Reload the draft from the last saved baseline (the "Reset" affordance).
    function reset(): void {
        if (original.value) draft.value = toDraft(original.value);
        error.value = null;
    }

    async function save(): Promise<void> {
        if (!original.value || !draft.value || !chatId.value || saving.value)
            return;
        const update = buildUpdate(original.value, draft.value);
        if (Object.keys(update).length === 0) {
            close();
            return;
        }
        saving.value = true;
        error.value = null;
        try {
            const response = await api.updateChatConfig(chatId.value, update);
            original.value = response.config;
            draft.value = toDraft(response.config);
            toast({ title: "Settings saved", variant: "default" });
        } catch (err) {
            // A 409 (embedder locked after ingestion) is the only expected
            // conflict; surface its detail.
            error.value = detail(err);
        } finally {
            saving.value = false;
        }
    }

    function open(): void {
        isOpen.value = true;
        // On the "New chat" screen there is no active chat yet; load() mints
        // one. Otherwise ensureLoaded is enough.
        if (!app.activeChatId) void load();
        else ensureLoaded();
    }

    function close(): void {
        isOpen.value = false;
    }

    function detail(err: unknown): string {
        // A 409 (embedder locked after ingestion) or 400 carries a human
        // detail from the server; network/other errors keep their message.
        if (err instanceof ApiError) return err.message;
        return err instanceof Error ? err.message : "Something went wrong";
    }

    return {
        isOpen,
        loading,
        saving,
        error,
        original,
        draft,
        chatId,
        hasChanges,
        load,
        ensureLoaded,
        reset,
        save,
        open,
        close,
    };
});
