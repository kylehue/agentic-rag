import { computed, ref, watch } from "vue";
import { defineStore } from "pinia";
import { ApiError, api } from "@/api/client";
import type { PipelineConfig, PipelineConfigUpdate } from "@/api/types";
import {
    buildUpdate,
    toDraft,
    validateDraft,
    type DraftConfig,
} from "@/lib/config";
import { toast } from "@/components/ui/use-toast";
import { useAppStore } from "./app";

// The settings sheet's state: which chat it is editing, the masked baseline it
// diffs against, the live draft, and the load/save lifecycle. Kept separate
// from the app store because it is a self-contained feature (open, edit, save).
// The draft fields behind some update keys, for a partial save.
const DRAFT_FIELD: Partial<
    Record<keyof PipelineConfigUpdate, keyof DraftConfig>
> = {
    text_partition_strategy: "textPartitionStrategy",
    unstructured_use_api: "unstructuredUseApi",
    unstructured_api_key: "unstructuredApiKey",
};

function pick(
    draft: DraftConfig,
    fields: (keyof PipelineConfigUpdate)[],
): Partial<DraftConfig> {
    const out: Partial<DraftConfig> = {};
    for (const field of fields) {
        const key = DRAFT_FIELD[field];
        if (key) (out as Record<string, unknown>)[key] = draft[key];
    }
    return out;
}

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

    const update = computed<PipelineConfigUpdate>(() =>
        original.value && draft.value
            ? buildUpdate(original.value, draft.value)
            : {},
    );
    const hasChanges = computed(() => Object.keys(update.value).length > 0);
    const validationErrors = computed(() =>
        original.value && draft.value
            ? validateDraft(original.value, draft.value)
            : [],
    );

    // The ingestion fields the Sources panel edits. Its Save sends only these,
    // so unsaved edits elsewhere in the shared draft aren't saved with them.
    const INGESTION_FIELDS: (keyof PipelineConfigUpdate)[] = [
        "text_partition_strategy",
        "unstructured_use_api",
        "unstructured_api_key",
    ];
    const hasIngestionChanges = computed(() =>
        INGESTION_FIELDS.some((field) => field in update.value),
    );

    // Each load gets a ticket, so a slow response for a chat the user already
    // left can't overwrite the current chat's config.
    let loadTicket = 0;

    // Load one chat's config into the draft.
    async function load(target: string): Promise<void> {
        const ticket = ++loadTicket;
        error.value = null;
        loading.value = true;
        chatId.value = target;
        original.value = null;
        draft.value = null;
        try {
            const response = await api.getChatConfig(target);
            if (ticket !== loadTicket) return;
            original.value = response.config;
            draft.value = toDraft(response.config);
        } catch (err) {
            if (ticket === loadTicket) error.value = detail(err);
        } finally {
            if (ticket === loadTicket) loading.value = false;
        }
    }

    // Forget the loaded config (no chat, a new chat, or signed out).
    function clear(): void {
        loadTicket++;
        chatId.value = null;
        original.value = null;
        draft.value = null;
        error.value = null;
        loading.value = false;
        isOpen.value = false;
    }

    // Make sure the active chat's config is loaded. Never creates a chat.
    function ensureLoaded(): void {
        if (!app.activeChatId) {
            clear();
            return;
        }
        if (chatId.value !== app.activeChatId) void load(app.activeChatId);
    }

    // The draft always belongs to the active chat: switching, deleting or
    // signing out drops it, so a save can't land on the wrong chat.
    watch(
        () => app.activeChatId,
        (current) => {
            if (current === chatId.value) return;
            if (!current) clear();
            else void load(current);
        },
    );
    watch(
        () => app.authStatus,
        (status) => {
            if (status !== "authed") clear();
        },
    );

    // Reload the draft from the last saved baseline (the "Reset" affordance).
    function reset(): void {
        if (original.value) draft.value = toDraft(original.value);
        error.value = null;
    }

    // Save the draft's changes, or only `fields` of them.
    async function save(
        fields?: (keyof PipelineConfigUpdate)[],
    ): Promise<void> {
        if (!original.value || !draft.value || !chatId.value || saving.value)
            return;
        let body = update.value;
        if (fields) {
            body = Object.fromEntries(
                Object.entries(body).filter(([key]) =>
                    fields.includes(key as keyof PipelineConfigUpdate),
                ),
            ) as PipelineConfigUpdate;
        }
        if (Object.keys(body).length === 0) return;
        if (!fields && validationErrors.value.length > 0) {
            error.value = validationErrors.value[0];
            return;
        }
        const target = chatId.value;
        const unsaved = draft.value;
        saving.value = true;
        error.value = null;
        try {
            const response = await api.updateChatConfig(target, body);
            if (chatId.value !== target) return;
            original.value = response.config;
            // A partial save keeps the user's other unsaved edits.
            draft.value = fields
                ? { ...unsaved, ...pick(toDraft(response.config), fields) }
                : toDraft(response.config);
            toast({ title: "Settings saved", variant: "default" });
        } catch (err) {
            // A 409 (embedder locked after ingestion) is the only expected
            // conflict; surface its detail.
            error.value = detail(err);
        } finally {
            saving.value = false;
        }
    }

    function saveIngestion(): Promise<void> {
        return save(INGESTION_FIELDS);
    }

    // Settings belong to a chat, so the sheet only opens for an active one.
    function open(): void {
        if (!app.activeChatId) return;
        isOpen.value = true;
        ensureLoaded();
    }

    // Closing with unsaved edits asks first; discarding resets the draft.
    function close(): void {
        if (!hasChanges.value) {
            isOpen.value = false;
            return;
        }
        app.requestConfirm({
            title: "Discard unsaved settings?",
            description:
                "Your changes to this chat's settings haven't been saved.",
            destructive: true,
            onConfirm: () => {
                reset();
                isOpen.value = false;
            },
        });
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
        hasIngestionChanges,
        validationErrors,
        load,
        clear,
        ensureLoaded,
        reset,
        save,
        saveIngestion,
        open,
        close,
    };
});
