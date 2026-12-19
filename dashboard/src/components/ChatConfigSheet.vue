<script setup lang="ts">
import {
    Plus,
    Settings,
    Trash2,
} from "@lucide/vue";
import { computed } from "vue";
import { useAppStore } from "@/store/app";
import { useConfigStore } from "@/store/config";
import type { DraftConfig, McpDraft } from "@/lib/config";
import {
    IMAGE_EMBEDDER_MODELS,
    LLM_MODEL_SUGGESTIONS,
    RERANKER_MODELS,
    TEXT_EMBEDDER_MODELS,
    optionsFor,
} from "@/lib/models";
import Badge from "./ui/badge.vue";
import Button from "./ui/button.vue";
import Input from "./ui/input.vue";
import Label from "./ui/label.vue";
import Skeleton from "./ui/skeleton.vue";
import IngestionConfigFields from "./IngestionConfigFields.vue";
import {
    Sheet,
    SheetContent,
    SheetDescription,
    SheetHeader,
    SheetTitle,
} from "./ui/sheet";
import { Separator } from "./ui/separator";

const store = useConfigStore();
const app = useAppStore();
const draft = computed<DraftConfig | null>(() => store.draft);
// The editable draft as a non-null view. The form block only renders when
// `draft` is set (v-else-if="draft"), so `form` is safe to dereference inside
// it; this keeps the inline handlers and v-models out of the `| null` type.
const form = computed<DraftConfig>(() => store.draft as DraftConfig);

// The embedder models are locked once the chat has (or is ingesting) any
// files: the per-chat Chroma collection is homogeneous (all vectors are in
// one model's space), and mixing models would corrupt retrieval. The reranker
// only reorders results, so it can change any time.
const embeddersLocked = computed(() => app.totalFileCount > 0);

// Dropdown option lists: always include the current value, even if it is not
// in the curated set (so a model the user typed in is not lost on re-open).
const textEmbedderOptions = computed(() =>
    optionsFor(TEXT_EMBEDDER_MODELS, form.value.textEmbedderModel),
);
const imageEmbedderOptions = computed(() =>
    optionsFor(IMAGE_EMBEDDER_MODELS, form.value.imageEmbedderModel),
);
const rerankerOptions = computed(() =>
    optionsFor(RERANKER_MODELS, form.value.rerankerModel),
);

const TRANSPORTS = ["streamable_http", "sse"] as const;

// --- helpers ---

function numValue(value: number | null): string {
    return value === null ? "" : String(value);
}

function setNum(field: keyof DraftConfig, raw: string): void {
    const target = store.draft;
    if (!target) return;
    if (raw === "") {
        (target[field] as number | null) = null;
        return;
    }
    const n = Number(raw);
    (target[field] as number | null) = Number.isFinite(n) ? n : null;
}

function addServer(): void {
    store.draft?.mcpServers.push({
        name: "",
        url: "",
        transport: "streamable_http",
        headersJson: "",
    });
}

function removeServer(index: number): void {
    store.draft?.mcpServers.splice(index, 1);
}

function updateServer(index: number, patch: Partial<McpDraft>): void {
    const server = store.draft?.mcpServers[index];
    if (server) Object.assign(server, patch);
}

async function onSave(): Promise<void> {
    // Errors (e.g. a 409 embedder lock) surface inline in the sheet; the
    // store toasts on success.
    store.error = null;
    await store.save();
}
</script>

<template>
    <Sheet :open="store.isOpen" @update:open="store.close()">
        <SheetContent
            side="right"
            class="w-[440px] max-w-[92vw] data-[side=right]:inset-x-auto"
        >
            <SheetHeader
                class="flex items-center gap-2 border-b p-4"
            >
                <Settings class="h-4 w-4" />
                <SheetTitle class="text-base">Settings</SheetTitle>
                <SheetDescription class="sr-only">
                    Configure this chat's pipeline: LLM, retrieval, ingestion,
                    and MCP servers
                </SheetDescription>
                <Badge v-if="store.chatId" class="ml-auto text-xs">
                    chat {{ store.chatId.slice(0, 8) }}
                </Badge>
            </SheetHeader>

            <div
                class="scrollbar-thin min-h-0 flex-1 space-y-5 overflow-y-auto p-4"
                data-testid="config-body"
            >
                <p
                    v-if="store.error"
                    class="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive"
                    data-testid="config-error"
                >
                    {{ store.error }}
                </p>

                <template v-if="store.loading">
                    <Skeleton class="h-24 w-full" />
                    <Skeleton class="h-24 w-full" />
                </template>

                <template v-else-if="draft">
                    <!-- LLM -->
                    <section class="space-y-3">
                        <h3 class="text-xs font-medium text-muted-foreground">
                            LLM
                        </h3>
                        <div class="space-y-1.5">
                            <Label for="cfg-llm-model">Model</Label>
                            <Input
                                id="cfg-llm-model"
                                list="cfg-llm-model-list"
                                data-testid="cfg-llm-model"
                                :model-value="form.llm.model"
                                placeholder="e.g. gpt-4o"
                                @update:model-value="
                                    (v) =>
                                        (form.llm.model = (v as string).trim())
                                "
                            />
                            <datalist id="cfg-llm-model-list">
                                <option
                                    v-for="m in LLM_MODEL_SUGGESTIONS"
                                    :key="m"
                                    :value="m"
                                />
                            </datalist>
                            <p class="text-[11px] text-muted-foreground">
                                Any model on the OpenAI-compatible endpoint
                                (base URL + key below).
                            </p>
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-llm-base">Base URL</Label>
                            <Input
                                id="cfg-llm-base"
                                data-testid="cfg-llm-base"
                                :model-value="form.llm.base_url"
                                placeholder="https://.../v1"
                                @update:model-value="
                                    (v) =>
                                        (form.llm.base_url = (v as string).trim())
                                "
                            />
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-llm-key">API key</Label>
                            <Input
                                id="cfg-llm-key"
                                type="password"
                                data-testid="cfg-llm-key"
                                :model-value="form.llm.api_key"
                                :placeholder="
                                    store.original?.llm.api_key
                                        ? '****'
                                        : 'Using the server key'
                                "
                                @update:model-value="
                                    (v) =>
                                        (form.llm.api_key = (v as string))
                                "
                            />
                            <p class="text-[11px] text-muted-foreground">
                                Leave the masked value to keep the current key.
                                Changing the base URL clears the key: enter one
                                for the new endpoint.
                            </p>
                        </div>
                    </section>

                    <Separator />

                    <!-- Retrieval -->
                    <section class="space-y-3">
                        <h3 class="text-xs font-medium text-muted-foreground">
                            Retrieval
                        </h3>
                        <div class="space-y-1.5">
                            <Label for="cfg-topk">Top K (returned chunks)</Label>
                            <Input
                                id="cfg-topk"
                                type="number"
                                min="1"
                                data-testid="cfg-topk"
                                :model-value="numValue(form.retrievalTopK)"
                                @update:model-value="
                                    (v) =>
                                        setNum(
                                            'retrievalTopK',
                                            v as string,
                                        )
                                "
                            />
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-pool">Candidate pool size</Label>
                            <Input
                                id="cfg-pool"
                                type="number"
                                min="1"
                                data-testid="cfg-pool"
                                :model-value="numValue(form.candidatePoolSize)"
                                @update:model-value="
                                    (v) =>
                                        setNum(
                                            'candidatePoolSize',
                                            v as string,
                                        )
                                "
                            />
                        </div>
                    </section>

                    <Separator />

                    <!-- Ingestion -->
                    <section class="space-y-3">
                        <h3 class="text-xs font-medium text-muted-foreground">
                            Ingestion
                        </h3>
                        <IngestionConfigFields
                            :strategy="form.textPartitionStrategy"
                            :use-api="form.unstructuredUseApi"
                            :api-key="form.unstructuredApiKey"
                            @update:strategy="
                                (v) =>
                                    (form.textPartitionStrategy = v)
                            "
                            @update:use-api="
                                (v) =>
                                    (form.unstructuredUseApi = v)
                            "
                            @update:api-key="
                                (v) =>
                                    (form.unstructuredApiKey = v)
                            "
                        />
                    </section>

                    <Separator />

                    <!-- Agent & images -->
                    <section class="space-y-3">
                        <h3 class="text-xs font-medium text-muted-foreground">
                            Agent
                        </h3>
                        <div class="space-y-1.5">
                            <Label for="cfg-rounds">Max tool rounds</Label>
                            <Input
                                id="cfg-rounds"
                                type="number"
                                min="1"
                                data-testid="cfg-rounds"
                                :model-value="numValue(form.agentMaxToolRounds)"
                                @update:model-value="
                                    (v) =>
                                        setNum('agentMaxToolRounds', v as string)
                                "
                            />
                        </div>
                        <label
                            class="flex items-center gap-2 text-sm"
                            data-testid="cfg-img-desc-row"
                        >
                            <input
                                v-model="form.imageUseLlmDescription"
                                type="checkbox"
                                data-testid="cfg-img-desc"
                                class="h-4 w-4 rounded border-input accent-primary"
                            />
                            Generate image descriptions with the LLM
                        </label>
                    </section>

                    <Separator />

                    <!-- Models -->
                    <section class="space-y-3">
                        <h3 class="text-xs font-medium text-muted-foreground">
                            Embeddings &amp; reranker
                        </h3>
                        <p
                            v-if="embeddersLocked"
                            class="rounded-md border border-amber-400/40 bg-amber-400/10 p-2.5 text-[11px] leading-snug text-amber-700 dark:text-amber-300"
                            data-testid="cfg-embedders-locked"
                        >
                            This chat already has files, so the embedder models
                            are locked. The vectors are all in one model's
                            space; switching would corrupt retrieval. Delete the
                            files (or this chat) to change them.
                        </p>
                        <div class="space-y-1.5">
                            <Label for="cfg-text-emb">
                                Text embedder model
                            </Label>
                            <select
                                id="cfg-text-emb"
                                v-model="form.textEmbedderModel"
                                data-testid="cfg-text-emb"
                                :disabled="embeddersLocked"
                                class="h-9 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
                            >
                                <option
                                    v-for="m in textEmbedderOptions"
                                    :key="m"
                                    :value="m"
                                >
                                    {{ m }}
                                </option>
                            </select>
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-image-emb">
                                Image embedder model
                            </Label>
                            <select
                                id="cfg-image-emb"
                                v-model="form.imageEmbedderModel"
                                data-testid="cfg-image-emb"
                                :disabled="embeddersLocked"
                                class="h-9 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
                            >
                                <option
                                    v-for="m in imageEmbedderOptions"
                                    :key="m"
                                    :value="m"
                                >
                                    {{ m }}
                                </option>
                            </select>
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-reranker">
                                Reranker model
                            </Label>
                            <select
                                id="cfg-reranker"
                                v-model="form.rerankerModel"
                                data-testid="cfg-reranker"
                                class="h-9 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
                            >
                                <option
                                    v-for="m in rerankerOptions"
                                    :key="m"
                                    :value="m"
                                >
                                    {{ m }}
                                </option>
                            </select>
                        </div>
                        <div class="space-y-1.5">
                            <Label for="cfg-batch">Embedding batch size</Label>
                            <Input
                                id="cfg-batch"
                                type="number"
                                min="1"
                                data-testid="cfg-batch"
                                :model-value="
                                    numValue(form.embeddingBatchSize)
                                "
                                @update:model-value="
                                    (v) =>
                                        setNum(
                                            'embeddingBatchSize',
                                            v as string,
                                        )
                                "
                            />
                        </div>
                        <p class="text-[11px] text-muted-foreground">
                            Embedder models are locked once this chat has
                            ingested files (its collection is homogeneous).
                        </p>
                    </section>

                    <Separator />

                    <!-- MCP servers -->
                    <section class="space-y-3">
                        <div
                            class="flex items-center justify-between"
                        >
                            <h3
                                class="text-xs font-medium text-muted-foreground"
                            >
                                MCP servers
                            </h3>
                            <Button
                                variant="ghost"
                                size="sm"
                                class="h-7 gap-1 px-2 text-xs"
                                data-testid="cfg-add-server"
                                @click="addServer"
                            >
                                <Plus class="h-3.5 w-3.5" />
                                Add
                            </Button>
                        </div>
                        <p
                            v-if="form.mcpServers.length === 0"
                            class="rounded-md border border-dashed p-3 text-center text-xs text-muted-foreground"
                        >
                            No MCP servers.
                        </p>
                        <div
                            v-for="(server, index) in form.mcpServers"
                            :key="index"
                            class="space-y-2 rounded-md border p-3"
                            data-testid="cfg-server"
                        >
                            <div class="flex items-end gap-2">
                                <div class="flex-1 space-y-1">
                                    <Label :for="`cfg-server-name-${index}`">
                                        Name
                                    </Label>
                                    <Input
                                        :id="`cfg-server-name-${index}`"
                                        data-testid="cfg-server-name"
                                        :model-value="server.name"
                                        placeholder="name"
                                        @update:model-value="
                                            (v) =>
                                                updateServer(index, {
                                                    name: (v as string).trim(),
                                                })
                                        "
                                    />
                                </div>
                                <Button
                                    variant="ghost"
                                    size="icon"
                                    class="h-8 w-8 text-muted-foreground"
                                    data-testid="cfg-server-remove"
                                    aria-label="Remove server"
                                    @click="removeServer(index)"
                                >
                                    <Trash2 class="h-4 w-4" />
                                </Button>
                            </div>
                            <Label :for="`cfg-server-url-${index}`">URL</Label>
                            <Input
                                :id="`cfg-server-url-${index}`"
                                data-testid="cfg-server-url"
                                :model-value="server.url"
                                placeholder="https://.../sse"
                                @update:model-value="
                                    (v) =>
                                        updateServer(index, {
                                            url: (v as string).trim(),
                                        })
                                "
                            />
                            <select
                                v-model="server.transport"
                                :aria-label="`Transport for ${server.name || 'this server'}`"
                                data-testid="cfg-server-transport"
                                class="h-9 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                            >
                                <option
                                    v-for="t in TRANSPORTS"
                                    :key="t"
                                    :value="t"
                                >
                                    {{ t }}
                                </option>
                            </select>
                            <div class="space-y-1">
                                <Label :for="`cfg-server-headers-${index}`">
                                    Headers (JSON)
                                </Label>
                                <textarea
                                    :id="`cfg-server-headers-${index}`"
                                    v-model="server.headersJson"
                                    data-testid="cfg-server-headers"
                                    rows="2"
                                    class="w-full rounded-md border border-input bg-background px-3 py-1 text-xs font-mono focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                                />
                            </div>
                        </div>
                    </section>
                </template>
            </div>

            <ul
                v-if="store.hasChanges && store.validationErrors.length > 0"
                class="space-y-1 border-t px-4 pt-3 text-xs text-destructive"
                data-testid="cfg-validation"
            >
                <li v-for="message in store.validationErrors" :key="message">
                    {{ message }}
                </li>
            </ul>
            <div
                class="flex items-center justify-end gap-2 border-t p-4"
            >
                <Button
                    variant="outline"
                    size="sm"
                    :disabled="!store.hasChanges || store.loading"
                    data-testid="cfg-reset"
                    @click="store.reset()"
                >
                    Reset
                </Button>
                <Button
                    size="sm"
                    :disabled="
                        !store.hasChanges ||
                        store.validationErrors.length > 0 ||
                        store.loading ||
                        store.saving
                    "
                    data-testid="cfg-save"
                    @click="onSave"
                >
                    {{ store.saving ? "Saving…" : "Save" }}
                </Button>
            </div>
        </SheetContent>
    </Sheet>
</template>
