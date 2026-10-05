<script setup lang="ts">
import { FolderOpen, Settings2 } from "@lucide/vue";
import { computed, onMounted, watch } from "vue";
import { useAppStore } from "@/store/app";
import { useConfigStore } from "@/store/config";
import IngestionConfigFields from "./IngestionConfigFields.vue";
import Badge from "./ui/badge.vue";
import Button from "./ui/button.vue";
import FileRow from "./FileRow.vue";
import IngestRow from "./IngestRow.vue";
import Skeleton from "./ui/skeleton.vue";
import UploadZone from "./UploadZone.vue";

const store = useAppStore();
const config = useConfigStore();

// Transient ingest rows, in upload order (object key order).
const ingestRows = computed(() => Object.values(store.ingests));

// The ingestion settings are shown inline here (not just in Settings). They
// drive the shared config store; loading is keyed to the active chat so
// switching chats refreshes the values. `form` is the non-null view used by
// the form bindings (the block only renders when `config.draft` is set).
const form = computed(() => config.draft as NonNullable<typeof config.draft>);

function ensureConfigForChat(): void {
    // Refresh the ingestion config for the active chat when it changes. No
    // minting: opening the sources panel must not create a chat as a side
    // effect (it would race an upload that mints its own chat, leaving an
    // orphan). The block simply reflects the current chat and is hidden when
    // there is none (e.g. before the first upload).
    config.ensureLoaded(false);
}

onMounted(ensureConfigForChat);
watch(
    () => store.activeChatId,
    ensureConfigForChat,
);

async function onIngestSave(): Promise<void> {
    await config.save();
}
</script>

<template>
    <div class="flex h-full min-h-0 flex-col" data-testid="sources-panel">
        <div class="flex items-center gap-2 border-b p-4">
            <FolderOpen class="h-4 w-4" />
            <h2 class="text-sm font-semibold">Sources</h2>
            <Badge class="ml-auto" data-testid="sources-total">
                {{ store.totalFileCount }}
            </Badge>
        </div>

        <div
            class="scrollbar-thin min-h-0 flex-1 space-y-4 overflow-y-auto p-4"
        >
            <UploadZone />

            <!-- Ingestion settings (also in Settings) -->
            <section class="space-y-3">
                <div class="flex items-center gap-2">
                    <Settings2 class="h-4 w-4" />
                    <h3 class="text-xs font-medium text-muted-foreground">
                        Ingestion
                    </h3>
                </div>
                <Skeleton v-if="config.loading" class="h-20 w-full" />
                <template v-else-if="config.draft">
                    <IngestionConfigFields
                        :strategy="form.textPartitionStrategy"
                        :use-api="form.unstructuredUseApi"
                        :api-key="form.unstructuredApiKey"
                        @update:strategy="
                            (v) => (form.textPartitionStrategy = v)
                        "
                        @update:use-api="(v) => (form.unstructuredUseApi = v)"
                        @update:api-key="(v) => (form.unstructuredApiKey = v)"
                    />
                    <div class="flex items-center justify-between gap-2">
                        <p class="text-[11px] text-muted-foreground">
                            Applies to future files.
                        </p>
                        <Button
                            size="sm"
                            data-testid="cfg-ingest-save"
                            :disabled="!config.hasChanges || config.saving"
                            @click="onIngestSave"
                        >
                            {{ config.saving ? "Saving…" : "Save" }}
                        </Button>
                    </div>
                    <p
                        v-if="config.error"
                        class="rounded-md border border-destructive/40 bg-destructive/10 p-2 text-[11px] text-destructive"
                        data-testid="config-error"
                    >
                        {{ config.error }}
                    </p>
                </template>
            </section>

            <section v-if="ingestRows.length > 0" class="space-y-2">
                <h3 class="text-xs font-medium text-muted-foreground">
                    Ingesting
                </h3>
                <IngestRow
                    v-for="row in ingestRows"
                    :key="row.filename"
                    :row="row"
                />
            </section>

            <section class="space-y-2">
                <h3 class="text-xs font-medium text-muted-foreground">Files</h3>
                <Skeleton v-if="store.filesLoading" class="h-12 w-full" />
                <p
                    v-else-if="
                        store.activeChatFiles.length === 0 &&
                        ingestRows.length === 0
                    "
                    class="rounded-md border border-dashed p-4 text-center text-xs text-muted-foreground"
                >
                    No files yet.
                </p>
                <FileRow
                    v-else
                    v-for="file in store.activeChatFiles"
                    :key="file.source_id"
                    :file="file"
                />
            </section>
        </div>
    </div>
</template>
