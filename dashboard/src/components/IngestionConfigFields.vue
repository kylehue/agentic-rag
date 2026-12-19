<script setup lang="ts">
import Label from "./ui/label.vue";
import Input from "./ui/input.vue";
import { PARTITION_STRATEGIES, strategyBlurb } from "@/lib/models";

// The ingestion configuration fields, shared by the settings sheet and the
// sources panel. Self-contained: it receives the three values it edits and
// emits a change event for each one (no DraftConfig import, so it stays
// decoupled from the settings store's type).
withDefaults(
    defineProps<{
        strategy: string;
        useApi: boolean;
        apiKey: string;
        /** When set, the API-key field is disabled (read-only preview). */
        locked?: boolean;
    }>(),
    { locked: false },
);

const emit = defineEmits<{
    "update:strategy": [value: string];
    "update:useApi": [value: boolean];
    "update:apiKey": [value: string];
}>();
</script>

<template>
    <div class="space-y-3">
        <div class="space-y-1.5">
            <Label for="ing-strategy">Text partition strategy</Label>
            <select
                id="ing-strategy"
                data-testid="cfg-strategy"
                :value="strategy"
                class="h-9 w-full rounded-md border border-input bg-background px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                @change="
                    emit(
                        'update:strategy',
                        ($event.target as HTMLSelectElement).value,
                    )
                "
            >
                <option
                    v-for="s in PARTITION_STRATEGIES"
                    :key="s.value"
                    :value="s.value"
                >
                    {{ s.value }}
                </option>
            </select>
            <p
                class="text-[11px] leading-snug text-muted-foreground"
                data-testid="cfg-strategy-desc"
            >
                {{ strategyBlurb(strategy) }}
            </p>
        </div>
        <label
            class="flex items-center gap-2 text-sm"
            data-testid="cfg-use-api-row"
        >
            <input
                type="checkbox"
                data-testid="cfg-use-api"
                :checked="useApi"
                class="h-4 w-4 rounded border-input accent-primary"
                @change="
                    emit(
                        'update:useApi',
                        ($event.target as HTMLInputElement).checked,
                    )
                "
            />
            Use the Unstructured API
        </label>
        <div v-if="useApi" class="space-y-1.5">
            <Label for="ing-api-key">Unstructured API key</Label>
            <Input
                id="ing-api-key"
                type="password"
                data-testid="cfg-api-key"
                :model-value="apiKey"
                :disabled="locked"
                placeholder="****"
                @update:model-value="emit('update:apiKey', $event)"
            />
            <p v-if="locked" class="text-[11px] text-muted-foreground">
                Read-only here; change it in Settings.
            </p>
        </div>
    </div>
</template>
