<script setup lang="ts">
import { Trash2 } from "@lucide/vue";
import { computed } from "vue";
import type { ChatInfo } from "@/api/types";
import { relativeDate, shortId } from "@/lib/format";
import Button from "./ui/button.vue";

const props = defineProps<{
    chat: ChatInfo;
    active: boolean;
}>();

const emit = defineEmits<{
    select: [];
    delete: [];
}>();

const label = computed(() => `Chat ${shortId(props.chat.chat_id)}`);
const date = computed(() => relativeDate(props.chat.created_at));
</script>

<template>
    <!-- Two sibling buttons, not a button inside a button: the row selects,
         the trash icon deletes, and keys on one never reach the other. -->
    <div
        class="group relative flex w-full items-center rounded-md text-sm transition-colors hover:bg-accent"
        :class="{ 'bg-accent text-accent-foreground': active }"
    >
        <button
            type="button"
            data-testid="chat-row"
            class="min-w-0 flex-1 rounded-md px-2 py-2 pr-9 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
            :aria-current="active ? 'true' : undefined"
            @click="emit('select')"
        >
            <p class="truncate font-medium">{{ label }}</p>
            <p class="truncate text-xs text-muted-foreground">
                {{ chat.sources.length }} source{{
                    chat.sources.length === 1 ? "" : "s"
                }}
                · {{ date }}
            </p>
        </button>
        <Button
            data-testid="chat-delete"
            variant="ghost"
            size="icon"
            class="absolute right-1 h-7 w-7 opacity-0 text-muted-foreground transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 focus-visible:opacity-100 hover:text-destructive"
            :aria-label="`Delete ${label}`"
            @click="emit('delete')"
        >
            <Trash2 class="h-3.5 w-3.5" />
        </Button>
    </div>
</template>
