<script setup lang="ts">
import { FolderOpen, Menu, Moon, Settings, Sun } from "@lucide/vue";
import { computed, nextTick, ref } from "vue";
import { useConfigStore } from "@/store/config";
import { useAppStore } from "@/store/app";
import { chatLabel } from "@/lib/format";
import Badge from "./ui/badge.vue";
import Button from "./ui/button.vue";

const store = useAppStore();
const config = useConfigStore();

const title = computed(() => {
    if (!store.activeChatId) return "New chat";
    return chatLabel(store.activeChat ?? { chat_id: store.activeChatId });
});

// Click the title to rename the chat; Enter saves, Escape cancels.
const editing = ref(false);
const draftTitle = ref("");
const renameError = ref("");
const inputRef = ref<HTMLInputElement | null>(null);

async function startRename(): Promise<void> {
    if (!store.activeChatId) return;
    draftTitle.value = title.value;
    renameError.value = "";
    editing.value = true;
    await nextTick();
    inputRef.value?.select();
}

async function saveRename(): Promise<void> {
    if (!editing.value || !store.activeChatId) return;
    const next = draftTitle.value.trim();
    if (!next || next === title.value) {
        editing.value = false;
        return;
    }
    const error = await store.renameChat(store.activeChatId, next);
    if (error) renameError.value = error;
    else editing.value = false;
}
const subtitle = computed(() =>
    store.durableFileCount > 0
        ? `${store.durableFileCount} source${store.durableFileCount === 1 ? "" : "s"}`
        : "No sources yet",
);
</script>

<template>
    <header class="flex items-center gap-2 border-b px-3 py-2.5 md:px-4">
        <Button
            variant="ghost"
            size="icon"
            class="md:hidden"
            aria-label="Open menu"
            data-testid="menu-toggle"
            @click="store.mobileMenuOpen = true"
        >
            <Menu class="h-4 w-4" />
        </Button>
        <div class="min-w-0 flex-1">
            <input
                v-if="editing"
                ref="inputRef"
                v-model="draftTitle"
                maxlength="200"
                aria-label="Chat name"
                class="w-full rounded-sm bg-transparent text-sm font-semibold outline-none ring-1 ring-ring"
                data-testid="chat-title-input"
                @keydown.enter.prevent="saveRename"
                @keydown.escape.prevent="editing = false"
                @blur="saveRename"
            />
            <h1
                v-else
                class="truncate text-sm font-semibold"
                data-testid="chat-title"
            >
                <button
                    v-if="store.activeChatId"
                    type="button"
                    class="max-w-full truncate rounded-sm text-left hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    title="Rename this chat"
                    @click="startRename"
                >
                    {{ title }}
                </button>
                <template v-else>{{ title }}</template>
            </h1>
            <p v-if="renameError" class="truncate text-xs text-destructive">
                {{ renameError }}
            </p>
            <p
                class="truncate text-xs text-muted-foreground"
                data-testid="chat-subtitle"
            >
                {{ subtitle }}
            </p>
        </div>
        <Button
            variant="ghost"
            size="icon"
            class="h-8 w-8 text-muted-foreground hover:text-foreground"
            :aria-label="
                store.isDark ? 'Switch to light theme' : 'Switch to dark theme'
            "
            data-testid="theme-toggle"
            @click="store.toggleTheme()"
        >
            <Sun v-if="store.isDark" class="h-4 w-4" />
            <Moon v-else class="h-4 w-4" />
        </Button>
        <Button
            variant="ghost"
            size="icon"
            class="h-8 w-8 text-muted-foreground hover:text-foreground"
            aria-label="Settings"
            :title="
                store.activeChatId
                    ? 'Settings'
                    : 'Settings belong to a chat: ask a question or add a file first'
            "
            :disabled="!store.activeChatId"
            data-testid="open-settings"
            @click="config.open()"
        >
            <Settings class="h-4 w-4" />
        </Button>
        <Button
            variant="outline"
            size="sm"
            class="relative gap-2"
            :aria-expanded="store.sourcesOpen ? 'true' : 'false'"
            data-testid="open-sources"
            @click="store.setSourcesOpen(!store.sourcesOpen)"
        >
            <FolderOpen class="h-4 w-4" />
            <span class="hidden sm:inline">Sources</span>
            <Badge
                v-if="store.totalFileCount > 0"
                class="absolute -right-2 -top-2 h-5 min-w-5 px-1 text-[10px]"
                data-testid="sources-count"
            >
                {{ store.totalFileCount }}
            </Badge>
        </Button>
    </header>
</template>
