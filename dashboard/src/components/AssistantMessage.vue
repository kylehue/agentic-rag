<script setup lang="ts">
import { computed } from "vue";
import { CircleAlert, RotateCcw } from "@lucide/vue";
import { useAppStore, type AssistantTurn } from "@/store/app";
import { citationCount } from "@/lib/citations";
import MarkdownBody from "./MarkdownBody.vue";
import ToolSteps from "./ToolSteps.vue";
import SourcesBlock from "./SourcesBlock.vue";

const props = defineProps<{
    turn: AssistantTurn;
}>();

const store = useAppStore();

// Only the latest answer can be retried (it re-asks the question before it).
const isLast = computed(
    () => store.messages[store.messages.length - 1]?.id === props.turn.id,
);

// A single-citation answer shows no inline badge; the sources footer is
// enough. (While streaming, the count is the unique markers seen so far,
// so a badge can appear and then vanish when the answer settles on one.)
const hideCitations = computed(
    () => citationCount(props.turn.answer, props.turn.chunkRefs) === 1,
);

function citationClick(number: number): void {
    void store.openCitation(props.turn, number);
}
</script>

<template>
    <div class="animate-rise w-full" data-testid="assistant-message">
        <div class="rounded-lg border bg-card p-4 shadow-sm">
            <ToolSteps :steps="turn.toolSteps" :streaming="turn.streaming" />
            <div
                v-if="turn.failed"
                class="mb-3 flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-2 text-sm text-destructive"
                data-testid="assistant-error"
            >
                <CircleAlert class="mt-0.5 h-4 w-4 shrink-0" />
                <span class="flex-1">{{
                    turn.error ?? "This run failed."
                }}</span>
                <button
                    v-if="isLast && !store.streaming"
                    type="button"
                    class="inline-flex shrink-0 items-center gap-1 underline underline-offset-2"
                    data-testid="assistant-retry"
                    @click="store.retryLast()"
                >
                    <RotateCcw class="h-3.5 w-3.5" />
                    Retry
                </button>
            </div>
            <p
                v-else-if="turn.stopped"
                class="mb-2 text-xs text-muted-foreground"
                data-testid="assistant-stopped"
            >
                Stopped.
                <button
                    v-if="isLast && !store.streaming"
                    type="button"
                    class="underline underline-offset-2"
                    @click="store.retryLast()"
                >
                    Ask again
                </button>
            </p>

            <div
                v-if="turn.streaming && !turn.answer"
                class="flex items-center gap-1 text-sm text-muted-foreground"
            >
                <span data-testid="thinking">Thinking</span>
                <span class="caret" aria-hidden="true" />
            </div>
            <MarkdownBody
                v-else-if="turn.answer !== null"
                :content="turn.answer"
                :streaming="turn.streaming"
                :hide-citations="hideCitations"
                @citation="citationClick"
            />

            <SourcesBlock :turn="turn" />
        </div>
    </div>
</template>
