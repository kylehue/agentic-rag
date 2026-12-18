// The set of models the fastembed (text embedder / image embedder / reranker)
// backends can load. These are the options offered in the settings dropdowns.
// The LLM is a separate, free-form OpenAI-compatible model name, so it is not
// a fixed set here; LLM_MODEL_SUGGESTIONS is just a convenience list for the
// model input's datalist.
//
// Options were captured from fastembed 0.8.0's
// `TextEmbedding.list_supported_models()` / `ImageEmbedding...` /
// `TextCrossEncoder.list_supported_models()`. Keep the value exactly as the
// model id - the backend loads it by that name.

export const TEXT_EMBEDDER_MODELS: string[] = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-small-en",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-base-en",
    "BAAI/bge-large-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "snowflake/snowflake-arctic-embed-xs",
    "snowflake/snowflake-arctic-embed-s",
    "snowflake/snowflake-arctic-embed-m",
    "nomic-ai/nomic-embed-text-v1.5",
    "jinaai/jina-embeddings-v2-base-en",
    "jinaai/jina-embeddings-v2-base-code",
    "thenlper/gte-base",
    "mixedbread-ai/mxbai-embed-large-v1",
    "intfloat/multilingual-e5-large",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
];

// Image models the pipeline accepts: CLIP vision models whose text encoder
// the server pairs with them, so text questions can find images. (fastembed
// has other image models, but no text side for them.)
export const IMAGE_EMBEDDER_MODELS: string[] = ["Qdrant/clip-ViT-B-32-vision"];

// Cross-encoder reranker models (TextCrossEncoder).
export const RERANKER_MODELS: string[] = [
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "Xenova/ms-marco-MiniLM-L-12-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "jinaai/jina-reranker-v1-turbo-en",
    "BAAI/bge-reranker-base",
    "jinaai/jina-reranker-v2-base-multilingual",
];

// Convenience suggestions for the LLM model input (the LLM model name is
// free-form - any model on the configured OpenAI-compatible endpoint - so this
// is only a datalist, not a restriction).
export const LLM_MODEL_SUGGESTIONS: string[] = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4-turbo",
    "o1-mini",
    "o3-mini",
    "o4-mini",
];

// Build a `<select>` option list that always includes the current value, even
// if it is not in the curated set (so we never drop the active model).
export function optionsFor(
    curated: string[],
    current: string,
): string[] {
    if (current && !curated.includes(current)) return [current, ...curated];
    return [...curated];
}

// The text partition strategies the ingestion pipeline supports, in display
// order, with a short explanation of when to use each.
export const PARTITION_STRATEGIES: { value: string; blurb: string }[] = [
    {
        value: "fast",
        blurb:
            "Fastest and cheapest. Layout heuristics without full document analysis. Good for clean text, Markdown, and simple PDFs.",
    },
    {
        value: "hi_res",
        blurb:
            "Uses layout detection (hi_res pipeline) for the most accurate extraction. Slower, and needs the local PDF dependencies (poppler, tesseract, libreoffice). Best for complex or scanned layouts and tables.",
    },
    {
        value: "ocr_only",
        blurb:
            "Runs OCR only. Best for image-only / scanned PDFs where the text is not selectable. Slowest of the three.",
    },
];

export function strategyBlurb(value: string): string {
    return PARTITION_STRATEGIES.find((s) => s.value === value)?.blurb ?? "";
}
