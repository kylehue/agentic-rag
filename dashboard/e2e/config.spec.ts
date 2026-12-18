import { expect, test } from "@playwright/test";
import { randomUUID } from "node:crypto";

// The settings UI: view a chat's pipeline config, edit it, and persist the
// change. Unlike the journey tests, it does not ask questions, so it stays
// fast and deterministic.
//
// Also covers the new UX: the model dropdowns (text embedder / image
// embedder / reranker), the per-strategy explanations, the embedder lock
// (once files exist), and the ingestion config surfaced in the sources panel.

// A tiny text file ingested as a buffer (fast: the text plugin is local, no
// LLM workbook analysis, no PDF OCR). Used to make the chat "have files" so
// the embedder lock is exercised.
const SMALL_TEXT = {
    name: "note.txt",
    mimeType: "text/plain",
    buffer: Buffer.from(
        "# Note\n\nThis is a small text document used to seed a chat.\n",
    ),
};

async function signUp(page: import("@playwright/test").Page): Promise<void> {
    const username = `cfg_${randomUUID().slice(0, 8)}`;
    await page.goto("/");
    await page.getByTestId("auth-toggle").click();
    await page.getByLabel("Username").fill(username);
    await page.getByLabel("Password").fill("e2e-pass-1");
    await page.getByTestId("auth-submit").click();
    await expect(page.getByTestId("sidebar")).toBeVisible();
}

// Settings belong to a chat, so the gear is disabled on the "New chat"
// screen. Create a chat through the API (same session cookie) and open it.
const API_BASE = process.env.VITE_RAG_BASE_URL ?? "http://localhost:8000";

async function openNewChat(page: import("@playwright/test").Page): Promise<void> {
    await expect(page.getByTestId("open-settings")).toBeDisabled();
    const response = await page.request.post(`${API_BASE}/chats`);
    expect(response.ok()).toBe(true);
    await page.reload();
    await page.getByTestId("chat-row").first().click();
    await expect(page.getByTestId("open-settings")).toBeEnabled();
}

test("view, edit, and save the chat config (round trip)", async ({ page }) => {
    await signUp(page);
    await openNewChat(page);

    // Open the settings sheet from the chat header gear.
    await page.getByTestId("open-settings").click();
    await expect(page.getByTestId("config-body")).toBeVisible();

    // The form reflects the server's effective config (defaults for a fresh
    // chat): the retrieval top_k is the server default (10).
    await expect(page.getByTestId("cfg-topk")).toHaveValue("10", {
        timeout: 60_000,
    });

    // Change the top_k; the Save button enables only once there is a diff.
    await expect(page.getByTestId("cfg-save")).toBeDisabled();
    await page.getByTestId("cfg-topk").fill("7");
    await expect(page.getByTestId("cfg-save")).toBeEnabled();

    // Save. The server applies the change, rebuilds the profile, persists it,
    // and returns the updated (masked) config; the UI toasts on success.
    await page.getByTestId("cfg-save").click();
    await expect(page.getByText("Settings saved", { exact: true })).toBeVisible(
        { timeout: 60_000 },
    );

    // Close and reopen: the persisted change is read back from the server, so
    // the top_k is now 7 (a genuine round trip, not just local state).
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("config-body")).toBeHidden();
    await page.getByTestId("open-settings").click();
    await expect(page.getByTestId("config-body")).toBeVisible();
    await expect(page.getByTestId("cfg-topk")).toHaveValue("7", {
        timeout: 60_000,
    });
    // A reopened (already-saved) config has no pending diff.
    await expect(page.getByTestId("cfg-save")).toBeDisabled();
});

test("model fields render as dropdowns, and the strategy shows an explanation", async ({
    page,
}) => {
    await signUp(page);
    await openNewChat(page);

    await page.getByTestId("open-settings").click();
    await expect(page.getByTestId("config-body")).toBeVisible();

    // The text embedder / image embedder / reranker are <select> dropdowns.
    for (const id of ["cfg-text-emb", "cfg-image-emb", "cfg-reranker"]) {
        await expect(page.getByTestId(id)).toBeVisible();
        expect(
            await page.getByTestId(id).evaluate((el) => el.tagName),
        ).toBe("SELECT");
        // Each dropdown has options (the curated list).
        const count = await page
            .getByTestId(id)
            .evaluate((el) => (el as HTMLSelectElement).options.length);
        expect(count).toBeGreaterThan(0);
    }

    // The LLM model is a free-form input (any model on the endpoint), with a
    // datalist of common suggestions.
    const llmInput = page.getByTestId("cfg-llm-model");
    expect(await llmInput.evaluate((el) => el.tagName)).toBe("INPUT");
    expect(
        await llmInput.evaluate(
            (el) => (el as HTMLInputElement).getAttribute("list"),
        ),
    ).toBe("cfg-llm-model-list");

    // The partition strategy shows a per-strategy explanation.
    const strategy = page.getByTestId("cfg-strategy");
    const desc = page.getByTestId("cfg-strategy-desc");
    await expect(desc).toBeVisible();
    const fastText = await desc.textContent();
    expect(fastText).toMatch(/fast/i);

    // Switching the strategy swaps the explanation.
    await strategy.selectOption("hi_res");
    await expect(desc).toContainText(/layout/i);
});

test("embedder dropdowns lock once files exist (409 on change)", async ({
    page,
}) => {
    await signUp(page);

    // Ingest a small text file (fast: the text plugin is local, no LLM
    // workbook analysis) so the chat has files and the embedder lock applies.
    await page.getByTestId("open-sources").click();
    await page
        .getByTestId("upload-input")
        .setInputFiles({
            name: SMALL_TEXT.name,
            mimeType: SMALL_TEXT.mimeType,
            buffer: SMALL_TEXT.buffer,
        });
    await expect(
        page.getByTestId("file-row").filter({ hasText: "note.txt" }),
    ).toBeVisible({ timeout: 120_000 });
    await page.keyboard.press("Escape");

    // Open settings: the embedder lock note is visible, and the embedder
    // dropdowns are disabled. The reranker only reorders results, so it
    // stays editable.
    await page.getByTestId("open-settings").click();
    await expect(page.getByTestId("config-body")).toBeVisible();
    await expect(
        page.getByTestId("cfg-embedders-locked"),
    ).toBeVisible();
    for (const id of ["cfg-text-emb", "cfg-image-emb"]) {
        expect(
            await page.getByTestId(id).evaluate(
                (el) => (el as HTMLSelectElement).disabled,
            ),
        ).toBe(true);
    }
    expect(
        await page.getByTestId("cfg-reranker").evaluate(
            (el) => (el as HTMLSelectElement).disabled,
        ),
    ).toBe(false);

    // The ingestion strategy is still editable (it's a future-ingest setting),
    // but changing it does not trigger the embedder 409.
    await page.getByTestId("cfg-strategy").selectOption("hi_res");
    await expect(page.getByTestId("cfg-save")).toBeEnabled();
    await page.getByTestId("cfg-save").click();
    // Save succeeds (no 409 for a strategy change).
    await expect(page.getByText("Settings saved", { exact: true })).toBeVisible(
        { timeout: 60_000 },
    );
});

test("ingestion settings are surfaced in the sources panel", async ({ page }) => {
    await signUp(page);

    // Establish a chat by uploading a tiny text file (mints the chat and
    // ingests fast via the local text plugin). The sources panel then reflects
    // that chat's ingestion settings.
    await page.getByTestId("open-sources").click();
    await page
        .getByTestId("upload-input")
        .setInputFiles({
            name: "note.txt",
            mimeType: "text/plain",
            buffer: Buffer.from("# Note\n\nA small text document.\n"),
        });
    await expect(
        page.getByTestId("file-row").filter({ hasText: "note.txt" }),
    ).toBeVisible({ timeout: 120_000 });

    // The ingestion block renders in the panel (strategy + explanation + API
    // toggle + scoped save), sharing the settings' config store.
    await expect(
        page.getByTestId("cfg-strategy").first(),
    ).toBeVisible({ timeout: 30_000 });
    await expect(
        page.getByTestId("cfg-strategy-desc").first(),
    ).toBeVisible();
    await expect(page.getByTestId("cfg-use-api").first()).toBeVisible();

    // The scoped save button is disabled until the ingestion fields change.
    await expect(page.getByTestId("cfg-ingest-save")).toBeDisabled();
    // Change the strategy: the save enables.
    await page.getByTestId("cfg-strategy").first().selectOption("hi_res");
    await expect(page.getByTestId("cfg-ingest-save")).toBeEnabled();
    // Save: the "Settings saved" toast appears.
    await page.getByTestId("cfg-ingest-save").click();
    await expect(page.getByText("Settings saved", { exact: true })).toBeVisible(
        { timeout: 60_000 },
    );
});
