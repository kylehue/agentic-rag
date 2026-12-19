import js from "@eslint/js";
import prettier from "eslint-config-prettier";
import { defineConfig } from "eslint/config";
import pluginVue from "eslint-plugin-vue";
import globals from "globals";
import tseslint from "typescript-eslint";

export default defineConfig(
    {
        ignores: [
            "dist/",
            "test-results/",
            "playwright-report/",
            "example_docs/",
        ],
    },
    js.configs.recommended,
    tseslint.configs.recommended,
    pluginVue.configs["flat/recommended"],
    {
        files: ["**/*.vue"],
        languageOptions: { parserOptions: { parser: tseslint.parser } },
    },
    {
        languageOptions: { globals: globals.browser },
        rules: {
            // The ui/ components mirror the HTML elements they wrap (button,
            // input, label), and renaming the rest would be churn.
            "vue/multi-word-component-names": "off",
            "@typescript-eslint/no-unused-vars": [
                "error",
                {
                    argsIgnorePattern: "^_",
                    varsIgnorePattern: "^_",
                    caughtErrorsIgnorePattern: "^_",
                },
            ],
        },
    },
    {
        // markdown-it runs with html: false (src/lib/markdown.ts), so answer
        // text can't inject markup into the rendered HTML.
        files: ["src/components/MarkdownBody.vue"],
        rules: { "vue/no-v-html": "off" },
    },
    {
        files: ["*.config.{js,ts}", "e2e/**"],
        languageOptions: { globals: globals.node },
    },
    // Formatting is Prettier's job; this turns off the rules that overlap it.
    prettier,
);
