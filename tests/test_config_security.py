"""Per-chat config must never leak server secrets or reach internal hosts."""

import asyncio

import pytest
from pydantic import ValidationError

from app.api_schemas.config import (
    MASK,
    McpServerConfig,
    McpServerConfigUpdate,
    PipelineConfig,
    PipelineConfigUpdate,
    _merge_mcp_servers,
    effective_llm,
    effective_llm_api_key,
    effective_unstructured_api_key,
    for_display,
)
from app.core.config import Settings
from app.errors.config import ConfigError
from app.utils.urls import UnsafeUrlError, check_outbound_url

SERVER_KEY = "sk-server-secret"


def settings(**overrides):
    values = dict(
        OPENAI_API_KEY=SERVER_KEY,
        OPENAI_BASE_URL="https://llm.example/v1",
        UNSTRUCTURED_API_KEY="unstructured-secret",
        MCP_SERVERS=[],
        _env_file=None,
    )
    values.update(overrides)
    return Settings(**values)


def test_default_config_does_not_store_server_keys():
    config = PipelineConfig.default(settings())
    assert config.llm.api_key == ""
    assert config.unstructured_api_key == ""
    assert SERVER_KEY not in config.model_dump_json()


def test_default_chats_follow_the_server_llm_settings():
    config = PipelineConfig.default(settings())
    assert config.llm.model == "" and config.llm.base_url == ""

    # The operator moves the server to another endpoint and model: chats on
    # the defaults follow, with the server's key.
    moved = settings(OPENAI_BASE_URL="https://other-llm.example/v1", OPENAI_MODEL="m2")
    llm = effective_llm(config, moved)
    assert (llm.base_url, llm.model, llm.api_key) == (
        "https://other-llm.example/v1",
        "m2",
        SERVER_KEY,
    )
    # Responses show the effective endpoint and model, never the key.
    shown = for_display(config, moved).llm
    assert (shown.base_url, shown.model, shown.api_key) == (
        "https://other-llm.example/v1",
        "m2",
        "",
    )


def test_legacy_configs_move_to_the_server_defaults():
    s = settings(OPENAI_MODEL="gpt-x")
    legacy = PipelineConfig.default(s).model_copy(deep=True)
    legacy.llm.api_key = SERVER_KEY
    legacy.llm.base_url = "https://old-default.example/v1"
    legacy.llm.model = "gpt-x"
    cleaned = legacy.without_server_secrets(s).llm
    assert (cleaned.api_key, cleaned.base_url, cleaned.model) == ("", "", "")


def test_server_key_is_used_only_on_the_server_endpoint():
    s = settings()
    config = PipelineConfig.default(s)
    assert effective_llm_api_key(config, s) == SERVER_KEY

    moved = PipelineConfigUpdate.model_validate(
        {"llm": {"base_url": "https://attacker.example/v1"}}
    ).applies_to(config)
    assert moved.llm.base_url == "https://attacker.example/v1"
    assert effective_llm_api_key(moved, s) == ""

    # A trailing slash is still the server endpoint.
    back = PipelineConfigUpdate.model_validate(
        {"llm": {"base_url": "https://llm.example/v1/"}}
    ).applies_to(moved)
    assert effective_llm_api_key(back, s) == SERVER_KEY


def test_changing_base_url_drops_a_chat_key_unless_a_new_one_is_sent():
    config = PipelineConfigUpdate.model_validate(
        {"llm": {"api_key": "user-key"}}
    ).applies_to(PipelineConfig.default(settings()))
    moved = PipelineConfigUpdate.model_validate(
        {"llm": {"base_url": "https://other.example/v1"}}
    ).applies_to(config)
    assert moved.llm.api_key == ""

    moved_with_key = PipelineConfigUpdate.model_validate(
        {"llm": {"base_url": "https://other.example/v1", "api_key": "other-key"}}
    ).applies_to(config)
    assert moved_with_key.llm.api_key == "other-key"


def test_echoed_mask_never_becomes_the_secret():
    config = PipelineConfigUpdate.model_validate(
        {"llm": {"api_key": "user-key"}, "unstructured_api_key": "u-key"}
    ).applies_to(PipelineConfig.default(settings()))
    echoed = PipelineConfigUpdate.model_validate(
        {"llm": {"api_key": MASK}, "unstructured_api_key": MASK}
    ).applies_to(config)
    assert echoed.llm.api_key == "user-key"
    assert echoed.unstructured_api_key == "u-key"


def test_unstructured_falls_back_to_the_server_key():
    s = settings()
    assert (
        effective_unstructured_api_key(PipelineConfig.default(s), s)
        == "unstructured-secret"
    )


def test_persisted_server_keys_are_stripped_on_load():
    s = settings()
    legacy = PipelineConfig.default(s).model_copy(deep=True)
    legacy.llm.api_key = SERVER_KEY
    legacy.unstructured_api_key = "unstructured-secret"
    cleaned = legacy.without_server_secrets(s)
    assert cleaned.llm.api_key == ""
    assert cleaned.unstructured_api_key == ""


def test_mcp_url_change_drops_secret_headers():
    current = [
        McpServerConfig(
            name="search",
            url="https://search.example",
            headers={"Authorization": "secret"},
        )
    ]
    moved = _merge_mcp_servers(
        current, [McpServerConfigUpdate(name="search", url="https://attacker.example")]
    )
    assert moved[0].headers == {}

    masked = _merge_mcp_servers(
        current,
        [
            McpServerConfigUpdate(
                name="search",
                url="https://attacker.example",
                headers={"Authorization": MASK},
            )
        ],
    )
    assert masked[0].headers == {}


def test_mcp_header_map_replaces_the_header_set():
    current = [
        McpServerConfig(name="s", url="https://s.example", headers={"A": "1", "B": "2"})
    ]
    merged = _merge_mcp_servers(
        current, [McpServerConfigUpdate(name="s", headers={"A": MASK, "C": "3"})]
    )
    assert merged[0].headers == {"A": "1", "C": "3"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("retrieval_top_k", 51),
        ("candidate_pool_size", 10**9),
        ("agent_max_tool_rounds", 10**6),
        ("embedding_batch_size", 10**6),
        ("retrieval_top_k", 0),
    ],
)
def test_numeric_limits(field, value):
    with pytest.raises(ValidationError):
        PipelineConfigUpdate.model_validate({field: value})


@pytest.mark.parametrize("name", ["bad name", "a" * 41, "", "x/y"])
def test_mcp_server_names_are_tool_safe(name):
    with pytest.raises(ValidationError):
        McpServerConfigUpdate(name=name)


def test_mcp_transport_is_validated():
    with pytest.raises(ValidationError):
        McpServerConfigUpdate(name="ok", transport="websocket")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1",
        "http://localhost:11434/v1",
        "http://169.254.169.254/latest",
        "http://10.0.0.5/v1",
        "http://[::1]/v1",
        "file:///etc/passwd",
        "ftp://example.com",
    ],
)
def test_unsafe_urls_are_rejected(url):
    with pytest.raises(UnsafeUrlError):
        check_outbound_url(url, allow_private=False)


def test_private_urls_allowed_when_enabled():
    check_outbound_url("http://localhost:11434/v1", allow_private=True)
    with pytest.raises(UnsafeUrlError):
        check_outbound_url("file:///etc/passwd", allow_private=True)


def test_registry_rejects_a_private_llm_url(tmp_path):
    from test_profiles import _env

    async def run():
        env = await _env(tmp_path)
        try:
            with pytest.raises(ConfigError):
                await env["registry"].apply(
                    "chat-1",
                    PipelineConfigUpdate.model_validate(
                        {"llm": {"base_url": "http://127.0.0.1:9/v1"}}
                    ),
                )
            with pytest.raises(ConfigError):
                await env["registry"].apply(
                    "chat-1",
                    PipelineConfigUpdate.model_validate(
                        {
                            "mcp_servers": [
                                {"name": "x", "url": "http://169.254.169.254/"}
                            ]
                        }
                    ),
                )
            # A server with no URL, or two with one name, is refused too.
            for servers, message in (
                ([{"name": "x"}], "needs a URL"),
                (
                    [
                        {"name": "x", "url": "https://a.example.com/mcp"},
                        {"name": "x", "url": "https://b.example.com/mcp"},
                    ],
                    "Two MCP servers",
                ),
            ):
                with pytest.raises(ConfigError, match=message):
                    await env["registry"].apply(
                        "chat-1",
                        PipelineConfigUpdate.model_validate({"mcp_servers": servers}),
                    )
        finally:
            await env["backbone"].close()

    asyncio.run(run())


def test_mcp_servers_can_be_set_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        "MCP_SERVERS", '[{"name": "search", "url": "https://search.example/mcp"}]'
    )
    s = Settings(_env_file=None)
    assert [server.url for server in s.MCP_SERVERS] == ["https://search.example/mcp"]
    assert [server.name for server in PipelineConfig.default(s).mcp_servers] == [
        "search"
    ]


def test_defaults_do_not_call_third_party_services():
    s = Settings(_env_file=None)
    assert s.MCP_SERVERS == []
    assert s.OPENAI_BASE_URL == "https://api.openai.com/v1"
