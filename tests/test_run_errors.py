import httpx
import openai

from app.errors.agent import describe_run_error


def _status_error(status, body):
    request = httpx.Request("POST", "https://llm.example.com/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return openai.APIStatusError("raw message", response=response, body=body)


def test_provider_errors_keep_only_the_providers_message():
    exc = _status_error(
        400,
        {
            "error": {"message": "nope is not a valid model ID", "code": 400},
            "user_id": "user_123",
        },
    )

    message = describe_run_error(exc)

    assert (
        message
        == "The model provider returned an error (400): nope is not a valid model ID"
    )
    assert "user_123" not in message


def test_provider_errors_without_a_body_still_read_well():
    assert describe_run_error(_status_error(503, None)) == (
        "The model provider returned an error (503): raw message"
    )


def test_connection_errors_point_at_the_base_url():
    request = httpx.Request("POST", "https://llm.example.com/v1")
    exc = openai.APIConnectionError(request=request)

    assert "LLM base URL" in describe_run_error(exc)


def test_other_errors_use_their_text():
    assert describe_run_error(ValueError("boom")) == "boom"
    assert describe_run_error(ValueError()) == "ValueError"
