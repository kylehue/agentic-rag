import openai


class ChatBusyError(Exception):
    """The chat already has an answer in progress."""

    def __init__(self, chat_id: str):
        self.chat_id = chat_id
        super().__init__(
            "This chat is already answering a question. Wait for it or stop it first."
        )


class AgentRunError(RuntimeError):
    """The agent run ended without producing an answer."""


def describe_run_error(exc: BaseException) -> str:
    """A short, user-facing message for a failed run.

    Provider errors keep only the provider's own message: their raw body can
    carry account details (such as the server owner's user id) that a chat
    user shouldn't see."""
    if isinstance(exc, openai.APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else {}
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        detail = message or exc.message or "request failed"
        return f"The model provider returned an error ({exc.status_code}): {detail}"
    if isinstance(exc, openai.APITimeoutError):
        return "The model provider took too long to answer. Try again."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach the model provider. Check the chat's LLM base URL."
    return str(exc) or type(exc).__name__
