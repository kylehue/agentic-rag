class ChatBusyError(Exception):
    """The chat already has an answer in progress."""

    def __init__(self, chat_id: str):
        self.chat_id = chat_id
        super().__init__(
            "This chat is already answering a question. Wait for it or stop it first."
        )


class AgentRunError(RuntimeError):
    """The agent run ended without producing an answer."""
