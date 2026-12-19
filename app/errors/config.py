"""Config-domain errors.

Both are raised by the profile registry when applying a client-supplied config.
`ConfigConflictError` is for the 409 (embedder model changed after the chat
already has ingested chunks); `ConfigError` is for other validation failures
(400). The exception handlers in `app/core/exceptions.py` map them to their
HTTP codes.
"""


class ConfigError(Exception):
    """A client-supplied pipeline config is invalid for this chat."""

    def __init__(self, message: str = "Invalid config."):
        super().__init__(message)
        self.message = message


class ConfigConflictError(Exception):
    """A client-supplied pipeline config conflicts with the chat's current
    state (409). Typical: changing the text or image embedder model after the
    chat has ingested chunks, which would leave the collection with
    mixed-vector-space data."""

    def __init__(self, message: str = "Config conflict."):
        super().__init__(message)
        self.message = message
