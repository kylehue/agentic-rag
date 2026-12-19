"""Logging setup that keeps secrets out of the logs.

Errors from HTTP clients can carry request headers in their message (httpx
reports an invalid header value in full, Authorization included), and
tracebacks are logged as text. Every formatted line goes through `redact`
before it is written.
"""

import logging
import re

_PATTERNS = (
    # Authorization: Bearer <token>
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[redacted]"),
    # OpenAI / OpenRouter / Anthropic style keys (sk-..., sk-or-v1-...)
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "sk-[redacted]"),
    # api_key=..., "api-key": "...", x-api-key: ...
    (
        re.compile(r"(?i)((?:x-)?api[_-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._-]{8,}"),
        r"\1[redacted]",
    ),
)


def redact(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Wraps another formatter (or the default one) and redacts its output."""

    def __init__(self, inner: logging.Formatter | None = None) -> None:
        super().__init__("%(levelname)s:%(name)s:%(message)s")
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        text = self._inner.format(record) if self._inner else super().format(record)
        return redact(text)


def configure_logging(level: int = logging.INFO) -> None:
    """INFO-level logs on stderr, redacted, for the app and for uvicorn's
    own loggers (which uvicorn sets up before importing the app)."""
    root = logging.getLogger()
    if not any(isinstance(h.formatter, RedactingFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingFormatter())
        root.handlers = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            if not isinstance(handler.formatter, RedactingFormatter):
                handler.setFormatter(RedactingFormatter(handler.formatter))
