import logging
import sys

from app.core.logging import RedactingFormatter, redact


def test_secrets_are_redacted():
    line = (
        "Illegal header value b'Bearer sk-or-v1-0000aaaa1111bbbb2222cccc\\r' "
        "api_key=abcd1234efgh5678 x-api-key: zzzzzzzzzzzz plain sk-proj-ABCDEFGH12345"
    )
    out = redact(line)
    for secret in ("0000aaaa1111", "abcd1234efgh", "zzzzzzzzzzzz", "ABCDEFGH12345"):
        assert secret not in out
    assert "Bearer [redacted]" in out
    # Ordinary text is left alone.
    text = "chat 1a2b3c4d failed after 3 tool rounds"
    assert redact(text) == text


def test_tracebacks_are_redacted_too():
    try:
        raise RuntimeError("Bearer sk-secretsecretsecret")
    except RuntimeError:
        record = logging.LogRecord(
            "x", logging.ERROR, __file__, 1, "boom", None, sys.exc_info()
        )
    text = RedactingFormatter().format(record)
    assert "secretsecret" not in text
    assert "Traceback" in text
