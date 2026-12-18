import mimetypes
from pathlib import Path

# Content types clients send when they don't know better. They say nothing
# about the file, and Unstructured can't partition "octet-stream".
_GENERIC_TYPES = frozenset(
    {"", "application/octet-stream", "binary/octet-stream", "application/x-unknown"}
)

# Types `mimetypes` doesn't know on every platform.
_EXTRA_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".rst": "text/x-rst",
    ".csv": "text/csv",
    ".webp": "image/webp",
    ".epub": "application/epub+zip",
    ".odt": "application/vnd.oasis.opendocument.text",
}


def guess_content_type(filename: str, client_type: str | None) -> str:
    """The file's content type: the client's, unless it is missing or
    generic, in which case it comes from the file extension."""
    declared = (client_type or "").split(";")[0].strip().lower()
    if declared not in _GENERIC_TYPES:
        return declared
    suffix = Path(filename).suffix.lower()
    return (
        _EXTRA_TYPES.get(suffix)
        or mimetypes.guess_type(filename)[0]
        or "application/octet-stream"
    )


def extension_for_type(content_type: str) -> str | None:
    """A file extension for a content type, or None when unknown."""
    known = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
    }
    return known.get(content_type) or mimetypes.guess_extension(content_type)


# Tried in order. utf-8-sig also strips the BOM Excel adds; cp1252 covers
# most files saved on Windows; latin-1 accepts any byte sequence, so the last
# attempt never fails on decoding.
_TEXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def decode_text(raw: bytes) -> str:
    """Decode an uploaded text file whatever its encoding (UTF-16 with a BOM,
    UTF-8, Windows-1252, or anything else as latin-1)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in _TEXT_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the text.")  # unreachable with latin-1
