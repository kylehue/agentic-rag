import csv
import io

import pandas as pd

from app.utils.files import decode_text

_DELIMITERS = ",;\t|"
_SNIFF_BYTES = 64 * 1024


def _sniff_delimiter(text: str) -> str:
    sample = text[:_SNIFF_BYTES]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
    except csv.Error:
        return ","


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read a CSV whatever its encoding and delimiter.

    Ingestion and the SQL tool both read CSVs through here, so a table's
    columns at query time match the schema stored at ingestion.
    """
    text = decode_text(raw)
    sep = _sniff_delimiter(text)
    # index_col=False: without it, a first data row with more fields than
    # the header silently becomes the index and shifts every value left.
    # Rows longer than the header get extra columns instead of losing data.
    reader = csv.reader(io.StringIO(text), delimiter=sep)
    header = next(reader, [])
    width = max((len(row) for row in reader), default=0)
    if width > len(header):
        names = _unique_names(
            header + [f"column_{i + 1}" for i in range(len(header), width)]
        )
        return pd.read_csv(
            io.StringIO(text), sep=sep, header=0, names=names, index_col=False
        )
    return pd.read_csv(io.StringIO(text), sep=sep, index_col=False)


def _unique_names(names: list[str]) -> list[str]:
    """Column names with repeats suffixed (.1, .2) the way pandas does."""
    seen: dict[str, int] = {}
    result = []
    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1
        result.append(name if count == 0 else f"{name}.{count}")
    return result
