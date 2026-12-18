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
    return pd.read_csv(io.StringIO(text), sep=_sniff_delimiter(text))
