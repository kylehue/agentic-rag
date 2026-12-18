import csv
import io

import pandas as pd

# Tried in order. utf-8-sig also strips the BOM Excel adds; cp1252 covers
# most "Save as CSV" files from Windows; latin-1 accepts any byte sequence,
# so the last attempt never fails on decoding.
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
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
    for encoding in _ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return pd.read_csv(io.StringIO(text), sep=_sniff_delimiter(text))
    raise ValueError("Could not decode the CSV file.")  # unreachable with latin-1
