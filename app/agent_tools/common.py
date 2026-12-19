from __future__ import annotations

import io
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from app.database import CHUNK_TABLE_NAME, DOCUMENT_METADATA_TABLE_NAME
from app.store_file.base import FileStorage
from app.store_sql.base import SqlStorage

# The stored-file extensions that mark a source as tabular data.
TABLE_EXTENSIONS = frozenset({"csv", "xlsx", "xls"})

# Limits for model-written SQL. The row cap keeps one query from flooding the
# context window; the time limit keeps a runaway join from pinning a worker.
MAX_SQL_ROWS = 200
SQL_TIME_LIMIT_SECONDS = 10.0

# The only SQLite operations model-written SQL may perform: reading tables
# and calling functions. Everything else (writes, ATTACH, VACUUM INTO,
# PRAGMA, ...) is denied, so a query can't touch the disk.
_READ_ONLY_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


class SqlQueryError(ValueError):
    """Model-written SQL that was refused or failed; the message is shown to
    the model so it can correct the query."""


# The shared description for a source_id parameter, so the tools agree. It is
# deliberately emphatic about what the id is NOT: the model otherwise tends to
# substitute a file name or a table name for it.
SOURCE_ID_PARAMETER = (
    "The document's source id: an opaque UUID-like identifier, shown as "
    "`source_id=` in search results. Copy that exact value; it is not the "
    "file name and not a table name."
)


def object_schema(properties: dict, required: list[str] | None = None) -> dict:
    schema: dict = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


# --- source / table lookup (no plugin knowledge) ---
#
# A chunk row is a table when its metadata carries the table's schema; the
# stored file a source points at is read from the document row.


def is_table_row(row: dict) -> bool:
    metadata = row.get("metadata")
    return isinstance(metadata, dict) and isinstance(metadata.get("schema"), list)


def document_extension(document: dict) -> str:
    """The stored file's extension (lowercased, no dot), from its original
    filename, falling back to the stored name."""
    for key in ("file_orig_filename", "file_filename"):
        name = document.get(key)
        if name:
            return Path(name).suffix.lower().lstrip(".")
    return ""


def is_table_type(document: dict) -> bool:
    return document_extension(document) in TABLE_EXTENSIONS


async def document_for_source(sql_storage: SqlStorage, source_id: str) -> dict | None:
    return await sql_storage.get(
        DOCUMENT_METADATA_TABLE_NAME,
        condition=lambda t: t.c.source_id == source_id,
    )


async def table_chunks_for_source(
    sql_storage: SqlStorage, source_id: str, chat_id: str | None = None
) -> list[dict]:
    """All of one source's table chunk rows, chat-scoped when given."""

    def condition(t):
        expr = t.c.source_id == source_id
        if chat_id is not None:
            expr = expr & (t.c.chat_id == chat_id)
        return expr

    rows = await sql_storage.get_all(CHUNK_TABLE_NAME, condition=condition)
    return [row for row in rows if is_table_row(row)]


async def table_sources_hint(sql_storage: SqlStorage, chat_id: str | None) -> str:
    """A line listing the chat's table sources and their table names, so a
    model that picked the wrong source id can retry with a right one."""
    if chat_id is None:
        return ""
    rows = await sql_storage.get_all(
        CHUNK_TABLE_NAME, condition=lambda t: t.c.chat_id == chat_id
    )
    tables: dict[str, list[str]] = {}
    for row in rows:
        if is_table_row(row):
            name = (row.get("metadata") or {}).get("table_name")
            tables.setdefault(row["source_id"], []).append(str(name))
    if not tables:
        return " This chat has no table sources."
    listed = "; ".join(
        f"source_id={source_id} (tables: {', '.join(names)})"
        for source_id, names in list(tables.items())[:20]
    )
    return f" Table sources in this chat: {listed}."


async def resolve_table_document(
    sql_storage: SqlStorage, source_id: str, chat_id: str | None = None
) -> dict:
    """The stored document for a table source, with errors that say what
    went wrong and which table sources the chat does have."""
    document = await document_for_source(sql_storage, source_id)
    if document is None or (chat_id is not None and document.get("chat_id") != chat_id):
        hint = await table_sources_hint(sql_storage, chat_id)
        raise ValueError(f"Unknown source '{source_id}'.{hint}")
    if not is_table_type(document):
        hint = await table_sources_hint(sql_storage, chat_id)
        raise ValueError(
            f"Source '{source_id}' is not a table "
            f"(it's a '{document_extension(document) or 'unknown'}' file).{hint} "
            "A workbook's sheets are all tables of the workbook's source."
        )
    return document


def table_schema_entries(rows: Sequence[dict]) -> list[dict]:
    """One entry per table chunk: its table name, schema, and row count, read
    from the stored metadata (no data read)."""
    entries = []
    for row in rows:
        metadata = row.get("metadata") or {}
        entries.append(
            {
                "table_name": metadata.get("table_name"),
                "schema": metadata.get("schema"),
                "row_count": metadata.get("row_count"),
            }
        )
    return entries


# --- table data (sqlite) ---


def parse_source_tables(document: dict, raw: bytes) -> dict[str, pd.DataFrame]:
    """A spreadsheet source's data as {table name: DataFrame}. A csv is one
    table (named after the file); a workbook is one table per sheet (named
    after the sheet). The names match the table_name stored in the chunks'
    metadata, so they are what the model uses in SQL and for JOINs.

    CPU-bound: call it from a worker thread."""
    from app.utils.tabular import read_csv_bytes

    extension = document_extension(document)
    if extension == "csv":
        name = Path(
            document.get("file_orig_filename") or document.get("file_filename") or ""
        ).stem
        return {name or "data": read_csv_bytes(raw)}
    if extension in ("xlsx", "xls"):
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        return {str(name): dataframe for name, dataframe in sheets.items()}
    raise ValueError(f"Source is not a spreadsheet (it's a '{extension}' file).")


async def read_source_tables(
    file_storage: FileStorage, document: dict
) -> dict[str, pd.DataFrame]:
    raw = await file_storage.read_bytes(document["file_path"])
    return parse_source_tables(document, raw)


def run_readonly_sql(
    dataframes: dict[str, pd.DataFrame],
    sql: str,
    *,
    max_rows: int = MAX_SQL_ROWS,
    time_limit: float = SQL_TIME_LIMIT_SECONDS,
) -> tuple[pd.DataFrame, bool]:
    """Run one model-written query against the given tables in a throw-away
    in-memory database. Returns the rows (at most `max_rows`) and whether more
    rows were cut off.

    The tables are loaded first; then an authorizer allows only reads, so the
    query can't write files (VACUUM INTO, ATTACH) or change anything, and a
    progress handler stops it after `time_limit` seconds. CPU-bound: call it
    from a worker thread.
    """
    connection = sqlite3.connect(":memory:")
    try:
        for name, dataframe in dataframes.items():
            # A blank sheet has no columns, and "CREATE TABLE x ()" is a
            # syntax error that would fail every query on the workbook.
            if len(dataframe.columns) == 0:
                continue
            dataframe.to_sql(name, connection, index=False)
        connection.commit()

        connection.set_authorizer(
            lambda action, *_: (
                sqlite3.SQLITE_OK
                if action in _READ_ONLY_ACTIONS
                else sqlite3.SQLITE_DENY
            )
        )
        deadline = time.monotonic() + time_limit
        connection.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, 10_000
        )

        try:
            cursor = connection.execute(sql)
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message or "authorization denied" in message:
                raise SqlQueryError(
                    "only read-only SELECT queries are allowed."
                ) from exc
            if "interrupted" in message:
                raise SqlQueryError(
                    f"the query took longer than {time_limit:g}s; make it simpler."
                ) from exc
            raise SqlQueryError(message) from exc
        except sqlite3.ProgrammingError as exc:  # e.g. several statements
            raise SqlQueryError(str(exc)) from exc

        if cursor.description is None:
            raise SqlQueryError("only read-only SELECT queries are allowed.")
        columns = [column[0] for column in cursor.description]
        try:
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as exc:
            raise SqlQueryError(
                f"the query took longer than {time_limit:g}s; make it simpler."
            ) from exc
        truncated = len(rows) > max_rows
        return pd.DataFrame(rows[:max_rows], columns=columns), truncated
    finally:
        connection.close()
