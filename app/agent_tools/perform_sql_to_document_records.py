import asyncio
import json
import re

import pandas as pd

from app.agent_tools.base import AgentTool
from app.agent_tools.common import (
    MAX_SQL_ROWS,
    SqlQueryError,
    object_schema,
    run_readonly_sql,
)
from app.database import CHUNK_TABLE_NAME, DOCUMENT_METADATA_TABLE_NAME

# The query's row cap lives in the SQL itself, so a LIMIT clause is required.
_HAS_LIMIT = re.compile(r"\blimit\s+\d+", re.IGNORECASE)

# The columns copied into the query snapshot. `file_path` is left out: it is
# a server path, not something the model needs.
_CHUNK_COLUMNS = (
    "id",
    "chunk_id",
    "source_id",
    "parent_source_id",
    "origin_source_id",
    "plugin",
    "text",
    "metadata",
    "chat_id",
    "key",
)
_DOCUMENT_COLUMNS = (
    "id",
    "source_id",
    "file_content_type",
    "file_filename",
    "file_orig_filename",
    "is_origin",
    "chat_id",
)


def _snapshot(rows, columns) -> pd.DataFrame:
    def cell(value):
        return json.dumps(value) if isinstance(value, (dict, list)) else value

    return pd.DataFrame(
        [[cell(row.get(column)) for column in columns] for row in rows],
        columns=list(columns),
    )


class PerformSqlToDocumentRecordsTool(AgentTool):
    """Query the chunk/document metadata records (read-only SELECT)."""

    @property
    def name(self) -> str:
        return "perform_sql_to_document_records"

    @property
    def description(self) -> str:
        return (
            "Run a read-only SQL query (sqlite dialect) against the current "
            "chat's chunk and document records (the tables described in the "
            "Records section; only this chat's rows exist there). The query "
            "must end with a LIMIT clause; pick the limit for the question, not "
            f"for the table: only as many rows as the answer needs (at most "
            f"{MAX_SQL_ROWS})."
        )

    @property
    def parameters(self) -> dict:
        return object_schema(
            {
                "sql": {
                    "type": "string",
                    "description": (
                        "A read-only SQL SELECT query with a LIMIT clause. "
                        "Choose the limit smartly: the fewest rows that answer "
                        "the question (a COUNT needs 1). Extra rows just crowd "
                        "the context."
                    ),
                },
            },
            ["sql"],
        )

    def create_executor(self, rag_service, context):
        sql_storage = rag_service.sql_storage

        async def execute(arguments: dict) -> str:
            sql = str(arguments.get("sql", "")).strip()
            if not sql:
                return "Error: only read-only SELECT queries are allowed."
            if not _HAS_LIMIT.search(sql):
                return (
                    "Error: include a LIMIT clause in the query, sized to how "
                    "many rows the question actually needs."
                )

            # The query never runs on the application database. It runs on a
            # throw-away copy holding only this chat's records, so no query,
            # however it is written, can see another chat's data or the
            # users/session tables.
            def in_chat(table):
                return (
                    table.c.chat_id == context.chat_id
                    if context.chat_id is not None
                    else table.c.id.isnot(None)
                )

            chunks = await sql_storage.get_all(CHUNK_TABLE_NAME, condition=in_chat)
            documents = await sql_storage.get_all(
                DOCUMENT_METADATA_TABLE_NAME, condition=in_chat
            )
            tables = {
                CHUNK_TABLE_NAME: _snapshot(chunks, _CHUNK_COLUMNS),
                DOCUMENT_METADATA_TABLE_NAME: _snapshot(documents, _DOCUMENT_COLUMNS),
            }

            try:
                result, truncated = await asyncio.to_thread(
                    run_readonly_sql, tables, sql
                )
            except SqlQueryError as exc:
                return f"Error: {exc}"
            if result.empty:
                return "No rows."

            lines = []
            for row in result.to_dict(orient="records"):
                # A chunk-shaped row (chunk_id + origin_source_id) is citable
                # evidence; register it so the answer can cite it by number.
                origin = row.get("origin_source_id")
                chunk_id = row.get("chunk_id")
                body = json.dumps(row, default=str)
                if origin and chunk_id:
                    index = context.evidence.register(origin, chunk_id)
                    lines.append(f"#[{index}] {body}")
                else:
                    lines.append(body)
            if truncated:
                lines.append(f"(showing the first {MAX_SQL_ROWS} rows)")
            return "Rows (one per line):\n" + "\n".join(lines)

        return execute
