import asyncio

from app.agent_tools.base import AgentTool
from app.agent_tools.common import (
    MAX_SQL_ROWS,
    SOURCE_ID_PARAMETER,
    SqlQueryError,
    object_schema,
    parse_source_tables,
    resolve_table_document,
    run_readonly_sql,
    table_chunks_for_source,
)


class PerformSqlToDocumentTool(AgentTool):
    """Run read-only SQL over a source's table data (csv or workbook)."""

    @property
    def name(self) -> str:
        return "perform_sql_to_document"

    @property
    def description(self) -> str:
        return (
            "Run a read-only SQL query (sqlite dialect) against a source's "
            "tabular data. The source must be a csv or spreadsheet; its tables "
            "are loaded into a throw-away in-memory database, one table per "
            "sheet for a workbook. Each table is named by its table_name; quote "
            "a table or column name in double quotes if it contains spaces or "
            "is a reserved word. Add a LIMIT so the query fetches only the rows "
            "the answer actually needs, to avoid wasting tokens. At most "
            f"{MAX_SQL_ROWS} rows are returned; aggregate in SQL instead of "
            "fetching raw rows."
        )

    @property
    def parameters(self) -> dict:
        return object_schema(
            {
                "source_id": {
                    "type": "string",
                    "description": SOURCE_ID_PARAMETER,
                },
                "sql_query": {
                    "type": "string",
                    "description": (
                        "A read-only SQL SELECT query (sqlite dialect) over the "
                        "source's tables."
                    ),
                },
            },
            ["source_id", "sql_query"],
        )

    def create_executor(self, rag_service, context):
        sql_storage = rag_service.sql_storage
        file_storage = rag_service.file_storage

        async def execute(arguments: dict) -> str:
            source_id = str(arguments.get("source_id", ""))
            sql = str(arguments.get("sql_query", ""))
            document = await resolve_table_document(
                sql_storage, source_id, context.chat_id
            )
            raw = await file_storage.read_bytes(document["file_path"])
            # Parsing the file and running the query are CPU-bound; a worker
            # thread keeps them from stalling every other request.
            dataframes = await asyncio.to_thread(parse_source_tables, document, raw)

            # Register the source's table chunk(s) as citable evidence, so the
            # answer can cite the data it computed over. A table already seen
            # via search reuses its number (deduped by origin + chunk id). Each
            # loaded table is labeled with the number the model cites it by.
            chunks = await table_chunks_for_source(
                sql_storage, source_id, context.chat_id
            )
            by_name = {
                (chunk.get("metadata") or {}).get("table_name"): chunk
                for chunk in chunks
            }
            labels = []
            markers: list[str] = []
            for table_name in dataframes:
                chunk = by_name.get(table_name)
                if chunk is None:
                    labels.append(table_name)
                    continue
                index = context.evidence.register(
                    chunk.get("origin_source_id") or source_id, chunk["chunk_id"]
                )
                markers.append(f"#[{index}]")
                labels.append(f"{table_name} (#[{index}])")

            try:
                result, truncated = await asyncio.to_thread(
                    run_readonly_sql, dataframes, sql
                )
            except SqlQueryError as exc:
                return f"Error: {exc}"
            body = result.to_csv(index=False).rstrip()
            note = (
                f"\n\n(showing the first {MAX_SQL_ROWS} rows; add a LIMIT or aggregate)"
                if truncated
                else ""
            )
            # Models tend to cite retrieved text but not values they computed;
            # saying it here, next to the result, gets them cited.
            cite = (
                f"\n\nCite numbers taken from this result with {' '.join(markers)}."
                if markers
                else ""
            )
            # Naming the file lets the model notice it queried the wrong one.
            filename = document.get("file_orig_filename") or ""
            return (
                f"File: {filename}. Tables: {', '.join(labels)}\n\n{body}{note}{cite}"
            )

        return execute
