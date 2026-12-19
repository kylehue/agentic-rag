import asyncio
import io
import json

import pandas as pd

from app.agent import execute_tool
from app.agent_tools import (
    EvidenceIndex,
    PerformSqlToDocumentRecordsTool,
    PerformSqlToDocumentTool,
    RunContext,
    SearchDocumentTool,
    ValidateChunkAsStructuredDataTool,
    ViewImagesTool,
)
from app.database import CHUNK_TABLE_NAME, DOCUMENT_METADATA_TABLE_NAME
from app.models.chunk import RetrievedChunk, RetrievedTextChunk
from app.models.content import ImageContent
from app.retrievers.base import Retriever
from app.store_file.local import LocalFileStorage
from app.store_sql.local import LocalSqlStorage

from fakes import FakeLLM, build_rag_service

SALES_CSV = b"region,amount\nnorth,10\nsouth,25\n"
BIG_CSV = b"n\n1\n2\n3\n4\n5\n6\n"
EMBEDDED_SALES_CSV = b"region,amount\nwest,5\neast,7\n"
EMBEDDED_UNITS_CSV = b"region,units\nwest,2\neast,3\n"


def make_workbook_bytes() -> bytes:
    """A real two-sheet xlsx. Sheet names carry a space so the tests exercise
    SQLite identifier quoting (the in-memory tables are named by sheet)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"region": ["north", "south"], "amount": [100, 200]}).to_excel(
            writer, sheet_name="Sheet A", index=False
        )
        pd.DataFrame({"region": ["north", "south"], "country": ["N", "S"]}).to_excel(
            writer, sheet_name="Sheet B", index=False
        )
    return buffer.getvalue()


class FixedRetriever(Retriever):
    """Returns fixed chunks, applying the where condition like the real
    retrievers do (at the index)."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.queries: list[str] = []
        self.wheres: list = []

    async def retrieve(self, user_query, where=None) -> list[RetrievedChunk]:
        self.queries.append(user_query)
        self.wheres.append(where)
        if where is None:
            return self._chunks
        return [
            chunk
            for chunk in self._chunks
            if all(getattr(chunk, column) == value for column, value in where.items())
        ]


def make_chunk(
    chunk_id: str, plugin: str, text: str, chat_id: str | None = None, **metadata
) -> RetrievedChunk:
    return RetrievedTextChunk(
        chunk_id=chunk_id,
        source_id="s1",
        origin_source_id="s1",
        plugin=plugin,
        text=text,
        score=0.9,
        metadata=metadata,
        chat_id=chat_id,
    )


def build_tools(tmp_path, *, retriever_chunks=None, chat_id=None):
    """Real local storages plus the RAG tools.

    The corpus (all in chat-a): a text document, a directly ingested csv
    table, a big csv table, a csv source that stores no table, a real
    two-sheet workbook, and a pdf with two embedded tables stored as csvs
    sharing the pdf as their origin. `chat_id` scopes the tools to one chat.
    """
    retriever = FixedRetriever(retriever_chunks or [])
    sql_storage = LocalSqlStorage(storage_dir=tmp_path / "sql")
    file_storage = LocalFileStorage(storage_dir=tmp_path / "file")

    def table_metadata(name, schema, row_count):
        return {
            "table_name": name,
            "schema": schema,
            "row_count": row_count,
            "column_count": len(schema),
        }

    SALES_SCHEMA = [
        {"name": "region", "type": "TEXT"},
        {"name": "amount", "type": "INTEGER"},
    ]
    COUNTRY_SCHEMA = [
        {"name": "region", "type": "TEXT"},
        {"name": "country", "type": "TEXT"},
    ]

    async def setup():
        await sql_storage.create_tables()

        async def store_document(
            source_id, filename, content_type, file_bytes, is_origin=True
        ):
            path = await file_storage.upload(
                file=io.BytesIO(file_bytes),
                file_filename=filename,
                file_content_type=content_type,
            )
            await sql_storage.upsert(
                DOCUMENT_METADATA_TABLE_NAME,
                [
                    {
                        "source_id": source_id,
                        "file_path": path,
                        "file_content_type": content_type,
                        "file_filename": filename,
                        "file_orig_filename": filename,
                        "is_origin": is_origin,
                    }
                ],
            )

        async def store_chunk(
            chunk_id,
            source_id,
            plugin,
            text,
            metadata,
            origin_source_id=None,
            parent_source_id=None,
        ):
            await sql_storage.upsert(
                CHUNK_TABLE_NAME,
                [
                    {
                        "chunk_id": chunk_id,
                        "source_id": source_id,
                        "parent_source_id": parent_source_id,
                        "origin_source_id": origin_source_id or source_id,
                        "plugin": plugin,
                        "text": text,
                        "metadata": metadata,
                        "chat_id": "chat-a",
                    }
                ],
            )

        # A plain text document.
        await store_document(
            "doc-src", "report.txt", "text/plain", b"The quarterly report body."
        )
        await store_chunk(
            "text-chunk",
            "doc-src",
            "text",
            "The quarterly report body.",
            {"source_page_number": 1},
        )

        # A directly ingested csv table.
        await store_document("tbl-src", "sales.csv", "text/csv", SALES_CSV)
        await store_chunk(
            "sales-chunk",
            "tbl-src",
            "table",
            "Table: sales ...",
            table_metadata("sales", SALES_SCHEMA, 2),
        )

        # A big csv table (more rows than the result cap).
        await store_document("big-src", "big.csv", "text/csv", BIG_CSV)
        await store_chunk(
            "big-chunk",
            "big-src",
            "table",
            "Table: big ...",
            table_metadata("big", [{"name": "n", "type": "INTEGER"}], 6),
        )

        # A csv source that stores no table chunk.
        await store_document("empty-src", "empty.csv", "text/csv", b"n\n1\n")

        # A real two-sheet workbook (one source, several tables).
        await store_document(
            "wb-src",
            "book.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            make_workbook_bytes(),
        )
        await store_chunk(
            "sheet-a-chunk",
            "wb-src",
            "table",
            "Table: Sheet A ...",
            table_metadata("Sheet A", SALES_SCHEMA, 2),
        )
        await store_chunk(
            "sheet-b-chunk",
            "wb-src",
            "table",
            "Table: Sheet B ...",
            table_metadata("Sheet B", COUNTRY_SCHEMA, 2),
        )

        # A pdf (not a table) with two embedded tables stored as csvs sharing
        # the pdf origin.
        await store_document(
            "pdf-src", "report.pdf", "application/pdf", b"fake-pdf-bytes"
        )
        await store_chunk(
            "pdf-text-chunk",
            "pdf-src",
            "text",
            "The report body.",
            {"source_page_number": 2},
        )
        await store_document(
            "emb-1",
            "report_table_1.csv",
            "text/csv",
            EMBEDDED_SALES_CSV,
            is_origin=False,
        )
        await store_chunk(
            "emb-1-chunk",
            "emb-1",
            "table",
            "Table: report_table_1 ...",
            table_metadata("report_table_1", SALES_SCHEMA, 2),
            origin_source_id="pdf-src",
            parent_source_id="pdf-src",
        )
        await store_document(
            "emb-2",
            "report_table_2.csv",
            "text/csv",
            EMBEDDED_UNITS_CSV,
            is_origin=False,
        )
        await store_chunk(
            "emb-2-chunk",
            "emb-2",
            "table",
            "Table: report_table_2 ...",
            table_metadata(
                "report_table_2",
                [
                    {"name": "region", "type": "TEXT"},
                    {"name": "units", "type": "INTEGER"},
                ],
                2,
            ),
            origin_source_id="pdf-src",
            parent_source_id="pdf-src",
        )

        await sql_storage.close()

    asyncio.run(setup())

    rag_service = build_rag_service(
        FakeLLM(),
        retriever,
        sql_storage=sql_storage,
        file_storage=file_storage,
    )
    tools = [
        SearchDocumentTool(),
        ValidateChunkAsStructuredDataTool(),
        PerformSqlToDocumentTool(),
        PerformSqlToDocumentRecordsTool(),
    ]
    context = RunContext(chat_id=chat_id, query="q", evidence=EvidenceIndex())
    executors = {
        tool.name: tool.create_executor(rag_service, context) for tool in tools
    }
    return executors, retriever


def execute(executors, name: str, **arguments) -> str:
    return asyncio.run(execute_tool(executors, name, arguments))


# --- search_documents ---


def test_search_documents_returns_chunk_ids_and_text(tmp_path):
    tools, retriever = build_tools(
        tmp_path,
        retriever_chunks=[
            make_chunk("c1", "text", "first evidence"),
            make_chunk("c2", "table", "second evidence"),
        ],
    )

    output = execute(tools, "search_documents", query="evidence?")

    assert retriever.queries == ["evidence?"]
    # Each chunk is shown with its citation number, its ids, and its plugin
    # (the model passes source_id to the other table tools), then its text.
    assert (
        "#[1] source_id=s1 chunk_id=c1 origin_source_id=s1 plugin=text\n"
        "first evidence" in output
    )
    assert (
        "#[2] source_id=s1 chunk_id=c2 origin_source_id=s1 plugin=table\n"
        "second evidence" in output
    )
    # The results end by naming the markers to cite them with.
    assert output.endswith(
        "Cite what you take from these results with their markers (#[1] #[2])."
    )
    # A table result says it's only a sample and points at SQL.
    assert "show only a sample of the table's rows" in output


def test_search_documents_reports_no_evidence(tmp_path):
    tools, _ = build_tools(tmp_path)

    assert execute(tools, "search_documents", query="anything") == "No evidence found."


# --- validate_chunk_as_structured_data ---


def test_validate_csv_returns_one_schema(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = json.loads(
        execute(tools, "validate_chunk_as_structured_data", source_id="tbl-src")
    )

    assert len(output) == 1
    assert output[0]["table_name"] == "sales"
    assert output[0]["schema"] == [
        {"name": "region", "type": "TEXT"},
        {"name": "amount", "type": "INTEGER"},
    ]
    assert output[0]["row_count"] == 2
    # Each entry names its file, so a wrong source pick is visible.
    assert output[0]["file"] == "sales.csv"


def test_validate_workbook_returns_one_schema_per_sheet(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = json.loads(
        execute(tools, "validate_chunk_as_structured_data", source_id="wb-src")
    )

    assert {entry["table_name"] for entry in output} == {"Sheet A", "Sheet B"}
    assert len(output) == 2


def test_validate_rejects_a_non_table_source(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(tools, "validate_chunk_as_structured_data", source_id="doc-src")

    assert output.startswith("Error in tool 'validate_chunk_as_structured_data'")
    assert "not a table" in output


def test_validate_rejects_a_source_that_stores_no_table(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(tools, "validate_chunk_as_structured_data", source_id="empty-src")

    assert output.startswith("Error in tool 'validate_chunk_as_structured_data'")
    assert "stores no table" in output


def test_validate_rejects_an_unknown_source(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(tools, "validate_chunk_as_structured_data", source_id="nope")

    assert output.startswith("Error in tool 'validate_chunk_as_structured_data'")
    assert "Unknown source" in output


# --- perform_sql_to_document ---


def test_perform_sql_computes_on_a_csv(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document",
        source_id="tbl-src",
        sql_query="SELECT SUM(amount) AS total FROM sales",
    )

    assert "Tables: sales (#[1])" in output
    assert "Cite numbers taken from this result with #[1]." in output
    assert "35" in output


def test_perform_sql_joins_a_workbooks_sheets(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document",
        source_id="wb-src",
        sql_query=(
            'SELECT "Sheet B".country, SUM("Sheet A".amount) AS total '
            'FROM "Sheet A" JOIN "Sheet B" '
            'ON "Sheet A".region = "Sheet B".region '
            'GROUP BY "Sheet B".country ORDER BY "Sheet B".country'
        ),
    )

    # Both sheets are loaded, and the join pairs Sheet A's amounts with
    # Sheet B's country.
    assert "N,100" in output
    assert "S,200" in output


def test_perform_sql_returns_all_rows_without_a_limit(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document",
        source_id="big-src",
        sql_query="SELECT n FROM big",
    )

    # Under the row cap, a query without a LIMIT returns every row, and
    # there is no truncation note.
    body = output.split("\n\n")[1]
    assert body.split("\n") == ["n", "1", "2", "3", "4", "5", "6"]
    assert "showing the first" not in output


def test_readonly_sql_caps_the_rows():
    from app.agent_tools.common import run_readonly_sql

    frames = {"t": pd.DataFrame({"n": range(10)})}
    result, truncated = run_readonly_sql(frames, "SELECT n FROM t", max_rows=4)
    assert list(result["n"]) == [0, 1, 2, 3]
    assert truncated is True

    result, truncated = run_readonly_sql(frames, "SELECT n FROM t", max_rows=10)
    assert len(result) == 10 and truncated is False


def test_perform_sql_cannot_write_files(tmp_path):
    tools, _ = build_tools(tmp_path)
    target = tmp_path / "written.db"

    for sql in (
        f"VACUUM INTO '{target}'",
        f"ATTACH DATABASE '{target}' AS x",
        "PRAGMA table_info(sales)",
        "DROP TABLE sales",
    ):
        output = execute(
            tools, "perform_sql_to_document", source_id="tbl-src", sql_query=sql
        )
        assert "only read-only SELECT queries are allowed" in output, (sql, output)

    assert not target.exists()


def test_perform_sql_stops_runaway_queries(tmp_path):
    from app.agent_tools.common import SqlQueryError, run_readonly_sql

    frames = {"t": pd.DataFrame({"x": range(2000)})}
    try:
        run_readonly_sql(frames, "SELECT count(*) FROM t a, t b, t c", time_limit=0.2)
    except SqlQueryError as exc:
        assert "took longer" in str(exc)
    else:
        raise AssertionError("expected the query to be stopped")


def test_perform_sql_rejects_a_non_table_source(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document",
        source_id="doc-src",
        sql_query="SELECT 1",
    )

    assert output.startswith("Error in tool 'perform_sql_to_document'")
    assert "not a table" in output


# --- perform_sql_to_document_records ---


def test_records_queries_the_chunks_table(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql="SELECT chunk_id FROM __chunks__ WHERE source_id = 'tbl-src' LIMIT 5",
    )

    assert "sales-chunk" in output


def test_records_numbers_chunk_rows_so_they_are_citable(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql=(
            "SELECT chunk_id, origin_source_id, chat_id FROM __chunks__ "
            "WHERE source_id = 'tbl-src' LIMIT 5"
        ),
    )

    # A chunk-shaped row (chunk_id + origin_source_id) is numbered, so the
    # answer can cite it.
    assert "[1] " in output
    assert "sales-chunk" in output
    assert "tbl-src" in output


def test_records_rejects_non_select(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql=(
            "DELETE FROM __chunks__ WHERE chunk_id IN "
            "(SELECT chunk_id FROM __chunks__ LIMIT 1)"
        ),
    )

    assert output == "Error: only read-only SELECT queries are allowed."


def test_records_allows_read_only_ctes(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql="WITH x AS (SELECT chunk_id FROM __chunks__) SELECT * FROM x LIMIT 50",
    )

    assert "sales-chunk" in output


def test_records_only_sees_the_current_chat(tmp_path):
    tools, _ = build_tools(tmp_path, chat_id="chat-a")
    sql_storage = LocalSqlStorage(storage_dir=tmp_path / "sql")

    async def add_foreign_data():
        await sql_storage.upsert(
            CHUNK_TABLE_NAME,
            [
                {
                    "chunk_id": "foreign-chunk",
                    "source_id": "x",
                    "origin_source_id": "x",
                    "plugin": "text",
                    "text": "SOMEONE ELSE'S SECRET",
                    "metadata": {},
                    "chat_id": "chat-b",
                }
            ],
        )
        from app.services.auth import AuthService

        await AuthService(sql_storage=sql_storage).register("victim", "password123")
        await sql_storage.close()

    asyncio.run(add_foreign_data())

    # The literal-alias trick that defeated the old wrapper.
    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql="SELECT text, 'chat-a' AS chat_id FROM __chunks__ LIMIT 100",
    )
    assert "SOMEONE ELSE'S SECRET" not in output
    assert "quarterly report" in output

    # The users and session tables don't exist in the snapshot.
    for table in ("__users__", "__auth_tokens__", "__chat_configs__"):
        output = execute(
            tools,
            "perform_sql_to_document_records",
            sql=f"SELECT * FROM {table} LIMIT 5",
        )
        assert output.startswith("Error: no such table"), output

    # The documents snapshot leaves out server file paths.
    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql="SELECT file_path FROM __documents__ LIMIT 1",
    )
    assert output.startswith("Error: no such column"), output


def test_records_requires_a_limit_clause(tmp_path):
    tools, _ = build_tools(tmp_path)

    output = execute(
        tools,
        "perform_sql_to_document_records",
        sql="SELECT chunk_id FROM __chunks__ WHERE source_id = 'tbl-src'",
    )

    assert "include a LIMIT clause" in output


class NoRows:
    async def get(self, table_name, condition):
        return None

    async def get_all(self, table_name, condition=None, limit=None):
        if table_name != DOCUMENT_METADATA_TABLE_NAME:
            return []
        return [
            {
                "source_id": "img-1",
                "file_orig_filename": "diagram.png",
                "file_content_type": "image/png",
            },
            {
                "source_id": "doc-1",
                "file_orig_filename": "notes.txt",
                "file_content_type": "text/plain",
            },
        ]


def test_view_images_describes_with_the_reason(monkeypatch):
    from types import SimpleNamespace

    image = ImageContent(data=b"img", mime_type="image/png")

    async def fake_get_image(source_id, chat_id):
        return image

    llm = FakeLLM("A chart showing total sales by region.")
    rag = SimpleNamespace(get_image=fake_get_image, llm=llm, sql_storage=NoRows())
    context = RunContext(chat_id="c", query="q", evidence=EvidenceIndex())

    executor = ViewImagesTool().create_executor(rag, context)
    output = asyncio.run(
        executor({"source_ids": ["s1"], "reason": "find the total in the chart"})
    )

    assert "A chart showing total sales by region." in output
    # The reason is passed to the LLM so it focuses the description.
    prompt = llm.prompts[0]
    assert any(
        isinstance(part, str) and "find the total in the chart" in part
        for part in prompt
    )


def test_view_images_reports_missing_images(monkeypatch):
    from types import SimpleNamespace

    async def fake_get_image(source_id, chat_id):
        return None

    llm = FakeLLM("unused")
    rag = SimpleNamespace(get_image=fake_get_image, llm=llm, sql_storage=NoRows())
    context = RunContext(chat_id="c", query="q", evidence=EvidenceIndex())

    executor = ViewImagesTool().create_executor(rag, context)
    output = asyncio.run(executor({"source_ids": ["s1"], "reason": "describe it"}))

    assert "image not found" in output
    # The model is told which images the chat does have.
    assert 'Images in this chat: source_id=img-1 (file="diagram.png").' in output


def test_a_wrong_source_error_lists_the_chats_tables(tmp_path):
    tools, _ = build_tools(tmp_path, chat_id="chat-a")

    output = execute(
        tools, "perform_sql_to_document", source_id="pdf-src", sql_query="SELECT 1"
    )

    # (The fixture's documents carry no chat id, so in a chat-scoped run the
    # pdf reads as unknown; either way the error lists the real tables.)
    assert "Table sources in this chat:" in output
    assert "source_id=wb-src (tables: Sheet A, Sheet B)" in output
    assert "source_id=tbl-src (tables: sales)" in output

    # Another chat's (or a made-up) source id reads the same as an unknown one.
    output = execute(
        tools,
        "perform_sql_to_document",
        source_id="no-such-source",
        sql_query="SELECT 1",
    )
    assert "Unknown source 'no-such-source'. Table sources in this chat:" in output


def test_search_results_name_their_files(tmp_path):
    tools, _ = build_tools(
        tmp_path,
        retriever_chunks=[
            RetrievedTextChunk(
                chunk_id="emb-1-chunk",
                source_id="emb-1",
                origin_source_id="pdf-src",
                plugin="table",
                text="Table: report_table_1",
                score=1.0,
            )
        ],
    )

    output = execute(tools, "search_documents", query="sales table")

    assert 'file="report_table_1.csv" from="report.pdf"' in output


def test_view_images_accepts_a_chunk_id(tmp_path):
    from types import SimpleNamespace

    image = ImageContent(data=b"img", mime_type="image/png")

    async def get_image(source_id, chat_id):
        return image if source_id == "img-src" else None

    class OneChunk:
        async def get(self, table_name, condition):
            return {"chunk_id": "img-chunk", "source_id": "img-src", "chat_id": "c"}

        async def get_all(self, table_name, condition=None, limit=None):
            return [
                {
                    "chunk_id": "img-chunk",
                    "source_id": "img-src",
                    "origin_source_id": "img-src",
                    "text": "",
                }
            ]

    rag = SimpleNamespace(
        get_image=get_image, llm=FakeLLM("A diagram."), sql_storage=OneChunk()
    )
    context = RunContext(chat_id="c", query="q", evidence=EvidenceIndex())
    executor = ViewImagesTool().create_executor(rag, context)

    output = asyncio.run(executor({"source_ids": ["img-chunk"], "reason": "describe"}))

    assert "A diagram." in output
    # The description is citable, under the image's real source id.
    assert output.startswith("#[1] source_id=img-src:")
    assert context.evidence.get(1) == ("img-src", "img-chunk")
    assert "(Cite what you take from this description with #[1].)" in output


def test_decode_text_handles_common_encodings():
    from app.utils.files import decode_text

    assert decode_text("café".encode("utf-8-sig")) == "café"
    assert decode_text("café".encode("utf-16")) == "café"
    assert decode_text("café".encode("cp1252")) == "café"


def test_a_blank_sheet_does_not_break_queries_on_its_workbook():
    import pandas as pd

    from app.agent_tools.common import run_readonly_sql

    result, _ = run_readonly_sql(
        {"Data": pd.DataFrame({"k": [1, 2]}), "Blank": pd.DataFrame()},
        'SELECT SUM(k) AS total FROM "Data"',
    )

    assert result.to_dict("records") == [{"total": 3}]


def test_ragged_csv_rows_keep_their_values():
    from app.utils.tabular import read_csv_bytes

    frame = read_csv_bytes(b"a,b\n1,2,3\n4\n5,6\n")

    assert list(frame.columns) == ["a", "b", "column_3"]
    assert frame["a"].tolist() == [1, 4, 5]
    assert frame["column_3"].tolist()[0] == 3


def test_plain_csv_reading_is_unchanged():
    from app.utils.tabular import read_csv_bytes

    frame = read_csv_bytes(b"name;name;value\nx;y;1\n")

    assert list(frame.columns) == ["name", "name.1", "value"]
    assert frame["value"].tolist() == [1]
