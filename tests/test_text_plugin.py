import asyncio
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from app.plugin.registry import PluginRegistry

from fakes import (
    build_runtime,
    make_context,
    make_footer_element,
    make_image_element,
    make_page_break_element,
    make_table_element,
    make_text_element,
)
from app.plugins import text as text_module
from app.plugins.text import TextPlugin

# name | age table with header
TABLE_A = (
    "<table><thead><tr><th>name</th><th>age</th></tr></thead>"
    "<tbody><tr><td>kyle</td><td>25</td></tr>"
    "<tr><td>anne</td><td>21</td></tr></tbody></table>"
)

# continuation page: repeated header + one row
TABLE_A_REPEAT_HEADER = (
    "<table><thead><tr><th>name</th><th>age</th></tr></thead>"
    "<tbody><tr><td>john</td><td>23</td></tr></tbody></table>"
)

# continuation page: no header, numeric age values (same schema as TABLE_A)
TABLE_A_NO_HEADER = (
    "<table><tbody><tr><td>john</td><td>44</td></tr>"
    "<tr><td>anika</td><td>16</td></tr></tbody></table>"
)

# different schema: part | length with non-numeric values
TABLE_B = (
    "<table><thead><tr><th>part</th><th>length</th></tr></thead>"
    "<tbody><tr><td>petal</td><td>5cm</td></tr>"
    "<tr><td>sepal</td><td>2cm</td></tr></tbody></table>"
)

# headerless with non-numeric second column (conflicts with TABLE_A's age)
TABLE_B_NO_HEADER = (
    "<table><tbody><tr><td>petal</td><td>4cm</td></tr>"
    "<tr><td>sepal</td><td>1cm</td></tr></tbody></table>"
)


def run_process(context, plugin: TextPlugin, partition_result, **runtime_kwargs):
    """Wire the plugin through a registry and run the ingestion process.

    Returns (chunks, parts); parts carries the runtime and the fakes.
    """
    registry = PluginRegistry()
    registry.register(plugin)
    parts = build_runtime(context, registry=registry, **runtime_kwargs)

    async def flow():
        # An exception as the result means partition must not be called.
        key = (
            "side_effect" if isinstance(partition_result, Exception) else "return_value"
        )
        with patch.object(text_module, "partition", **{key: partition_result}):
            return await registry.ingestion_process(context, parts.runtime)

    return asyncio.run(flow()), parts


def read_csv(csv_bytes):
    return pd.read_csv(BytesIO(csv_bytes), dtype=str)


def emitted_csvs(runtime):
    emitted = runtime.pop_emitted_files()
    return [read_csv(f.file_bytes) for f in emitted]


def test_text_only_produces_chunks():
    elements = [make_text_element("Just plain text.", page_number=1)]
    context = make_context()
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    assert len(chunks) == 1
    assert chunks[0].plugin == "text"
    assert "Just plain text." in chunks[0].text
    assert chunks[0].metadata["source_page_number"] == 1
    assert parts.runtime.pop_emitted_files() == []


def test_title_strategy_still_used():
    from unstructured.documents.elements import Title

    elements = [
        Title(text="Section One"),
        make_text_element("Body under the section."),
    ]
    context = make_context()
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    assert len(chunks) == 1
    assert "Section One" in chunks[0].text


def test_consecutive_tables_with_page_break_merge_into_one_csv():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_page_break_element(),
        make_table_element(TABLE_A_REPEAT_HEADER, page_number=2),
    ]
    context = make_context(filename="report.pdf")
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    assert chunks == []

    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 1
    assert emitted[0].filename == "report_table_1.csv"
    assert emitted[0].content_type == "text/csv"

    data = read_csv(emitted[0].file_bytes)
    assert list(data.columns) == ["name", "age"]
    assert data.values.tolist() == [
        ["kyle", "25"],
        ["anne", "21"],
        ["john", "23"],
    ]
    # The repeated header must not survive as a data row.
    assert ["name", "age"] not in [list(row) for row in data.values]


def test_content_between_tables_breaks_the_run():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_text_element("Some content here.", page_number=1),
        make_table_element(TABLE_A, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 2
    for csv in csvs:
        assert csv.values.tolist() == [
            ["kyle", "25"],
            ["anne", "21"],
        ]


def test_different_schema_tables_stay_separate():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_page_break_element(),
        make_table_element(TABLE_B, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 2
    assert csvs[0].values.tolist() == [
        ["kyle", "25"],
        ["anne", "21"],
    ]
    assert list(csvs[1].columns) == ["part", "length"]


def test_missing_header_continuation_with_same_types_merges():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_page_break_element(),
        make_table_element(TABLE_A_NO_HEADER, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 1
    data = csvs[0]
    assert list(data.columns) == ["name", "age"]
    assert data.values.tolist() == [
        ["kyle", "25"],
        ["anne", "21"],
        ["john", "44"],
        ["anika", "16"],
    ]


def test_missing_header_continuation_with_conflicting_types_stays_separate():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_page_break_element(),
        make_table_element(TABLE_B_NO_HEADER, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 2


def test_page_furniture_between_tables_does_not_break_the_run():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_footer_element("Acme Corp - Confidential", page_number=1),
        make_page_break_element(),
        make_footer_element("Acme Corp - Confidential", page_number=2),
        make_table_element(TABLE_A_REPEAT_HEADER, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 1
    assert csvs[0].values.tolist() == [
        ["kyle", "25"],
        ["anne", "21"],
        ["john", "23"],
    ]


def test_image_is_emitted_as_a_file_for_the_image_plugin():
    image_bytes = b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    elements = [
        make_text_element("An image follows.", page_number=1),
        make_image_element(
            image_bytes,
            page_number=1,
            caption="A chart of sales.",
        ),
        make_text_element("The image is followed by more text.", page_number=1),
    ]
    context = make_context(filename="report.pdf")
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    # The text plugin no longer indexes images; it only emits the file (with
    # the caption + nearby text as the source description) for the image
    # plugin. So no image-derived text chunk is produced here.
    assert all("A chart of sales." not in c.text for c in chunks)

    # The bytes ride on an emitted file, not on any chunk.
    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 1
    assert emitted[0].filename == "figure_1.jpg"
    assert emitted[0].content_type == "image/jpeg"
    assert emitted[0].file_bytes == image_bytes
    assert "A chart of sales." in (emitted[0].description or "")
    assert "An image follows." in (emitted[0].description or "")


def test_image_without_extracted_bytes_emits_and_indexes_nothing():
    elements = [
        make_text_element("Before."),
        make_image_element(b"ignored"),
        make_text_element("After."),
    ]
    elements[1].metadata.image_base64 = None

    context = make_context(filename="report.docx")
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    # Only the two text chunks remain; no image chunk, no emitted image file.
    assert all("emitted_filename" not in c.metadata for c in chunks)
    assert parts.runtime.pop_emitted_files() == []


def test_table_only_document_emits_csv_without_description():
    elements = [make_table_element(TABLE_A, page_number=1)]
    context = make_context(filename="report.pdf")
    chunks, parts = run_process(context, TextPlugin(), partition_result=elements)

    assert chunks == []

    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 1
    # Nothing around the table and no source description: no description.
    assert emitted[0].description is None


def test_emitted_csv_description_carries_nearby_text():
    elements = [
        make_text_element("Sales by region for the first quarter.", page_number=1),
        make_table_element(TABLE_A, page_number=1),
        make_text_element("The figures include all departments.", page_number=1),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 1
    description = emitted[0].description
    assert "report.pdf" in description
    assert "Sales by region" in description
    assert "all departments" in description


def test_emitted_csv_description_includes_source_description():
    elements = [make_table_element(TABLE_A, page_number=1)]
    context = make_context(
        filename="report.pdf",
        source_description="Q3 sales report for the Nordics region.",
    )

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 1
    assert "Q3 sales report for the Nordics region." in emitted[0].description


def test_description_is_bounded_by_neighbouring_tables():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_text_element("Middle note between the tables.", page_number=1),
        make_table_element(TABLE_A, page_number=1),
        make_text_element("Closing note after everything.", page_number=1),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(context, TextPlugin(), partition_result=elements)

    emitted = parts.runtime.pop_emitted_files()
    assert len(emitted) == 2
    first, second = (f.description for f in emitted)

    # The first table sees nothing above and the middle note below.
    assert "Middle note" in first
    assert "Closing note" not in first
    assert "Text before" not in first

    # The second table sees the middle note above and the closing note below.
    assert "Middle note" in second
    assert "Closing note" in second


def test_ignore_images_skips_image_files_and_chunks():
    image_bytes = b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    elements = [
        make_text_element("An image follows.", page_number=1),
        make_image_element(
            image_bytes,
            page_number=1,
            caption="A chart of sales.",
        ),
        make_text_element("The image is followed by more text.", page_number=1),
    ]
    context = make_context(filename="report.pdf")

    chunks, parts = run_process(
        context,
        TextPlugin(ignore_images=True),
        partition_result=elements,
    )

    # Only the text remains (the two blocks chunk together): the figure is
    # neither indexed nor emitted.
    assert len(chunks) == 1
    assert "An image follows." in chunks[0].text
    assert "followed by more text" in chunks[0].text
    assert all("emitted_filename" not in c.metadata for c in chunks)
    assert parts.runtime.pop_emitted_files() == []


def test_ignore_images_still_separates_table_runs():
    # An ignored image produces no output, but it is still content that
    # separates two tables, so the run breaks and two CSVs are emitted.
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_image_element(b"image bytes", page_number=1),
        make_table_element(TABLE_A, page_number=2),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(
        context,
        TextPlugin(ignore_images=True),
        partition_result=elements,
    )

    csvs = emitted_csvs(parts.runtime)
    assert len(csvs) == 2
    for csv in csvs:
        assert csv.values.tolist() == [
            ["kyle", "25"],
            ["anne", "21"],
        ]


def test_ignore_tables_skips_csv_emission():
    elements = [
        make_text_element("Body text.", page_number=1),
        make_table_element(TABLE_A, page_number=1),
    ]
    context = make_context(filename="report.pdf")

    chunks, parts = run_process(
        context,
        TextPlugin(ignore_tables=True),
        partition_result=elements,
    )

    # The table is not managed: no CSV is emitted, but its text still ends
    # up in the document chunks (make_table_element uses "placeholder"). The
    # basic chunker splits on non-text element categories, so the table text
    # gets its own chunk.
    assert parts.runtime.pop_emitted_files() == []
    texts = " ".join(chunk.text for chunk in chunks)
    assert "Body text." in texts
    assert "placeholder" in texts


def partition_kwargs_for(plugin: TextPlugin, elements) -> dict:
    """Run the plugin on a stubbed partition and return the kwargs it used."""
    context = make_context(filename="report.pdf")
    registry = PluginRegistry()
    registry.register(plugin)
    parts = build_runtime(context, registry=registry)

    async def flow():
        with patch.object(text_module, "partition") as mock_partition:
            mock_partition.return_value = elements
            await registry.ingestion_process(context, parts.runtime)
        return mock_partition.call_args.kwargs

    return asyncio.run(flow())  # type: ignore


def test_ignore_images_disables_image_extraction_in_partition():
    elements = [make_text_element("Body.", page_number=1)]
    kwargs = partition_kwargs_for(TextPlugin(ignore_images=True), elements)

    assert kwargs["extract_images_in_pdf"] is False
    assert kwargs["extract_image_block_types"] is None
    assert kwargs["extract_image_block_to_payload"] is False
    # Table structure inference stays on so ignored table text is readable.
    assert kwargs["infer_table_structure"] is True


def test_default_partition_extracts_images():
    elements = [make_text_element("Body.", page_number=1)]
    kwargs = partition_kwargs_for(TextPlugin(), elements)

    assert kwargs["extract_images_in_pdf"] is True
    assert kwargs["extract_image_block_types"] == ["Image"]
    assert kwargs["extract_image_block_to_payload"] is True
    assert kwargs["infer_table_structure"] is True


def test_partition_uses_the_configured_strategy():
    elements = [make_text_element("Body.", page_number=1)]

    # The default is "fast"; an explicit strategy is passed through verbatim.
    assert partition_kwargs_for(TextPlugin(), elements)["strategy"] == "fast"
    assert (
        partition_kwargs_for(TextPlugin(strategy="hi_res"), elements)["strategy"]
        == "hi_res"
    )
    assert (
        partition_kwargs_for(TextPlugin(strategy="ocr_only"), elements)["strategy"]
        == "ocr_only"
    )


def api_partition_kwargs_for(plugin: TextPlugin, elements) -> dict:
    """Run the plugin with the API backend stubbed and return the kwargs it
    called the API with. The local partition is stubbed to fail, so the test
    also proves API mode does not run it."""
    context = make_context(filename="report.pdf")
    registry = PluginRegistry()
    registry.register(plugin)
    parts = build_runtime(context, registry=registry)

    async def flow():
        with patch.object(text_module, "_partition_via_api") as mock_api:
            mock_api.return_value = elements
            with patch.object(text_module, "partition") as mock_local:
                mock_local.side_effect = AssertionError(
                    "local partition must not run in API mode"
                )
                await registry.ingestion_process(context, parts.runtime)
        return mock_api.call_args.kwargs

    return asyncio.run(flow())  # type: ignore


def test_use_api_calls_the_hosted_api_with_the_key():
    elements = [make_text_element("Body.", page_number=1)]
    kwargs = api_partition_kwargs_for(
        TextPlugin(use_api=True, api_key="test-key"), elements
    )

    assert kwargs["api_key"] == "test-key"
    assert kwargs["api_url"] == text_module.UNSTRUCTURED_API_URL
    # The file goes out as raw bytes with its name and type...
    assert isinstance(kwargs["file"], bytes)
    assert kwargs["filename"] == "report.pdf"
    assert kwargs["content_type"] == "text/plain"
    # ...and image block extraction is on, as with the local path.
    assert kwargs["extract_image_block_types"] == ["Image"]


def test_use_api_respects_ignore_images():
    elements = [make_text_element("Body.", page_number=1)]
    kwargs = api_partition_kwargs_for(
        TextPlugin(use_api=True, api_key="test-key", ignore_images=True),
        elements,
    )

    assert kwargs["api_key"] == "test-key"
    assert kwargs["extract_image_block_types"] is None


def test_partition_via_api_runs_the_job_flow():
    # The Platform API is job-based: create a job, poll it, download the
    # output. A fake client plays all three roles.
    payload = make_text_element("hello", page_number=1).to_dict()
    captured: list = []

    class FakeJobs:
        def __init__(self):
            self.statuses = iter(["PENDING", "COMPLETED"])
            self.create_request = None
            self.download_request = None

        def create_job(self, request, retries=None):
            self.create_request = request
            assert retries is None  # one-shot: no backoff-retry on a permanent 5xx
            return SimpleNamespace(job_information=SimpleNamespace(id="job-1"))

        def get_job(self, request):
            assert request == {"job_id": "job-1"}
            return SimpleNamespace(
                job_information=SimpleNamespace(
                    status=next(self.statuses),
                    output_node_files=[SimpleNamespace(file_id="out-1")],
                )
            )

        def download_job_output(self, request):
            self.download_request = request
            return SimpleNamespace(any=[payload])

    class FakeClient:
        def __init__(self, api_key_auth, server_url):
            captured.append(self)
            self.api_key_auth = api_key_auth
            self.server_url = server_url
            self.jobs = FakeJobs()

    with (
        patch.object(text_module, "UnstructuredClient", FakeClient),
        patch.object(text_module.time, "sleep", lambda _seconds: None),
    ):
        elements = text_module._partition_via_api(
            api_key="key-1",
            api_url="http://api.test/v1",
            file=b"raw bytes",
            filename="report.pdf",
            content_type="application/pdf",
            extract_image_block_types=["Image"],
            strategy="fast",
        )

    # The output JSON comes back as real Element objects...
    assert [element.text for element in elements] == ["hello"]
    # ...the job went to the given endpoint with a Partitioner node carrying
    # the requested strategy...
    client = captured[0]
    assert client.server_url == "http://api.test/v1"
    assert client.api_key_auth == "key-1"
    node = json.loads(client.jobs.create_request.body_create_job.request_data)[
        "job_nodes"
    ][0]
    assert node["type"] == "partition"
    assert node["subtype"] == "unstructured_api"
    assert node["settings"]["strategy"] == "fast"
    assert node["settings"]["infer_table_structure"] is True
    assert node["settings"]["extract_image_block_types"] == ["Image"]
    # ...and the output was downloaded from the job's output file.
    assert client.jobs.download_request.job_id == "job-1"
    assert client.jobs.download_request.file_id == "out-1"


def test_defaults_manage_images_and_tables():
    elements = [
        make_table_element(TABLE_A, page_number=1),
        make_image_element(b"image bytes", page_number=1),
    ]
    context = make_context(filename="report.pdf")

    _, parts = run_process(
        context,
        TextPlugin(),
        partition_result=elements,
    )

    emitted = parts.runtime.pop_emitted_files()
    assert [f.filename for f in emitted] == ["figure_1.jpg", "report_table_1.csv"]


def test_rejects_files_it_does_not_accept():
    context = make_context(filename="sales.xlsx")
    registry = PluginRegistry()
    registry.register(TextPlugin())
    parts = build_runtime(context, registry=registry)

    def boom(*args, **kwargs):
        raise AssertionError("partition should not be called for rejected files")

    async def flow():
        with patch.object(text_module, "partition", side_effect=boom):
            return await registry.ingestion_process(context, parts.runtime)

    assert asyncio.run(flow()) == []
    assert parts.runtime.pop_emitted_files() == []


def test_a_textless_pdf_is_retried_with_ocr():
    context = make_context(filename="scan.pdf")
    registry = PluginRegistry()
    registry.register(TextPlugin())
    parts = build_runtime(context, registry=registry)

    async def flow():
        with patch.object(text_module, "partition") as mock_partition:
            mock_partition.side_effect = [
                [],
                [make_text_element("Scanned words.", page_number=1)],
            ]
            chunks = await registry.ingestion_process(context, parts.runtime)
        return chunks, [
            call.kwargs["strategy"] for call in mock_partition.call_args_list
        ]

    chunks, strategies = asyncio.run(flow())
    assert strategies == ["fast", "ocr_only"]
    assert "Scanned words." in " ".join(chunk.text for chunk in chunks)


def test_emitted_figures_carry_their_page():
    context = make_context(filename="report.pdf")
    registry = PluginRegistry()
    registry.register(TextPlugin())
    parts = build_runtime(context, registry=registry)
    elements = [
        make_text_element("Intro.", page_number=1),
        make_image_element(b"img", page_number=4),
    ]

    async def flow():
        with patch.object(text_module, "partition") as mock_partition:
            mock_partition.return_value = elements
            await registry.ingestion_process(context, parts.runtime)
        return parts.runtime.pop_emitted_files()

    [figure] = asyncio.run(flow())
    assert figure.metadata == {"source_page_number": 4}


def test_unmapped_pdf_glyphs_are_cleaned():
    from unstructured.documents.elements import ListItem, NarrativeText

    elements = [
        ListItem(text="(cid:127) Check soil moisture."),
        NarrativeText(text="Total (cid:3)(cid:4) 23 kg"),
        NarrativeText(text="(cid:127)"),
        NarrativeText(text="Plain text."),
    ]

    text_module._clean_glyph_tokens(elements)

    assert [e.text for e in elements] == [
        "- Check soil moisture.",
        "Total 23 kg",
        "",
        "Plain text.",
    ]


def test_a_large_plain_text_file_skips_unstructured():
    # One short line per row, like a log or an export: classifying each line
    # with Unstructured took hours for a file this size.
    lines = [f"Line {i}: the otter counted {i} pebbles." for i in range(8_000)]
    body = "\n".join(lines[:4_000]) + "\n\n" + "\n".join(lines[4_000:])
    raw = body.encode("utf-8")
    assert len(raw) > text_module.LARGE_PLAIN_TEXT_BYTES
    context = make_context(filename="big.txt", source_bytes=raw)

    chunks, _ = run_process(
        context, TextPlugin(), partition_result=AssertionError("partition was called")
    )

    joined = "\n".join(chunk.text for chunk in chunks)
    assert "Line 0: the otter counted 0 pebbles." in joined
    assert "Line 7999: the otter counted 7999 pebbles." in joined
    assert all(len(chunk.text) <= 1_500 for chunk in chunks)


def test_plain_text_elements_split_at_blank_lines_and_size():
    text = "first para\nstill first\n\n\nsecond para\n" + "\n".join(["x" * 500] * 5)

    elements = text_module._plain_text_elements(text)

    texts = [element.text for element in elements]
    assert texts[0] == "first para\nstill first"
    assert texts[1].startswith("second para")
    assert all(len(t) <= text_module._PARAGRAPH_CHARS + 501 for t in texts)
    assert "".join(texts).count("x" * 500) == 5


def test_a_small_text_file_still_uses_unstructured():
    elements = [make_text_element("Small file.", page_number=None)]
    context = make_context(filename="small.txt", source_bytes=b"Small file.")

    chunks, _ = run_process(context, TextPlugin(), partition_result=elements)

    assert [chunk.text for chunk in chunks] == ["Small file."]
