"""The file endpoints: ownership, downloads, required chat ids and limits."""

import asyncio

from httpx import ASGITransport, AsyncClient

from app.core.container import Backbone
from app.core.main import create_app
from app.database import DOCUMENT_METADATA_TABLE_NAME

from test_profiles import _fake_build_profile, _make_settings


def run_app(tmp_path, scenario, **settings_overrides):
    async def run():
        settings = _make_settings(tmp_path)
        for key, value in settings_overrides.items():
            setattr(settings, key, value)
        backbone = Backbone(settings)
        await backbone.start()
        builder, _ = _fake_build_profile()
        app = create_app(backbone=backbone, build_profile=builder)
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                await scenario(client, backbone, tmp_path)

    asyncio.run(run())


async def login(client, username):
    await client.post(
        "/auth/register", json={"username": username, "password": "long-enough"}
    )
    r = await client.post(
        "/auth/login", json={"username": username, "password": "long-enough"}
    )
    assert r.status_code == 200


async def store_file(backbone, tmp_path, chat_id, name, content_type, data):
    path = tmp_path / "file" / f"{name}.stored"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    await backbone.sql_storage.upsert(
        DOCUMENT_METADATA_TABLE_NAME,
        [
            {
                "source_id": f"src-{name}",
                "file_path": str(path),
                "file_content_type": content_type,
                "file_filename": path.name,
                "file_orig_filename": name,
                "is_origin": True,
                "chat_id": chat_id,
            }
        ],
    )


def test_files_can_be_listed_and_downloaded_by_their_owner(tmp_path):
    async def scenario(client, backbone, tmp_path):
        await login(client, "alice")
        chat_id = (await client.post("/chats")).json()["chat_id"]
        await store_file(
            backbone, tmp_path, chat_id, "report.pdf", "application/pdf", b"%PDF-1.4"
        )
        await store_file(
            backbone, tmp_path, chat_id, "page.html", "text/html", b"<script>x</script>"
        )

        listed = await client.get(f"/rag/files?chat_id={chat_id}")
        assert {f["filename"] for f in listed.json()["files"]} == {
            "report.pdf",
            "page.html",
        }

        meta = (await client.get("/rag/files/src-report.pdf")).json()
        content = await client.get(meta["link"])
        assert content.status_code == 200
        assert content.content == b"%PDF-1.4"
        assert content.headers["content-type"] == "application/pdf"
        assert "sandbox" in content.headers["content-security-policy"]
        assert content.headers["x-content-type-options"] == "nosniff"

        html = await client.get("/rag/files/src-page.html/content?download=true")
        assert html.headers["content-type"].startswith("text/plain")
        assert html.headers["content-disposition"].startswith("attachment")

        # Another user sees nothing.
        client.cookies.clear()
        await login(client, "mallory")
        assert (await client.get("/rag/files/src-report.pdf")).status_code == 404
        assert (
            await client.get("/rag/files/src-report.pdf/content")
        ).status_code == 404
        assert (await client.get(f"/rag/files?chat_id={chat_id}")).status_code == 403

    run_app(tmp_path, scenario)


def test_reads_need_a_chat_id_and_never_create_chats(tmp_path):
    async def scenario(client, backbone, tmp_path):
        await login(client, "alice")
        for path in ("/rag/files", "/rag/ingest/jobs"):
            assert (await client.get(path)).status_code == 400
        assert (await client.get("/chats")).json() == []

    run_app(tmp_path, scenario)


def test_uploads_are_limited(tmp_path):
    async def scenario(client, backbone, tmp_path):
        await login(client, "alice")
        too_big = await client.post(
            "/rag/ingest", files=[("files", ("big.txt", b"x" * 2048, "text/plain"))]
        )
        assert too_big.status_code == 413
        too_many = await client.post(
            "/rag/ingest",
            files=[("files", (f"{n}.txt", b"x", "text/plain")) for n in range(4)],
        )
        assert too_many.status_code == 413
        assert (await client.get("/chats")).json() == []

    run_app(tmp_path, scenario, MAX_UPLOAD_BYTES=1024, MAX_UPLOAD_FILES=3)


def test_chats_get_a_title_and_can_be_renamed(tmp_path):
    async def scenario(client, backbone, tmp_path):
        await login(client, "alice")
        chat_id = (await client.post("/chats")).json()["chat_id"]
        assert (await client.get("/chats")).json()[0]["title"] is None

        await backbone.chat_service.ensure_title(
            chat_id, "  What is the\n refund   policy? "
        )
        await backbone.chat_service.ensure_title(chat_id, "a later question")
        assert (await client.get("/chats")).json()[0][
            "title"
        ] == "What is the refund policy?"

        r = await client.patch(
            f"/chats/{chat_id}", json={"title": "QA-Renamed " + "x" * 120}
        )
        assert r.status_code == 200
        assert len(r.json()["title"]) == 80 and r.json()["title"].endswith("…")
        assert (
            await client.patch(f"/chats/{chat_id}", json={"title": "   "})
        ).status_code == 422

        client.cookies.clear()
        await login(client, "mallory")
        assert (
            await client.patch(f"/chats/{chat_id}", json={"title": "x"})
        ).status_code == 403

    run_app(tmp_path, scenario)


def test_blank_and_huge_questions_are_rejected(tmp_path):
    async def scenario(client, backbone, tmp_path):
        await login(client, "alice")
        for query in ("", "   ", "x" * 8001):
            r = await client.post("/rag/answer/stream", json={"query": query})
            assert r.status_code == 422, query[:10]
        assert (await client.get("/chats")).json() == []

    run_app(tmp_path, scenario)
