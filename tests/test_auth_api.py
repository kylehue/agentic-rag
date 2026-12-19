"""The auth endpoints: registration rules, throttling, logout and CORS."""

import asyncio

from httpx import ASGITransport, AsyncClient

from app.core.container import Backbone
from app.core.main import create_app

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
                await scenario(client)

    asyncio.run(run())


def test_register_validates_username_and_password(tmp_path):
    async def scenario(client):
        for body in (
            {"username": "al", "password": "long-enough"},
            {"username": "has space", "password": "long-enough"},
            {"username": "alice", "password": "short"},
            {"username": "alice", "password": "x" * 73},
            {"username": "alice", "password": "é" * 40},  # 80 bytes
        ):
            r = await client.post("/auth/register", json=body)
            assert r.status_code == 422, (body, r.text)
        r = await client.post(
            "/auth/register", json={"username": "alice", "password": "long-enough"}
        )
        assert r.status_code == 201, r.text

    run_app(tmp_path, scenario)


def test_registration_can_be_disabled(tmp_path):
    async def scenario(client):
        r = await client.post(
            "/auth/register", json={"username": "alice", "password": "long-enough"}
        )
        assert r.status_code == 403

    run_app(tmp_path, scenario, REGISTRATION_ENABLED=False)


def test_logout_revokes_the_cookie_token(tmp_path):
    async def scenario(client):
        await client.post(
            "/auth/register", json={"username": "alice", "password": "long-enough"}
        )
        r = await client.post(
            "/auth/login", json={"username": "alice", "password": "long-enough"}
        )
        assert r.status_code == 200
        token = client.cookies.get("auth_token")
        assert "Max-Age" in r.headers["set-cookie"]

        assert (await client.post("/auth/logout")).status_code == 200
        # Replaying the old token no longer works.
        client.cookies.set("auth_token", token)
        assert (await client.get("/auth/me")).status_code == 401

    run_app(tmp_path, scenario)


def test_repeated_failed_logins_are_throttled(tmp_path):
    async def scenario(client):
        await client.post(
            "/auth/register", json={"username": "alice", "password": "long-enough"}
        )
        for _ in range(5):
            r = await client.post(
                "/auth/login", json={"username": "alice", "password": "wrong-password"}
            )
            assert r.status_code == 401
        r = await client.post(
            "/auth/login", json={"username": "alice", "password": "long-enough"}
        )
        assert r.status_code == 429
        # Another account from the same client is unaffected.
        await client.post(
            "/auth/register", json={"username": "bob", "password": "long-enough"}
        )
        r = await client.post(
            "/auth/login", json={"username": "bob", "password": "long-enough"}
        )
        assert r.status_code == 200

    run_app(tmp_path, scenario)


def test_cors_only_allows_configured_origins(tmp_path):
    async def scenario(client):
        allowed = await client.get(
            "/health/", headers={"Origin": "http://localhost:5173"}
        )
        assert (
            allowed.headers.get("access-control-allow-origin")
            == "http://localhost:5173"
        )
        other = await client.get(
            "/health/", headers={"Origin": "http://localhost:6666"}
        )
        assert "access-control-allow-origin" not in other.headers

    run_app(tmp_path, scenario)
