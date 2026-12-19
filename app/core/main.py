"""The FastAPI application factory.

`create_app()` builds the app: it constructs the shared `Backbone` (storages,
services, checkpointer, model cache) and the `ProfileRegistry` (per-chat
profiles), registers the exception handlers and CORS, and includes the routers.
The lifespan starts the schema and, on shutdown, closes the backbone. The
module-level `app` is what `run.py` and uvicorn load.
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import LoginThrottle
from app.api.auth import router as auth_router
from app.api.chats import router as chats_router
from app.api.config import router as config_router
from app.api.health import router as health_router
from app.api.rag import router as rag_router
from app.api.rag_agent import router as rag_agent_router
from app.core.config import settings
from app.core.container import Backbone
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.profiles import ProfileRegistry


def create_app(backbone: Backbone | None = None, build_profile=None) -> FastAPI:
    """Build the app. `backbone` is injectable (tests); a fresh one is created
    when omitted. `build_profile` is the chat-config -> profile factory; the
    real one is used when omitted (tests can substitute a fake that skips the
    heavy model loads)."""
    from app.core.container import build_profile as real_build_profile

    backbone = backbone or Backbone(settings)
    build_profile = build_profile or real_build_profile
    registry = ProfileRegistry(
        backbone=backbone,
        sql_storage=backbone.sql_storage,
        build_profile=build_profile,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await backbone.start()
        app.state.backbone = backbone
        app.state.registry = registry
        preload = (
            asyncio.create_task(asyncio.to_thread(backbone.preload_default_models))
            if backbone.settings.PRELOAD_MODELS
            else None
        )
        yield
        if preload is not None and not preload.done():
            preload.cancel()
        await registry.close()
        await backbone.close()

    app = FastAPI(title="RAG API", version="1.0.0", lifespan=lifespan)
    app.state.login_throttle = LoginThrottle()
    register_exception_handlers(app)

    # Sessions are cookie based, so CORS is credentialed and limited to the
    # configured origins (the dashboard).
    cors_origins = [
        origin.strip()
        for origin in backbone.settings.CORS_ORIGINS.split(",")
        if origin.strip()
    ]
    if "*" in cors_origins:
        logging.getLogger(__name__).warning(
            "CORS_ORIGINS='*' lets any origin make credentialed requests."
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(chats_router)
    app.include_router(rag_router)
    app.include_router(rag_agent_router)
    app.include_router(config_router)

    return app


configure_logging()
app = create_app()
