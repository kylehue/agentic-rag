import openai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.logging import redact
from app.errors.agent import AgentRunError, ChatBusyError, describe_run_error
from app.errors.auth import AuthError, UserExistsError
from app.errors.chat import ChatForbiddenError, ChatNotFoundError
from app.errors.config import ConfigConflictError, ConfigError
from app.errors.document import DocumentNotFoundError, InvalidDocumentError


def register_exception_handlers(app: FastAPI):
    @app.exception_handler(DocumentNotFoundError)
    async def document_not_found_handler(
        request: Request,
        exc: DocumentNotFoundError,
    ):
        return JSONResponse(
            status_code=404,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(InvalidDocumentError)
    async def invalid_document_handler(
        request: Request,
        exc: InvalidDocumentError,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(UserExistsError)
    async def user_exists_handler(
        request: Request,
        exc: UserExistsError,
    ):
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(AuthError)
    async def auth_error_handler(
        request: Request,
        exc: AuthError,
    ):
        return JSONResponse(
            status_code=401,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(ChatNotFoundError)
    async def chat_not_found_handler(
        request: Request,
        exc: ChatNotFoundError,
    ):
        return JSONResponse(
            status_code=404,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(ChatForbiddenError)
    async def chat_forbidden_handler(
        request: Request,
        exc: ChatForbiddenError,
    ):
        return JSONResponse(
            status_code=403,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(ConfigConflictError)
    async def config_conflict_handler(
        request: Request,
        exc: ConfigConflictError,
    ):
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(ConfigError)
    async def config_error_handler(
        request: Request,
        exc: ConfigError,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(ChatBusyError)
    async def chat_busy_handler(
        request: Request,
        exc: ChatBusyError,
    ):
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
            },
        )

    @app.exception_handler(openai.APIError)
    async def llm_provider_error_handler(
        request: Request,
        exc: openai.APIError,
    ):
        return JSONResponse(
            status_code=502,
            content={"detail": redact(describe_run_error(exc))},
        )

    @app.exception_handler(AgentRunError)
    async def agent_run_error_handler(
        request: Request,
        exc: AgentRunError,
    ):
        return JSONResponse(
            status_code=502,
            content={
                "detail": str(exc),
            },
        )
