import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api_schemas.auth import LoginRequest, RegisterRequest, UserResponse
from app.core.config import Settings
from app.errors.auth import AuthError
from app.services.auth import AuthService

router = APIRouter(prefix="/auth", tags=["Auth"])

# The cookie that carries the session token (set at login, cleared at
# logout). HttpOnly so scripts cannot read it; SameSite=Lax so cross-site
# requests never carry it.
COOKIE_NAME = "auth_token"


class LoginThrottle:
    """Slows down password guessing: after `max_failures` failed logins for
    the same client and username within `window` seconds, further attempts
    are refused until the window moves on. In memory, so it resets on
    restart and is per process."""

    def __init__(self, max_failures: int = 5, window: float = 300.0) -> None:
        self._max_failures = max_failures
        self._window = window
        self._failures: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def _recent(self, key: tuple[str, str]) -> deque[float]:
        failures = self._failures[key]
        cutoff = time.monotonic() - self._window
        while failures and failures[0] < cutoff:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return deque()
        return failures

    def blocked(self, key: tuple[str, str]) -> bool:
        return len(self._recent(key)) >= self._max_failures

    def failed(self, key: tuple[str, str]) -> None:
        self._failures[key].append(time.monotonic())

    def succeeded(self, key: tuple[str, str]) -> None:
        self._failures.pop(key, None)


def _settings(request: Request) -> Settings:
    return request.app.state.backbone.settings


def _auth_service(request: Request) -> AuthService:
    """The shared auth service, from `app.state` (set by the lifespan). A
    local dependency so this module does not import from the app's
    dependencies module (which imports `require_user` from here)."""
    return request.app.state.backbone.auth_service


def _throttle(request: Request) -> LoginThrottle:
    throttle = getattr(request.app.state, "login_throttle", None)
    if throttle is None:
        throttle = request.app.state.login_throttle = LoginThrottle()
    return throttle


def _set_session_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="lax",
        secure=settings.SESSION_COOKIE_SECURE,
        max_age=int(settings.SESSION_TTL_SECONDS),
        path="/",
    )


async def require_user(
    request: Request,
    auth_service: AuthService = Depends(_auth_service),
) -> str:
    """The authenticated username, from the session cookie.

    The single seam between the auth domain and the rest of the API: other
    routers depend on this, never on the auth service directly.
    """
    token = request.cookies.get(COOKIE_NAME, "")
    username = await auth_service.verify_token(token)
    if username is None:
        raise HTTPException(status_code=401, detail="Missing or invalid session.")
    return username


@router.post("/register", status_code=201)
async def register(
    request: Request,
    body: RegisterRequest,
    auth_service: AuthService = Depends(_auth_service),
):
    if not _settings(request).REGISTRATION_ENABLED:
        raise HTTPException(status_code=403, detail="Registration is disabled.")
    await auth_service.register(body.username, body.password)
    return UserResponse(username=body.username)


@router.post("/login")
async def login(
    request: Request,
    response: Response,
    body: LoginRequest,
    auth_service: AuthService = Depends(_auth_service),
):
    throttle = _throttle(request)
    key = (request.client.host if request.client else "", body.username)
    if throttle.blocked(key):
        raise HTTPException(
            status_code=429,
            detail="Too many failed logins. Try again in a few minutes.",
        )
    try:
        token = await auth_service.login(body.username, body.password)
    except AuthError:
        throttle.failed(key)
        raise
    throttle.succeeded(key)
    _set_session_cookie(response, token, _settings(request))
    return UserResponse(username=body.username)


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    auth_service: AuthService = Depends(_auth_service),
):
    # Idempotent and unauthenticated: revokes the session the cookie carries
    # (if any) and clears the cookie.
    await auth_service.logout(request.cookies.get(COOKIE_NAME, ""))
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"detail": "Logged out."}


@router.get("/me")
async def me(user: str = Depends(require_user)):
    return UserResponse(username=user)
