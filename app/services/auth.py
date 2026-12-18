import asyncio
import hashlib
import secrets
import time

import bcrypt
from sqlalchemy.exc import IntegrityError

from app.database import AUTH_TOKENS_TABLE_NAME, USERS_TABLE_NAME
from app.errors.auth import AuthError, UserExistsError
from app.store_sql.base import SqlStorage

# bcrypt only reads the first 72 bytes of a password (and bcrypt>=5 refuses
# longer input), so longer passwords are rejected at registration.
MAX_PASSWORD_BYTES = 72

DEFAULT_SESSION_TTL_SECONDS = 30 * 24 * 3600


class AuthService:
    """Simple username/password authentication.

    Decoupled from the RAG services: it only needs SQL storage. Passwords are
    bcrypt hashes. Session tokens are 256-bit random values, so they are
    stored as a SHA-256 digest: a slow hash adds nothing for a value that
    can't be guessed, and a digest can be looked up directly on every request.
    """

    def __init__(
        self,
        *,
        sql_storage: SqlStorage,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
    ) -> None:
        self._sql_storage = sql_storage
        self._session_ttl_seconds = session_ttl_seconds

    async def register(self, username: str, password: str) -> None:
        if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise ValueError(f"Password is longer than {MAX_PASSWORD_BYTES} bytes.")
        existing = await self._sql_storage.get(
            USERS_TABLE_NAME,
            condition=lambda t: t.c.username == username,
        )
        if existing is not None:
            raise UserExistsError(username)

        password_hash = await asyncio.to_thread(self._hash_password, password)
        try:
            await self._sql_storage.upsert(
                USERS_TABLE_NAME,
                [
                    {
                        "username": username,
                        "password_hash": password_hash,
                        "created_at": time.time(),
                    }
                ],
            )
        except IntegrityError as exc:
            # Two registrations for the same name raced past the check above.
            raise UserExistsError(username) from exc

    async def login(self, username: str, password: str) -> str:
        """Verify the credentials and return a new session token."""
        user = await self._sql_storage.get(
            USERS_TABLE_NAME,
            condition=lambda t: t.c.username == username,
        )
        if user is None or not await asyncio.to_thread(
            self._verify_password, password, user["password_hash"]
        ):
            raise AuthError()

        token = secrets.token_urlsafe(32)
        await self._sql_storage.upsert(
            AUTH_TOKENS_TABLE_NAME,
            [
                {
                    "token_hash": self._hash_token(token),
                    "username": username,
                    "created_at": time.time(),
                }
            ],
        )
        return token

    async def verify_token(self, token: str) -> str | None:
        """The username a token belongs to, or None when it is unknown or
        expired (an expired session is deleted on sight)."""
        if not token:
            return None
        token_hash = self._hash_token(token)
        row = await self._sql_storage.get(
            AUTH_TOKENS_TABLE_NAME,
            condition=lambda t: t.c.token_hash == token_hash,
        )
        if row is None:
            return None
        if time.time() - row["created_at"] > self._session_ttl_seconds:
            await self.logout(token)
            return None
        return row["username"]

    async def logout(self, token: str) -> None:
        """Revoke a session token (a no-op for an unknown one)."""
        if not token:
            return
        token_hash = self._hash_token(token)
        await self._sql_storage.delete(
            AUTH_TOKENS_TABLE_NAME,
            condition=lambda t: t.c.token_hash == token_hash,
        )

    @staticmethod
    def _hash_password(password: str) -> str:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode(
            "ascii"
        )

    @staticmethod
    def _verify_password(password: str, password_hash: str) -> bool:
        try:
            return bcrypt.checkpw(
                password.encode("utf-8"), password_hash.encode("ascii")
            )
        except ValueError:
            return False

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
