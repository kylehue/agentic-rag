from sqlalchemy import REAL, Column, String

from app.database.base import Base


class AuthToken(Base):
    """A login session token, stored only as its SHA-256 digest."""

    __tablename__ = "__auth_tokens__"

    token_hash = Column(String, primary_key=True)
    username = Column(String, nullable=False)
    created_at = Column(REAL, nullable=False)
