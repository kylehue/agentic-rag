from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import ColumnElement, Table

ConditionBuilder = Callable[[Table], ColumnElement[bool]]


class SqlStorage(ABC):
    @abstractmethod
    def get_sql_dialect(self) -> str:
        """Returns the SQL dialect used for queries. Used for LLM SQL query generation."""

    @abstractmethod
    async def close(self) -> None:
        """Close the database connection pool."""

    @abstractmethod
    async def get_table(self, table_name: str) -> Table:
        """Load the existing table in SQL Alchemy format."""

    @abstractmethod
    async def create_tables(self) -> None:
        """Create the database schema (all tables, if they do not exist yet)."""

    @abstractmethod
    async def upsert(
        self,
        table_name: str,
        rows: Sequence[dict[str, Any]],
        conflict_columns: Sequence[str] = (),
    ) -> None:
        """Insert (or update) rows to a database table."""

    async def upsert_batches(
        self,
        batches: Sequence[tuple[str, Sequence[dict[str, Any]], Sequence[str]]],
    ) -> None:
        """Upsert several (table, rows, conflict_columns) batches. Backends
        that support it do this in one transaction (all or nothing); this
        default runs them one after another."""
        for table_name, rows, conflict_columns in batches:
            await self.upsert(table_name, rows, conflict_columns)

    @abstractmethod
    async def get(
        self,
        table_name: str,
        condition: ConditionBuilder,
    ) -> dict[str, Any] | None:
        """Get the first row matching the condition."""

    @abstractmethod
    async def get_all(
        self,
        table_name: str,
        condition: ConditionBuilder | None = None,
        limit: int | None = None,
    ) -> Sequence[dict[str, Any]]:
        """Get rows matching the condition."""

    @abstractmethod
    async def update(
        self,
        table_name: str,
        values: dict[str, Any],
        condition: ConditionBuilder,
    ) -> int:
        """Set `values` on the rows matching the condition. Returns how many
        rows changed."""

    @abstractmethod
    async def delete(
        self,
        table_name: str,
        condition: ConditionBuilder,
    ) -> bool:
        """Delete rows matching the condition."""

    @abstractmethod
    async def query(
        self,
        sql_query: str,
        limit: int | None,
    ) -> Sequence[dict[str, Any]]:
        """Run a SELECT on the application database. Returns row results.

        Not a sandbox: never pass it SQL written by a model or a user (the
        agent's SQL tools run on throw-away snapshots instead)."""

    @abstractmethod
    async def search(
        self,
        table_name: str,
        search_query: str,
        limit: int | None,
        condition: ConditionBuilder | None = None,
    ) -> Sequence[dict[str, Any]]:
        """
        Search a database table using FTS5
        Returns row results sorted by most relevant to least relevant.
        `condition`, when given, further restricts the matched rows
        (the same condition builder as get/get_all).
        """
