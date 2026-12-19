from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import MetaData, Table, delete, event, select, text, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import NoSuchTableError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)

from app.database import Base
from app.store_sql.base import ConditionBuilder, SqlStorage


def _configure_connection(dbapi_connection, connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def _create_fts(conn, table_name: str) -> None:
    """Create a table's external-content FTS5 index and the triggers that
    keep it in sync. The index is rebuilt only when it is first created
    (to pick up rows that existed before it); after that, the triggers keep
    it current, so searches never rebuild it."""
    fts_table = f"{table_name}_fts"
    exists = conn.execute(
        text("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = :name"),
        {"name": fts_table},
    ).first()
    if exists is not None:
        return

    conn.execute(text(f"""
        CREATE VIRTUAL TABLE "{fts_table}"
        USING fts5(text, content="{table_name}", content_rowid="id")
        """))
    conn.execute(text(f"""
        CREATE TRIGGER IF NOT EXISTS "{fts_table}_ai"
        AFTER INSERT ON "{table_name}"
        BEGIN
            INSERT INTO "{fts_table}"(rowid, text) VALUES (new.id, new.text);
        END
        """))
    conn.execute(text(f"""
        CREATE TRIGGER IF NOT EXISTS "{fts_table}_ad"
        AFTER DELETE ON "{table_name}"
        BEGIN
            INSERT INTO "{fts_table}"("{fts_table}", rowid, text)
            VALUES ('delete', old.id, old.text);
        END
        """))
    conn.execute(text(f"""
        CREATE TRIGGER IF NOT EXISTS "{fts_table}_au"
        AFTER UPDATE OF text ON "{table_name}"
        BEGIN
            INSERT INTO "{fts_table}"("{fts_table}", rowid, text)
            VALUES ('delete', old.id, old.text);
            INSERT INTO "{fts_table}"(rowid, text) VALUES (new.id, new.text);
        END
        """))
    conn.execute(
        text(f"""INSERT INTO "{fts_table}"("{fts_table}") VALUES ('rebuild')""")
    )


def _fts_query(value: str) -> str:
    tokens = re.findall(r"\w+", value, flags=re.UNICODE)

    if not tokens:
        return ""

    quoted_tokens = []

    for token in tokens:
        escaped = token.replace('"', '""')
        quoted_tokens.append(f'"{escaped}"')

    return " OR ".join(quoted_tokens)


class LocalSqlStorage(SqlStorage):
    """SQLite-backed SQL storage using one local database."""

    DB_FILENAME = "database.db"

    def __init__(
        self,
        storage_dir: str | Path,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        database_path = self.storage_dir / self.DB_FILENAME

        self._engine: AsyncEngine = create_async_engine(
            f"sqlite+aiosqlite:///{database_path}",
            connect_args={"timeout": 30},
            pool_pre_ping=True,
        )
        # WAL lets reads run while a write is in progress (searches during an
        # ingest), instead of every reader waiting on the writer.
        event.listen(self._engine.sync_engine, "connect", _configure_connection)

        # Reflected tables, by name. Reflection costs several PRAGMA queries,
        # so it is done once per table instead of on every call.
        self._tables: dict[str, Table] = {}
        self._metadata = MetaData()
        # Tables whose FTS index is known to exist.
        self._fts_ready: set[str] = set()

        self._session_factory = async_sessionmaker(
            self._engine,
            expire_on_commit=False,
        )

    @staticmethod
    def _validate_identifier(
        value: str,
        *,
        name: str,
    ) -> None:
        if not value:
            raise ValueError(f"{name} cannot be empty.")

        if len(value) > 255:
            raise ValueError(f"{name} is too long.")

        if not (value[0].isalpha() or value[0] == "_"):
            raise ValueError(f"Invalid {name}: {value!r}")

        if not all(char.isalnum() or char == "_" for char in value):
            raise ValueError(f"Invalid {name}: {value!r}")

    def _validate_table_name(self, table_name: str) -> None:
        self._validate_identifier(
            table_name,
            name="table name",
        )

    async def _load_table(self, table_name: str) -> Table:
        """Reflect an existing table from SQLite (cached)."""

        self._validate_table_name(table_name)
        cached = self._tables.get(table_name)
        if cached is not None:
            return cached

        async with self._engine.connect() as conn:

            def load(sync_conn) -> Table:
                return Table(
                    table_name,
                    self._metadata,
                    autoload_with=sync_conn,
                    extend_existing=True,
                )

            try:
                table = await conn.run_sync(load)
            except NoSuchTableError as exc:
                raise ValueError(f"Table {table_name!r} does not exist.") from exc
        self._tables[table_name] = table
        return table

    async def _ensure_fts_table(self, table_name: str) -> None:
        """Make sure the FTS5 index for a table exists (once per process).

        `create_tables` sets it up for the app's text tables; this covers any
        other table `search` is called on.
        """
        if table_name in self._fts_ready:
            return
        self._validate_table_name(table_name)
        table = await self._load_table(table_name)
        if "id" not in table.c:
            raise ValueError(
                f"Table {table_name!r} must have an 'id' column to use FTS5."
            )
        if "text" not in table.c:
            raise ValueError(
                f"Table {table_name!r} must have a 'text' column to use FTS5."
            )
        async with self._engine.begin() as conn:
            await conn.run_sync(lambda sync_conn: _create_fts(sync_conn, table_name))
        self._fts_ready.add(table_name)

    async def close(self) -> None:
        await self._engine.dispose()

    def get_sql_dialect(self) -> str:
        return "SQLite"

    async def get_table(self, table_name: str) -> Table:
        return await self._load_table(table_name)

    async def create_tables(self) -> None:
        """Create every table defined on the database base, if it is absent.

        The schema is owned by the ORM models in app.database; this applies
        it. New tables are created whole; for tables that already exist, any
        missing *nullable* column and any missing index is added in place (a
        schema addition, like a new optional chunk column), so an existing
        database picks it up without a wipe. Non-nullable or primary-key
        columns are never added in place. Tables with `id` and `text` columns
        also get their full-text index.
        """
        async with self._engine.begin() as conn:
            await conn.run_sync(self._create_and_migrate)
        self._tables.clear()
        self._metadata = MetaData()
        for table in Base.metadata.sorted_tables:
            if "id" in table.c and "text" in table.c:
                self._fts_ready.add(table.name)

    def _create_and_migrate(self, conn) -> None:
        from sqlalchemy import inspect as sa_inspect

        Base.metadata.create_all(conn)
        inspector = sa_inspect(conn)
        for table in Base.metadata.sorted_tables:
            try:
                existing = {c["name"] for c in inspector.get_columns(table.name)}
            except NoSuchTableError:
                continue  # just created by create_all, already whole
            for column in table.columns:
                if column.name in existing or column.primary_key:
                    continue
                if not column.nullable:
                    continue
                coltype = column.type.compile(dialect=conn.dialect)
                conn.execute(
                    text(
                        f'ALTER TABLE "{table.name}" '
                        f'ADD COLUMN "{column.name}" {coltype}'
                    )
                )
        for table in Base.metadata.sorted_tables:
            for index in table.indexes:
                index.create(conn, checkfirst=True)
            if "id" in table.c and "text" in table.c:
                _create_fts(conn, table.name)

    async def _upsert_statement(
        self,
        table_name: str,
        rows: Sequence[dict[str, Any]],
        conflict_columns: Sequence[str],
    ):
        table = await self._load_table(table_name)

        table_columns = {column.name for column in table.columns}

        for column in conflict_columns:
            if column not in table_columns:
                raise ValueError(f"Unknown conflict column: {column!r}")

        for row in rows:
            unknown = set(row) - table_columns

            if unknown:
                raise ValueError(f"Unknown columns: {sorted(unknown)}")

        statement = insert(table).values(list(rows))

        if conflict_columns:
            update_columns = {
                column.name: statement.excluded[column.name]
                for column in table.columns
                if column.name not in conflict_columns
            }

            if update_columns:
                statement = statement.on_conflict_do_update(
                    index_elements=list(conflict_columns),
                    set_=update_columns,
                )
            else:
                statement = statement.on_conflict_do_nothing(
                    index_elements=list(conflict_columns),
                )
        return statement

    async def upsert(
        self,
        table_name: str,
        rows: Sequence[dict[str, Any]],
        conflict_columns: Sequence[str] = (),
    ) -> None:
        if not rows:
            return
        await self.upsert_batches([(table_name, rows, conflict_columns)])

    async def upsert_batches(
        self,
        batches: Sequence[tuple[str, Sequence[dict[str, Any]], Sequence[str]]],
    ) -> None:
        statements = [
            await self._upsert_statement(table_name, rows, conflict_columns)
            for table_name, rows, conflict_columns in batches
            if rows
        ]
        if not statements:
            return
        async with self._session_factory() as session:
            async with session.begin():
                for statement in statements:
                    await session.execute(statement)

    async def get(
        self,
        table_name: str,
        condition: ConditionBuilder,
    ) -> dict[str, Any] | None:
        if condition is None:
            raise ValueError("Get requires a condition.")

        table = await self.get_table(table_name)

        statement = select(table).where(condition(table)).limit(1)

        async with self._session_factory() as session:
            result = await session.execute(statement)

            row = result.mappings().first()

            if row is None:
                return None

            return dict(row)

    async def get_all(
        self,
        table_name: str,
        condition: ConditionBuilder | None = None,
        limit: int | None = None,
    ) -> Sequence[dict[str, Any]]:
        table = await self.get_table(table_name)

        if limit is not None and limit <= 0:
            return []

        statement = select(table)

        if condition is not None:
            statement = statement.where(condition(table))

        if limit is not None:
            statement = statement.limit(limit)

        async with self._session_factory() as session:
            result = await session.execute(statement)

            return [dict(row) for row in result.mappings()]

    async def update(
        self,
        table_name: str,
        values: dict[str, Any],
        condition: ConditionBuilder,
    ) -> int:
        table = await self.get_table(table_name)
        unknown = set(values) - {column.name for column in table.columns}
        if unknown:
            raise ValueError(f"Unknown columns: {sorted(unknown)}")
        statement = update(table).where(condition(table)).values(**values)
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(statement)
                return result.rowcount or 0

    async def delete(
        self,
        table_name: str,
        condition: ConditionBuilder,
    ) -> bool:
        table = await self.get_table(table_name)

        statement = delete(table).where(condition(table)).returning(next(iter(table.c)))

        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(statement)
                return result.first() is not None

    async def query(
        self,
        sql_query: str,
        limit: int | None,
    ) -> Sequence[dict[str, Any]]:
        query = sql_query.strip()

        if not query:
            raise ValueError("SQL query cannot be empty.")

        if not query.lower().startswith("select"):
            raise ValueError("Only SELECT statements are allowed.")

        if ";" in query.rstrip(";"):
            raise ValueError("Multiple SQL statements are not allowed.")

        statement = text(query)

        async with self._session_factory() as session:
            result = await session.execute(statement)

            if limit is None:
                rows = result.mappings().all()
            else:
                rows = result.mappings().fetchmany(limit)

            return [dict(row) for row in rows]

    async def search(
        self,
        table_name: str,
        search_query: str,
        limit: int | None,
        condition: ConditionBuilder | None = None,
    ) -> Sequence[dict[str, Any]]:
        self._validate_table_name(table_name)

        if not search_query.strip():
            return []

        if limit is not None and limit <= 0:
            return []

        fts_query = _fts_query(search_query)

        if not fts_query:
            return []

        await self._ensure_fts_table(table_name)

        fts_table = f"{table_name}_fts"
        limit_clause = "" if limit is None else "LIMIT :limit"

        condition_clause = ""
        if condition is not None:
            # Rendered with literal binds: SQLAlchemy quotes the values, and
            # the conditions in use are system-generated column filters.
            table = await self._load_table(table_name)
            rendered = condition(table).compile(
                dialect=self._engine.dialect,
                compile_kwargs={"literal_binds": True},
            )
            condition_clause = f"AND {rendered}"

        # The table is referenced by its real name (not an alias) so that
        # the compiled condition, which is built against the real table,
        # resolves against this query.
        statement = text(f"""
            SELECT "{table_name}".*
            FROM "{table_name}"
            JOIN "{fts_table}" AS fts
                ON "{table_name}".id = fts.rowid
            WHERE "{fts_table}" MATCH :query
            {condition_clause}
            ORDER BY bm25("{fts_table}")
            {limit_clause}
            """)

        parameters: dict[str, Any] = {
            "query": fts_query,
        }

        if limit is not None:
            parameters["limit"] = limit

        async with self._session_factory() as session:
            result = await session.execute(
                statement,
                parameters,
            )

            return [dict(row) for row in result.mappings()]
