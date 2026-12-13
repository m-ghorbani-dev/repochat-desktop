"""Safe SQLite discovery, inspection, and explicitly requested row deletion."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


_DATABASE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}


class DatabaseBrowserError(RuntimeError):
    """A database could not be safely inspected or changed."""


@dataclass(frozen=True, slots=True)
class DatabaseFile:
    path: Path
    size_bytes: int


@dataclass(frozen=True, slots=True)
class DatabaseObject:
    name: str
    kind: str


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    name: str
    declared_type: str
    not_null: bool
    default_value: Any
    primary_key_position: int


@dataclass(frozen=True, slots=True)
class RowIdentity:
    strategy: str
    values: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class DatabaseRow:
    values: tuple[Any, ...]
    identity: RowIdentity | None


@dataclass(frozen=True, slots=True)
class TablePage:
    object_name: str
    object_kind: str
    columns: tuple[ColumnInfo, ...]
    rows: tuple[DatabaseRow, ...]
    page_index: int
    page_size: int
    total_rows: int


class SQLiteBrowser:
    """Inspect databases under one configured data directory.

    Browsing uses SQLite URI ``mode=ro`` and query-only connections. The only
    write API is ``delete_rows``, which requires stable row identities supplied
    by a previously displayed page and performs an atomic transaction.
    """

    MAX_PAGE_SIZE = 100

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()

    def discover_databases(self) -> tuple[DatabaseFile, ...]:
        if not self.data_dir.exists() or not self.data_dir.is_dir():
            return ()
        found: list[DatabaseFile] = []
        for current, directories, filenames in os.walk(self.data_dir, followlinks=False):
            current_path = Path(current)
            safe_directories: list[str] = []
            for name in sorted(directories):
                try:
                    if (current_path / name).is_symlink():
                        continue
                except OSError:
                    # Deeply nested or otherwise unresolvable paths are skipped,
                    # never allowed to abort discovery of the whole data dir.
                    continue
                safe_directories.append(name)
            directories[:] = safe_directories
            for name in filenames:
                path = current_path / name
                try:
                    if path.suffix.lower() not in _DATABASE_SUFFIXES or path.is_symlink():
                        continue
                    safe_path = self._validated_path(path)
                    if safe_path.is_file():
                        found.append(DatabaseFile(safe_path, safe_path.stat().st_size))
                except (OSError, DatabaseBrowserError):
                    continue
        return tuple(sorted(found, key=lambda item: item.path.as_posix().casefold()))

    def list_objects(self, database_path: str | Path) -> tuple[DatabaseObject, ...]:
        with self._connection(database_path, read_only=True) as connection:
            try:
                rows = connection.execute(
                    "SELECT name, type FROM sqlite_master "
                    "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                    "ORDER BY name COLLATE NOCASE"
                ).fetchall()
            except sqlite3.Error as exc:
                raise self._read_error(exc) from exc
        return tuple(DatabaseObject(str(name), str(kind)) for name, kind in rows)

    def read_page(
        self,
        database_path: str | Path,
        object_name: str,
        *,
        page_index: int = 0,
        page_size: int = 50,
    ) -> TablePage:
        if page_index < 0:
            raise ValueError("page_index must be non-negative")
        if not 1 <= page_size <= self.MAX_PAGE_SIZE:
            raise ValueError(f"page_size must be between 1 and {self.MAX_PAGE_SIZE}")

        with self._connection(database_path, read_only=True) as connection:
            try:
                object_kind = self._object_kind(connection, object_name)
                columns = self._columns(connection, object_name)
                quoted_name = self._quote_identifier(object_name)
                total_rows = int(connection.execute(
                    f"SELECT COUNT(*) FROM {quoted_name}"
                ).fetchone()[0])

                primary_key = tuple(
                    column for column in sorted(
                        (column for column in columns if column.primary_key_position),
                        key=lambda column: column.primary_key_position,
                    )
                )
                rowid_alias = (
                    self._usable_rowid_alias(connection, object_name, columns)
                    if object_kind == "table" else None
                )
                identity_strategy = "rowid" if rowid_alias else ("primary_key" if primary_key else None)

                if rowid_alias:
                    select = f"SELECT *, {rowid_alias} AS \"__repoc_internal_rowid__\" FROM {quoted_name}"
                    order = rowid_alias
                else:
                    select = f"SELECT * FROM {quoted_name}"
                    order_columns = primary_key or columns
                    order = ", ".join(self._quote_identifier(column.name) for column in order_columns)

                query = f"{select} ORDER BY {order} LIMIT ? OFFSET ?"
                try:
                    raw_rows = connection.execute(
                        query, (page_size, page_index * page_size)
                    ).fetchall()
                except sqlite3.OperationalError as exc:
                    # Some virtual tables and unusual views reject ORDER BY;
                    # allow browsing them without claiming deletable identities.
                    if rowid_alias is None and "ORDER BY" in str(exc).upper():
                        raw_rows = connection.execute(
                            f"SELECT * FROM {quoted_name} LIMIT ? OFFSET ?",
                            (page_size, page_index * page_size),
                        ).fetchall()
                        identity_strategy = None
                    else:
                        raise
            except (sqlite3.Error, DatabaseBrowserError) as exc:
                if isinstance(exc, DatabaseBrowserError):
                    raise
                raise self._read_error(exc) from exc

        rows: list[DatabaseRow] = []
        for raw in raw_rows:
            values = tuple(raw[:len(columns)])
            if identity_strategy == "rowid":
                identity = RowIdentity("rowid", (raw[len(columns)],))
            elif identity_strategy == "primary_key":
                identity = RowIdentity(
                    "primary_key",
                    tuple(values[columns.index(column)] for column in primary_key),
                )
            else:
                identity = None
            rows.append(DatabaseRow(values, identity))

        return TablePage(
            object_name=object_name,
            object_kind=object_kind,
            columns=columns,
            rows=tuple(rows),
            page_index=page_index,
            page_size=page_size,
            total_rows=total_rows,
        )

    def delete_rows(
        self,
        database_path: str | Path,
        object_name: str,
        identities: tuple[RowIdentity, ...] | list[RowIdentity],
    ) -> int:
        """Delete selected table rows atomically; views are never writable here."""
        if not identities:
            raise ValueError("At least one row identity is required")

        unique_identities: list[RowIdentity] = []
        for identity in identities:
            if identity not in unique_identities:
                unique_identities.append(identity)

        with self._connection(database_path, read_only=False) as connection:
            try:
                connection.execute("PRAGMA foreign_keys = ON")
                object_kind = self._object_kind(connection, object_name)
                if object_kind != "table":
                    raise DatabaseBrowserError("حذف ردیف از view پشتیبانی نمی‌شود.")
                columns = self._columns(connection, object_name)
                primary_key = tuple(sorted(
                    (column for column in columns if column.primary_key_position),
                    key=lambda column: column.primary_key_position,
                ))
                rowid_alias = self._usable_rowid_alias(connection, object_name, columns)
                if rowid_alias is None and not primary_key:
                    raise DatabaseBrowserError("برای این جدول شناسهٔ یکتای قابل‌حذف پیدا نشد.")

                connection.execute("BEGIN IMMEDIATE")
                deleted = 0
                quoted_name = self._quote_identifier(object_name)
                for identity in unique_identities:
                    if identity.strategy == "rowid" and rowid_alias is not None:
                        if len(identity.values) != 1:
                            raise DatabaseBrowserError("شناسهٔ ردیف معتبر نیست.")
                        where = f"{rowid_alias} = ?"
                        parameters = identity.values
                    elif identity.strategy == "primary_key" and primary_key:
                        if len(identity.values) != len(primary_key):
                            raise DatabaseBrowserError("شناسهٔ کلید اصلی معتبر نیست.")
                        where = " AND ".join(
                            f"{self._quote_identifier(column.name)} IS ?"
                            for column in primary_key
                        )
                        parameters = identity.values
                    else:
                        raise DatabaseBrowserError("شناسهٔ ردیف با ساختار فعلی جدول سازگار نیست.")

                    cursor = connection.execute(
                        f"DELETE FROM {quoted_name} WHERE {where}", parameters
                    )
                    if cursor.rowcount != 1:
                        raise DatabaseBrowserError(
                            "ردیف تغییر کرده یا دیگر وجود ندارد؛ هیچ ردیفی حذف نشد. صفحه را تازه‌سازی کنید."
                        )
                    deleted += cursor.rowcount
                connection.commit()
                return deleted
            except (sqlite3.Error, DatabaseBrowserError) as exc:
                if connection.in_transaction:
                    connection.rollback()
                if isinstance(exc, DatabaseBrowserError):
                    raise
                raise DatabaseBrowserError(
                    f"حذف انجام نشد؛ پایگاه‌داده محدودیت یا خطای SQLite برگرداند ({type(exc).__name__})."
                ) from exc

    def _connect(self, database_path: str | Path, *, read_only: bool) -> sqlite3.Connection:
        path = self._validated_path(database_path)
        if not path.is_file():
            raise DatabaseBrowserError("فایل پایگاه‌داده پیدا نشد.")
        try:
            if read_only:
                connection = sqlite3.connect(
                    f"{path.as_uri()}?mode=ro", uri=True, timeout=5.0
                )
                connection.execute("PRAGMA query_only = ON")
            else:
                connection = sqlite3.connect(path, timeout=5.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 5000")
            return connection
        except sqlite3.Error as exc:
            raise self._read_error(exc) from exc

    @contextmanager
    def _connection(self, database_path: str | Path, *, read_only: bool) -> Iterator[sqlite3.Connection]:
        connection = self._connect(database_path, read_only=read_only)
        try:
            yield connection
        finally:
            connection.close()

    def _validated_path(self, value: str | Path) -> Path:
        candidate = Path(value).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(self.data_dir)
        except (OSError, ValueError) as exc:
            raise DatabaseBrowserError("فقط پایگاه‌های داخل پوشهٔ دادهٔ برنامه مجاز هستند.") from exc

        current = candidate.absolute()
        while current != self.data_dir and self.data_dir in current.parents:
            try:
                if current.is_symlink():
                    raise DatabaseBrowserError("مسیرهای نمادین در مرورگر پایگاه‌داده مجاز نیستند.")
            except OSError as exc:
                raise DatabaseBrowserError("مسیر پایگاه‌داده قابل بررسی نیست.") from exc
            current = current.parent
        if resolved.suffix.lower() not in _DATABASE_SUFFIXES:
            raise DatabaseBrowserError("پسوند این فایل برای SQLite پشتیبانی نمی‌شود.")
        return resolved

    @staticmethod
    def _object_kind(connection: sqlite3.Connection, object_name: str) -> str:
        row = connection.execute(
            "SELECT type FROM sqlite_master WHERE name = ? AND type IN ('table', 'view')",
            (object_name,),
        ).fetchone()
        if row is None:
            raise DatabaseBrowserError("جدول یا view انتخاب‌شده در این پایگاه‌داده وجود ندارد.")
        return str(row[0])

    @classmethod
    def _columns(cls, connection: sqlite3.Connection, object_name: str) -> tuple[ColumnInfo, ...]:
        pragma_name = cls._quote_identifier(object_name)
        rows = connection.execute(f"PRAGMA table_info({pragma_name})").fetchall()
        if not rows:
            raise DatabaseBrowserError("ساختار ستون‌های این جدول قابل خواندن نیست.")
        return tuple(
            ColumnInfo(
                name=str(row[1]),
                declared_type=str(row[2] or ""),
                not_null=bool(row[3]),
                default_value=row[4],
                primary_key_position=int(row[5]),
            )
            for row in rows
        )

    @staticmethod
    def _rowid_alias(columns: tuple[ColumnInfo, ...]) -> str | None:
        column_names = {column.name.casefold() for column in columns}
        for alias in ("_rowid_", "rowid", "oid"):
            if alias not in column_names:
                return alias
        return None

    @classmethod
    def _usable_rowid_alias(
        cls,
        connection: sqlite3.Connection,
        object_name: str,
        columns: tuple[ColumnInfo, ...],
    ) -> str | None:
        alias = cls._rowid_alias(columns)
        if alias is None:
            return None
        try:
            connection.execute(
                f"SELECT {alias} FROM {cls._quote_identifier(object_name)} LIMIT 0"
            )
        except sqlite3.OperationalError:
            # WITHOUT ROWID tables expose their declared primary key instead.
            return None
        return alias

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _read_error(exc: BaseException) -> DatabaseBrowserError:
        return DatabaseBrowserError(
            f"خواندن پایگاه‌داده ناموفق بود؛ فایل خراب، قفل یا ناسازگار است ({type(exc).__name__})."
        )
