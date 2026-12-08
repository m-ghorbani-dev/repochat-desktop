"""SQLite connection and initial idempotent schema migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.core.errors import DatabaseCorruptionError, StorageError, UnsupportedSchemaVersionError


CURRENT_SCHEMA_VERSION = 10


def initialize_database(database_path: str | Path) -> Path:
    """Create the initial schema atomically and return the resolved DB path."""
    path = Path(database_path).expanduser().resolve()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    except (OSError, sqlite3.Error) as exc:
        raise StorageError("Could not open the local database") from exc

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("BEGIN IMMEDIATE")
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "schema_version" not in tables:
            if tables:
                raise DatabaseCorruptionError("Database has tables but no schema version")
            connection.execute(
                "CREATE TABLE schema_version (singleton INTEGER PRIMARY KEY CHECK(singleton = 1), version INTEGER NOT NULL)"
            )
            connection.execute("INSERT INTO schema_version(singleton, version) VALUES (1, 0)")

        row = connection.execute("SELECT version FROM schema_version WHERE singleton = 1").fetchone()
        if row is None:
            raise DatabaseCorruptionError("Schema version row is missing")
        version = int(row[0])
        if version > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError("Database schema is newer than this application")
        if version < 1:
            connection.execute(
                """CREATE TABLE app_settings (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute("INSERT INTO app_settings(singleton, settings_json) VALUES (1, '{}')")
            connection.execute(
                """CREATE TABLE repositories (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    snapshot_hash TEXT NOT NULL,
                    pipeline_version TEXT NOT NULL DEFAULT 'initial',
                    source_kind TEXT NOT NULL CHECK(source_kind IN ('directory', 'zip')),
                    status TEXT NOT NULL DEFAULT 'registered',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    active_index_version TEXT,
                    UNIQUE(snapshot_hash, pipeline_version)
                )"""
            )
            connection.execute("UPDATE schema_version SET version = 1 WHERE singleton = 1")
            version = 1
        if version < 2:
            connection.execute(
                """CREATE TABLE repo_indexes (
                    id TEXT PRIMARY KEY,
                    repository_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                    snapshot_hash TEXT NOT NULL,
                    index_hash TEXT NOT NULL,
                    index_version TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_fingerprint TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL CHECK(embedding_dimension > 0),
                    chunker_config_json TEXT NOT NULL,
                    parser_version TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL CHECK(chunk_count >= 0),
                    status TEXT NOT NULL CHECK(status IN ('ready', 'stale')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(repository_id, index_hash)
                )"""
            )
            connection.execute(
                "CREATE INDEX repo_indexes_snapshot_idx ON repo_indexes(repository_id, snapshot_hash)"
            )
            connection.execute("UPDATE schema_version SET version = 2 WHERE singleton = 1")
            version = 2
        if version < 3:
            connection.execute(
                """CREATE TABLE chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    repo_hash TEXT,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'complete',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    token_estimate INTEGER CHECK(token_estimate IS NULL OR token_estimate >= 0)
                )"""
            )
            connection.execute(
                "CREATE INDEX chat_messages_session_created_idx ON chat_messages(session_id, created_at, id)"
            )
            connection.execute("UPDATE schema_version SET version = 3 WHERE singleton = 1")
            version = 3
        if version < 4:
            connection.execute(
                """CREATE TABLE summary_segments (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    source_message_ids_json TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    token_count INTEGER NOT NULL CHECK(token_count >= 0),
                    version TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'ready', 'failed', 'cancelled')),
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                "CREATE INDEX summary_segments_session_status_idx ON summary_segments(session_id, status, created_at)"
            )
            connection.execute("UPDATE schema_version SET version = 4 WHERE singleton = 1")
            version = 4
        if version < 5:
            connection.execute(
                """CREATE TABLE context_cache (
                    session_id TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(session_id, cache_key)
                )"""
            )
            connection.execute("UPDATE schema_version SET version = 5 WHERE singleton = 1")
            version = 5
        if version < 6:
            connection.execute(
                """CREATE TABLE workflow_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'cancel_requested', 'completed', 'failed', 'cancelled')),
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    error_code TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancel_requested IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute("CREATE INDEX workflow_jobs_session_idx ON workflow_jobs(session_id, created_at)")
            connection.execute(
                """CREATE TABLE answer_cache (
                    cache_key TEXT PRIMARY KEY,
                    repo_hash TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    evidence_ids_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute("UPDATE schema_version SET version = 6 WHERE singleton = 1")
            version = 6
        if version < 7:
            connection.execute(
                """CREATE TABLE workflow_batches (
                    batch_id TEXT PRIMARY KEY,
                    job_ids_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute("ALTER TABLE workflow_jobs ADD COLUMN batch_id TEXT REFERENCES workflow_batches(batch_id)")
            connection.execute("CREATE INDEX workflow_jobs_batch_idx ON workflow_jobs(batch_id, created_at)")
            connection.execute("UPDATE schema_version SET version = 7 WHERE singleton = 1")
            version = 7
        if version < 8:
            connection.execute(
                """CREATE TABLE workflow_events (
                    event_id TEXT PRIMARY KEY,
                    global_sequence INTEGER NOT NULL UNIQUE,
                    job_id TEXT NOT NULL REFERENCES workflow_jobs(job_id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL CHECK(sequence > 0),
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(job_id, sequence)
                )"""
            )
            connection.execute("CREATE INDEX workflow_events_job_idx ON workflow_events(job_id, sequence)")
            connection.execute("UPDATE schema_version SET version = 8 WHERE singleton = 1")
            version = 8
        if version < 9:
            connection.execute(
                """CREATE TABLE chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'گفت‌وگوی جدید',
                    repo_hash TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                """INSERT INTO chat_sessions(session_id, title, repo_hash, created_at, updated_at)
                   SELECT session_id, 'گفت‌وگوی قبلی', MAX(repo_hash), MIN(created_at), MAX(created_at)
                   FROM chat_messages GROUP BY session_id"""
            )
            connection.execute("CREATE INDEX chat_sessions_updated_idx ON chat_sessions(updated_at DESC)")
            connection.execute("UPDATE schema_version SET version = 9 WHERE singleton = 1")
            version = 9
        if version < 10:
            connection.execute(
                "ALTER TABLE chat_messages ADD COLUMN workflow_job_id TEXT REFERENCES workflow_jobs(job_id)"
            )
            connection.execute("CREATE INDEX chat_messages_job_idx ON chat_messages(workflow_job_id)")
            connection.execute("UPDATE schema_version SET version = 10 WHERE singleton = 1")
        connection.commit()
    except UnsupportedSchemaVersionError:
        connection.rollback()
        raise
    except DatabaseCorruptionError:
        connection.rollback()
        raise
    except sqlite3.DatabaseError as exc:
        connection.rollback()
        raise DatabaseCorruptionError("Database migration or integrity check failed") from exc
    except Exception as exc:
        connection.rollback()
        raise StorageError("Database initialization failed") from exc
    finally:
        connection.close()
    return path


def check_database(database_path: str | Path) -> int:
    """Return the current schema version or raise a safe storage error."""
    path = Path(database_path).expanduser().resolve()
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        row = connection.execute("SELECT version FROM schema_version WHERE singleton = 1").fetchone()
    except sqlite3.DatabaseError as exc:
        raise DatabaseCorruptionError("Database health check failed") from exc
    finally:
        if connection is not None:
            connection.close()
    if row is None:
        raise DatabaseCorruptionError("Schema version row is missing")
    return int(row[0])

