import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from app.core.config import load_config
from app.core.errors import ConfigurationError, DatabaseCorruptionError, UnsupportedSchemaVersionError
from app.core.logging import JsonLogFormatter, configure_logging, log_event, request_context
from app.storage.database import check_database, initialize_database


class ConfigTests(unittest.TestCase):
    def test_defaults_and_environment_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(environ={
                "REPOCHAT_DATA_DIR": str(Path(tmp) / "app-data"),
                "REPOCHAT_LOG_LEVEL": "debug",
                "REPOCHAT_MEMORY_BUDGET_BYTES": "1048576",
            })
        self.assertTrue(config.data_dir.is_absolute())
        self.assertEqual(config.log_level, "DEBUG")
        self.assertEqual(config.memory_budget_bytes, 1048576)
        self.assertEqual(config.answer_model_id, "unsloth/Qwen3-1.7B-unsloth-bnb-4bit")
        self.assertIsNone(config.simple_model_id)
        self.assertIsNone(config.analytical_model_path)

    def test_optional_model_slot_settings_are_read_from_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(environ={
                "REPOCHAT_SIMPLE_MODEL_ID": "local/simple-model",
                "REPOCHAT_SIMPLE_MODEL_PATH": str(Path(tmp) / "simple"),
                "REPOCHAT_ANALYTICAL_MODEL_ID": "local/analysis-model",
                "REPOCHAT_ANALYTICAL_MODEL_PATH": str(Path(tmp) / "analysis"),
            })
        self.assertEqual(config.simple_model_id, "local/simple-model")
        self.assertEqual(config.simple_model_path, Path(tmp) / "simple")
        self.assertEqual(config.analytical_model_id, "local/analysis-model")
        self.assertEqual(config.analytical_model_path, Path(tmp) / "analysis")

    def test_optional_model_slot_settings_are_read_from_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            simple_path = Path(tmp) / "simple"
            analysis_path = Path(tmp) / "analysis"
            config_path = Path(tmp) / "models.toml"
            config_path.write_text(
                "[models]\n"
                'simple_model_id = "local/simple"\n'
                f'simple_model_path = "{simple_path}"\n'
                'analytical_model_id = "local/analysis"\n'
                f'analytical_model_path = "{analysis_path}"\n',
                encoding="utf-8",
            )
            config = load_config(config_path)
        self.assertEqual(config.simple_model_path, simple_path)
        self.assertEqual(config.analytical_model_path, analysis_path)

    def test_rejects_invalid_limits_and_data_file_path(self):
        with self.assertRaises(ConfigurationError):
            load_config(environ={"REPOCHAT_MAX_FILE_BYTES": "0"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "not-a-directory"
            path.write_text("x", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_config(environ={"REPOCHAT_DATA_DIR": str(path)})

    def test_rejects_malformed_toml_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "bad.toml"
            config_path.write_text("[app\n", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_config(config_path)


class DatabaseTests(unittest.TestCase):
    def test_migration_is_idempotent_and_creates_foundation_and_index_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "db" / "app.sqlite3"
            initialize_database(path)
            initialize_database(path)
            self.assertEqual(check_database(path), 10)
            with sqlite3.connect(path) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertEqual(tables, {"schema_version", "app_settings", "repositories", "repo_indexes", "chat_messages", "summary_segments", "context_cache", "workflow_jobs", "answer_cache", "workflow_batches", "workflow_events", "chat_sessions"})

    def test_rejects_future_schema_without_modifying_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "future.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE schema_version(singleton INTEGER PRIMARY KEY, version INTEGER NOT NULL)")
                connection.execute("INSERT INTO schema_version VALUES (1, 99)")
            with self.assertRaises(UnsupportedSchemaVersionError):
                initialize_database(path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT version FROM schema_version").fetchone()[0], 99)

    def test_existing_schema_v1_migrates_to_v10_without_losing_repositories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1.sqlite3"
            initialize_database(path)
            with sqlite3.connect(path) as connection:
                connection.execute("DROP TABLE repo_indexes")
                connection.execute("DROP TABLE chat_messages")
                connection.execute("DROP TABLE summary_segments")
                connection.execute("DROP TABLE context_cache")
                connection.execute("DROP TABLE workflow_jobs")
                connection.execute("DROP TABLE answer_cache")
                connection.execute("DROP TABLE workflow_batches")
                connection.execute("DROP TABLE workflow_events")
                connection.execute("DROP TABLE chat_sessions")
                connection.execute("UPDATE schema_version SET version = 1")
                connection.execute(
                    "INSERT INTO repositories(id, name, snapshot_hash, source_kind) VALUES ('r1', 'repo', 'hash', 'directory')"
                )
            initialize_database(path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT id FROM repositories").fetchone()[0], "r1")
                self.assertIn("repo_indexes", {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")})
            self.assertEqual(check_database(path), 10)

    def test_schema_v8_migration_backfills_persisted_chat_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v8.sqlite3"
            initialize_database(path)
            with sqlite3.connect(path) as connection:
                connection.execute(
                    "INSERT INTO chat_messages(id, session_id, role, content, repo_hash) VALUES ('m1', 'legacy-session', 'user', 'old question', 'repo-hash')"
                )
                connection.execute("DROP TABLE chat_sessions")
                connection.execute("DROP INDEX chat_messages_job_idx")
                connection.execute("ALTER TABLE chat_messages DROP COLUMN workflow_job_id")
                connection.execute("UPDATE schema_version SET version = 8")
            initialize_database(path)
            with sqlite3.connect(path) as connection:
                row = connection.execute(
                    "SELECT session_id, title, repo_hash FROM chat_sessions WHERE session_id = 'legacy-session'",
                ).fetchone()
            self.assertEqual(row, ("legacy-session", "گفت‌وگوی قبلی", "repo-hash"))
            self.assertEqual(check_database(path), 10)

    def test_failed_v2_migration_rolls_back_schema_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1-broken.sqlite3"
            initialize_database(path)
            with sqlite3.connect(path) as connection:
                connection.execute("UPDATE schema_version SET version = 1")
            # The table already exists, forcing CREATE TABLE repo_indexes to fail.
            with self.assertRaises(DatabaseCorruptionError):
                initialize_database(path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT version FROM schema_version").fetchone()[0], 1)

    def test_failed_migration_rolls_back_schema_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE schema_version(singleton INTEGER PRIMARY KEY, version INTEGER NOT NULL)")
                connection.execute("INSERT INTO schema_version VALUES (1, 0)")
                # Force the migration's CREATE TABLE to fail after BEGIN.
                connection.execute("CREATE TABLE app_settings(singleton INTEGER PRIMARY KEY)")
            with self.assertRaises(DatabaseCorruptionError):
                initialize_database(path)
            with sqlite3.connect(path) as connection:
                self.assertEqual(connection.execute("SELECT version FROM schema_version").fetchone()[0], 0)
                self.assertNotIn(
                    "repositories",
                    {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")},
                )

    def test_corrupt_database_fails_with_safe_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.sqlite3"
            path.write_bytes(b"not a sqlite database")
            with self.assertRaises(DatabaseCorruptionError):
                initialize_database(path)


class LoggingTests(unittest.TestCase):
    def test_logging_omits_arbitrary_prompt_and_secret_fields(self):
        stream = io.StringIO()
        logger = configure_logging("INFO", stream=stream)
        # Isolate this handler from any output produced by other tests.
        logger.handlers[0].stream = stream
        with request_context("request-123"):
            log_event(
                logger,
                "request_received",
                component="bootstrap",
                prompt="private prompt marker",
                password="private password marker",
                outcome="success",
            )
        result = stream.getvalue()
        self.assertNotIn("private prompt marker", result)
        self.assertNotIn("private password marker", result)
        parsed = json.loads(result)
        self.assertEqual(parsed["request_id"], "request-123")
        self.assertEqual(parsed["event"], "request_received")


class BootstrapTests(unittest.TestCase):
    def test_entrypoint_initializes_database_in_temporary_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "REPOCHAT_DATA_DIR": str(Path(tmp) / "runtime"),
                "USE_TF": "0",
                "USE_FLAX": "0",
            }
            result = subprocess.run(
                [sys.executable, "-m", "app"],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("foundation ready", result.stdout)
            self.assertTrue((Path(tmp) / "runtime" / "app.sqlite3").is_file())

    def test_importing_bootstrap_does_not_import_model_frameworks(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import app.main; print(any(x in sys.modules for x in ('torch', 'transformers', 'sentence_transformers')))"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
