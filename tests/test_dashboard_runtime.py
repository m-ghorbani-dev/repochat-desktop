import tempfile
import unittest
import json
import sqlite3
import zipfile
from dataclasses import replace
from pathlib import Path
import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.core.errors import IndexingError, RetrievalError, StorageError
from app.indexing.builder import _make_local_embedder
from app.storage.database import check_database
from app.ui.repoc_dashboard.runtime import RepoChatRuntime, _snapshot_layout
from app.ui.repoc_dashboard.window import RepoChatWindow


def fake_embedder():
    return SimpleNamespace(
        dimension=4, model_name="fake-e5", embed_documents=lambda documents: [[1, 0, 0, 0] for _ in documents],
        embed_query=lambda _: [1, 0, 0, 0],
    )


class DashboardRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def test_composition_starts_without_loading_either_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                AppConfig(),
                project_root=root,
                data_dir=root / "data",
                answer_model_path=root / "missing-chat-model",
                embedding_model_path=root / "missing-embedding-model",
            )
            runtime = RepoChatRuntime(config, embedder_factory=lambda _config: self.fail("embedder loaded at startup"))
            window = None
            try:
                self.assertEqual(check_database(config.database_path), 10)
                self.assertEqual(runtime.list_repositories(), [])
                self.assertIsNone(runtime._embedder._instance)
                self.assertEqual(runtime.model_slots.to_dict()["simple"]["model_path"], str(root / "missing-chat-model"))
                session = runtime.create_session()
                runtime.memory.add_message(session.session_id, "user", "<b>این متن باید ساده باشد</b>")
                self.assertEqual(runtime.memory.list_sessions()[0].session_id, session.session_id)
                other = runtime.create_session(title="گفت‌وگوی دیگر")
                window = RepoChatWindow(runtime)
                self.assertEqual(window.tabs.count(), 4)
                window.show()
                self.qt_app.processEvents()
                self.assertTrue(window.isVisible())
                self.assertIn(session.session_id, [item.session_id for item in runtime.memory.list_sessions()])
                window.workbench.refresh_sessions(session.session_id)
                self.assertIn("<b>این متن باید ساده باشد</b>", window.workbench.history.toPlainText())
                window.workbench.refresh_sessions(session.session_id)
                window.workbench.refresh_sessions()
                self.assertEqual(window.workbench.session.currentData().session_id, session.session_id)
                self.assertNotEqual(other.session_id, session.session_id)
            finally:
                if window is not None:
                    window.close()
                    self.qt_app.processEvents()
                runtime.close()

    def test_cpu_embedding_placement_keeps_default_e5_calibration_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = replace(AppConfig(), data_dir=Path(tmp) / "data")
            runtime = RepoChatRuntime(config, embedding_device="cpu")
            indexes = runtime.indexes
            runtime.indexes = SimpleNamespace(
                active=SimpleNamespace(
                    repository_id="repository",
                    manifest={"snapshot_hash": "snapshot-for-test"},
                ),
            )
            try:
                with patch(
                    "app.ui.repoc_dashboard.runtime.RetrievalService",
                    side_effect=lambda _active, _embedder, **kwargs: SimpleNamespace(**kwargs),
                ):
                    service = runtime._retrieval_for_snapshot_locked("snapshot-for-test")
                self.assertIs(runtime._embedder_factory, _make_local_embedder)
                self.assertEqual(
                    service.config.evidence_threshold_version,
                    "repochat-p09-validation-e5-v1",
                )
            finally:
                runtime.indexes = indexes
                runtime.close()

    def test_snapshot_layout_comes_from_verified_manifest_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            snapshot = data_dir / "repositories" / "repo-1" / "snapshot-1"
            snapshot.mkdir(parents=True)
            (snapshot / "manifest.json").write_text(json.dumps({
                "repository_id": "repo-1",
                "snapshot_hash": "snapshot-1",
                "files": [
                    {"path": "src/main.py", "status": "accepted"},
                    {"path": "docs/guide.md", "status": "accepted"},
                    {"path": "excluded/private.txt", "status": "excluded"},
                    {"path": "README.md", "status": "accepted"},
                ],
            }), encoding="utf-8")
            directories, citation_path = _snapshot_layout(
                replace(AppConfig(), project_root=root, data_dir=data_dir), "repo-1", "snapshot-1"
            )
            self.assertEqual(directories, ("docs", "src"))
            self.assertEqual(citation_path, "data/repositories/repo-1/snapshot-1/manifest.json")

    def test_local_model_and_index_settings_persist_without_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                AppConfig(), project_root=root, data_dir=root / "data",
                simple_model_id="toml-simple", simple_model_path=root / "toml-simple",
            )
            model_path = root / "small-local-model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            runtime = RepoChatRuntime(config)
            runtime.update_local_settings(
                simple_model_path=model_path,
                analytical_model_path=None,
                memory_budget_bytes=2 * 1024**3,
            )
            runtime.close()

            reopened = RepoChatRuntime(config)
            try:
                self.assertEqual(reopened.config.simple_model_path, model_path)
                self.assertEqual(reopened.config.simple_model_id, model_path.name)
                self.assertEqual(reopened.config.memory_budget_bytes, 2 * 1024**3)
                self.assertEqual(reopened.model_slots.to_dict()["simple"]["model_path"], str(model_path))
                reopened.update_local_settings(
                    simple_model_path=None,
                    analytical_model_path=None,
                    memory_budget_bytes=2 * 1024**3,
                )
            finally:
                reopened.close()

            cleared = RepoChatRuntime(config)
            try:
                self.assertIsNone(cleared.config.simple_model_path)
                self.assertIsNone(cleared.config.simple_model_id)
            finally:
                cleared.close()

    def test_restart_releases_interrupted_jobs_and_respects_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = replace(AppConfig(), data_dir=Path(tmp) / "data")
            runtime = RepoChatRuntime(config)
            session = runtime.create_session(repo_hash="snapshot-a")
            for status in ("queued", "running", "cancel_requested"):
                runtime.engine.jobs.create(status, session.session_id, {
                    "session_id": session.session_id, "repo_hash": "snapshot-a", "question": "test",
                })
                runtime.engine.jobs.transition(status, status=status)
            with self.assertRaises(StorageError):
                RepoChatRuntime(config)
            self.assertTrue(runtime.has_active_jobs())
            runtime.close()

            reopened = RepoChatRuntime(config)
            try:
                self.assertFalse(reopened.has_active_jobs())
                self.assertEqual(reopened.engine.status("queued").error_code, "workflow_interrupted")
                self.assertEqual(reopened.engine.status("running").status, "failed")
                self.assertEqual(reopened.engine.status("cancel_requested").status, "cancelled")
                with self.assertRaises(ValueError):
                    reopened.submit_question(session.session_id, "snapshot-b", "What changed?")
                self.assertEqual(reopened.memory.list_sessions()[0].repo_hash, "snapshot-a")
            finally:
                reopened.close()

    def test_corrupt_index_stops_appearing_ready_and_reimport_repairs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "README.md").write_text("Search returns the matching chunks.", encoding="utf-8")
            config = replace(AppConfig(), data_dir=root / "data")
            runtime = RepoChatRuntime(config, embedder_factory=lambda _: fake_embedder())
            try:
                imported = runtime.import_repository(source)
                (imported.extraction.output_path / "documents.jsonl").write_bytes(b"")
                (imported.index.index_path / "vectors.f32").write_bytes(b"")
                self.assertIsNone(runtime.list_repositories()[0]["artifact_path"])
                self.assertIsNone(runtime.indexes.active)
                repaired = runtime.import_repository(source)
                self.assertFalse(repaired.extraction.reused)
                self.assertFalse(repaired.index.reused)
                self.assertEqual(repaired.index.chunk_count, 1)
            finally:
                runtime.close()

    def test_empty_import_keeps_active_repository_and_flat_zip_updates_source_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "README.md").write_text("Search returns the matching chunks.", encoding="utf-8")
            archive = root / "flat.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.write(source / "README.md", "README.md")
            empty = root / "empty"
            empty.mkdir()
            runtime = RepoChatRuntime(replace(AppConfig(), data_dir=root / "data"), embedder_factory=lambda _: fake_embedder())
            try:
                folder = runtime.import_repository(source)
                archived = runtime.import_repository(archive)
                self.assertEqual(folder.ingest.snapshot_hash, archived.ingest.snapshot_hash)
                self.assertTrue(archived.index.reused)
                self.assertEqual(runtime.list_repositories()[0]["source_kind"], "zip")
                active = runtime.indexes.active
                self.assertEqual(runtime.import_repository(empty).index.chunk_count, 0)
                self.assertIs(runtime.indexes.active, active)
                rows = {item["name"]: item for item in runtime.list_repositories()}
                self.assertIsNone(rows["empty"]["artifact_path"])
            finally:
                runtime.close()

    def test_local_checkpoint_is_shared_and_same_dimension_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "README.md").write_text("Search returns the matching chunks.", encoding="utf-8")
            model = root / "model"
            model.mkdir()
            weights = model / "weights"
            weights.write_bytes(b"before")
            config = replace(AppConfig(), data_dir=root / "data", embedding_model_path=model)
            with patch("app.ui.repoc_dashboard.runtime._make_local_embedder", side_effect=lambda *_, **__: fake_embedder()) as load:
                runtime = RepoChatRuntime(config)
                try:
                    old = runtime.import_repository(source)
                    self.assertTrue(runtime.import_repository(source).index.reused)
                    service = runtime._retrieval_for_snapshot(old.ingest.snapshot_hash)
                    self.assertTrue(service.retrieve("How does search work?", repo_hash=old.ingest.snapshot_hash).evidence)
                    self.assertEqual(load.call_count, 1)
                finally:
                    runtime.close()

                weights.write_bytes(b"after!")
                runtime = RepoChatRuntime(config)
                try:
                    service = runtime._retrieval_for_snapshot(old.ingest.snapshot_hash)
                    with self.assertRaises(RetrievalError):
                        service.retrieve("How does search work?", repo_hash=old.ingest.snapshot_hash)
                    self.assertEqual(load.call_count, 1)
                    rebuilt = runtime.import_repository(source)
                    self.assertNotEqual(rebuilt.index.index_hash, old.index.index_hash)
                finally:
                    runtime.close()

    def test_failed_budget_change_keeps_previous_index_and_corrupt_settings_can_be_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "README.md").write_text("Search returns the matching chunks.", encoding="utf-8")
            config = replace(AppConfig(), data_dir=root / "data", memory_budget_bytes=512 * 1024**2)
            runtime = RepoChatRuntime(config, embedder_factory=lambda _: fake_embedder())
            try:
                runtime.import_repository(source)
                active = runtime.indexes.active
                active.manifest["active_memory_estimate_bytes"] = 400 * 1024**2
                (active.path / "manifest.json").write_text(json.dumps(active.manifest), encoding="utf-8")
                settings = {"simple_model_path": None, "analytical_model_path": None, "memory_budget_bytes": 256 * 1024**2}
                with patch.object(runtime.indexes, "_open", side_effect=IndexingError("simulated index failure")):
                    with self.assertRaises(IndexingError):
                        runtime.update_local_settings(**settings)
                self.assertIs(runtime.indexes.active, active)
                self.assertEqual(runtime.config.memory_budget_bytes, 512 * 1024**2)
                self.assertNotIn("memory_budget_bytes", runtime.settings.load())
                with sqlite3.connect(config.database_path) as connection:
                    connection.execute("UPDATE app_settings SET settings_json = ? WHERE singleton = 1", ("{broken",))
                runtime.update_local_settings(**settings)
                self.assertEqual(runtime.settings.load()["memory_budget_bytes"], 256 * 1024**2)
                self.assertEqual(runtime.indexes.active.mode, "mmap")
            finally:
                runtime.close()

    def test_history_citations_are_resolved_from_the_exact_linked_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(AppConfig(), project_root=root, data_dir=root / "data")
            runtime = RepoChatRuntime(config)
            try:
                session = runtime.create_session(repo_hash="repo-hash")
                job_id = "job-for-citation"
                runtime.engine.jobs.create(job_id, session.session_id, {
                    "session_id": session.session_id, "repo_hash": "repo-hash", "question": "question",
                })
                runtime.engine.jobs.record_event({
                    "job_id": job_id, "timestamp": "2026-01-01T00:00:00Z",
                    "event_type": "answer_ready", "stage": "generate_validate", "status": "accepted",
                    "session_id": session.session_id, "repository": "repo-hash",
                    "validated_answer": "validated answer", "citations": ["src/main.py:4-8"],
                })
                message = runtime.memory.add_message(
                    session.session_id, "assistant", "validated answer", repo_hash="repo-hash",
                    citations=["chunk-id"], status="answered", workflow_job_id=job_id,
                )
                self.assertEqual(runtime.citation_labels_for_message(message), ("src/main.py:4-8",))
            finally:
                runtime.close()


if __name__ == "__main__":
    unittest.main()
