import tempfile
import unittest
import json
from dataclasses import replace
from pathlib import Path
import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.indexing.builder import _make_local_embedder
from app.storage.database import check_database
from app.ui.repoc_dashboard.runtime import RepoChatRuntime, _snapshot_layout
from app.ui.repoc_dashboard.window import RepoChatWindow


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
