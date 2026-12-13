import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.repoc_dashboard.workbench import RepositoryChatPanel


class FakeMemory:
    def list_sessions(self):
        return ()


class FakeRuntime:
    def __init__(self):
        self.repositories = []
        self.memory = FakeMemory()

    def list_repositories(self):
        return list(self.repositories)


class WorkbenchPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.runtime = FakeRuntime()
        self.panel = RepositoryChatPanel(self.runtime)

    def tearDown(self):
        self.panel.shutdown()
        self.panel.close()

    def test_failed_task_refreshes_repository_list_without_reactivating(self):
        self.assertEqual(self.panel.repository.count(), 0)
        self.runtime.repositories.append({
            "id": "repo-1", "name": "repo", "snapshot_hash": "hash",
            "artifact_path": "indexes/repo-1/hash/index-v2", "chunk_count": 3,
        })

        self.panel._task_failed("indexing failed")

        self.assertEqual(self.panel.repository.count(), 1)
        self.assertEqual(self.panel.repository.currentData()["id"], "repo-1")
        self.assertIsNone(self.panel._active_task)
        self.assertEqual(self.panel.pool.activeThreadCount(), 0)
        self.assertIn("indexing failed", self.panel.operation_status.text())


if __name__ == "__main__":
    unittest.main()
