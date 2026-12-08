import os
import threading
import unittest
from datetime import datetime, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.repoc_dashboard import Dashboard, WorkflowEvent


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dashboard = Dashboard(demo=False)

    def tearDown(self):
        self.dashboard.close()
        self.app.processEvents()

    @staticmethod
    def event(sequence, stage, status, *, event_type=None, **kwargs):
        return WorkflowEvent(
            job_id="job-1", sequence=sequence,
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=event_type or ("stage_started" if status == "running" else "stage_completed"),
            stage=stage, status=status, **kwargs,
        )

    def test_threaded_events_update_ui_on_drain_and_show_only_validated_answer(self):
        start = self.event(1, "retrieve", "running", session_id="session", repository="hash")
        retrieved = self.event(2, "retrieve", "success", event_type="stage_completed")
        answer = WorkflowEvent(
            job_id="job-1", sequence=3,
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type="answer_ready", stage="generate_validate", status="accepted",
            validated_answer="پاسخ تأییدشده", citations=("src/a.py:1-2",),
        )
        raw = {
            "job_id": "job-1", "sequence": 4, "timestamp": "later",
            "event_type": "answer_ready", "stage": "generate_validate", "status": "failed",
            "validated_answer": "نباید نمایش داده شود", "raw_text": "secret raw candidate",
        }
        worker = threading.Thread(target=lambda: [
            self.dashboard.publish_event(start), self.dashboard.publish_event(retrieved),
            self.dashboard.publish_event(answer),
            self.dashboard.publish_event(raw),
        ])
        worker.start()
        worker.join(timeout=2)
        self.dashboard._drain_events()

        self.assertEqual(self.dashboard.event_table.rowCount(), 4)
        self.assertIn("پاسخ تأییدشده", self.dashboard.result.toPlainText())
        self.assertNotIn("نباید نمایش داده شود", self.dashboard.result.toPlainText())
        self.assertNotIn("secret raw candidate", self.dashboard.result.toPlainText())
        self.assertIsNone(self.dashboard.workflow.active_stage)
        self.assertIn("retrieve", self.dashboard.workflow.completed)

    def test_no_gpu_telemetry_is_rendered_as_unavailable(self):
        self.dashboard._update_telemetry({
            "ram_total": 8 * 1024**3,
            "ram_available": 4 * 1024**3,
            "process_rss": 1024**3,
            "gpu_available": False,
            "gpu_reason": "NVML unavailable",
        })
        self.assertIn("8.0 GiB", self.dashboard.ram_label.text())
        self.assertIn("1.0 GiB", self.dashboard.process_label.text())
        self.assertIn("در دسترس نیست", self.dashboard.gpu_label.text())


if __name__ == "__main__":
    unittest.main()
