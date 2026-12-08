"""پنجرهٔ اصلی داشبورد و اتصال اجزای UI به رویدادها."""

from __future__ import annotations

import threading
from datetime import datetime
from queue import Empty, Queue
from typing import Any, Mapping, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .telemetry import TelemetryWorker
from .workflow import ACTIVE_STATUSES, STAGES, STAGE_LABELS, SUCCESS_STATUSES, WorkflowEvent
from .workflow_map import WorkflowMap


class Dashboard(QMainWindow):
    """داشبورد محلی؛ رویدادها را thread-safe دریافت و روی thread اصلی نمایش می‌دهد."""

    MAX_VISIBLE_EVENTS = 1000

    def __init__(self, demo: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.event_queue: Queue[WorkflowEvent] = Queue()
        self.events: list[WorkflowEvent] = []
        self._event_lock = threading.Lock()
        self._telemetry_stopped = False
        self.setWindowTitle("RepoChat — داشبورد محلی")
        self.resize(1180, 850)
        self.setMinimumSize(780, 620)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(12)

        self.banner = QLabel(
            "حالت نمایشی — داده‌ها ساختگی هستند"
            if demo
            else "آمادهٔ اتصال backend — هیچ اجرای ساختگی آغاز نشده است"
        )
        self.banner.setObjectName("banner")
        outer.addWidget(self.banner)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.workflow = WorkflowMap()
        layout.addWidget(self._card("نقشهٔ workflow", self.workflow))

        info_card = self._card("وضعیت اجرا")
        grid = QGridLayout()
        self.info_labels: dict[str, QLabel] = {}
        fields = (
            ("job", "Job ID"), ("session", "Session"),
            ("repository", "Repository"), ("node", "مرحله"),
            ("state", "وضعیت job"), ("model", "مدل / slot"),
            ("cache", "Cache"), ("evidence", "تعداد evidence"),
            ("validation", "Validation"), ("repair", "Repair"),
            ("cancellation", "Cancellation"), ("durations", "زمان مراحل"),
            ("agent", "Agent"),
        )
        for index, (key, title) in enumerate(fields):
            label = QLabel("—")
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.info_labels[key] = label
            row, col = divmod(index, 2)
            cell = QVBoxLayout()
            heading = QLabel(title)
            heading.setObjectName("muted")
            cell.addWidget(heading)
            cell.addWidget(label)
            grid.addLayout(cell, row, col)
        info_card.layout().addLayout(grid)
        layout.addWidget(info_card)

        telemetry = QHBoxLayout()
        self.ram_label = QLabel("در حال خواندن…")
        self.process_label = QLabel("در حال خواندن…")
        self.gpu_label = QLabel("در حال خواندن…")
        telemetry.addWidget(self._card("حافظهٔ سیستم", self.ram_label))
        telemetry.addWidget(self._card("حافظهٔ process", self.process_label))
        telemetry.addWidget(self._card("GPU / VRAM", self.gpu_label))
        layout.addLayout(telemetry)

        event_card = self._card("رویدادها")
        self.event_table = QTableWidget(0, 6)
        self.event_table.setHorizontalHeaderLabels(
            ["زمان", "مرحله", "نوع رویداد", "وضعیت", "مدت", "کد خطا"]
        )
        self.event_table.horizontalHeader().setStretchLastSection(True)
        self.event_table.setAlternatingRowColors(True)
        self.event_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.event_table.setMinimumHeight(190)
        event_card.layout().addWidget(self.event_table)
        layout.addWidget(event_card)

        result_card = self._card("پاسخ پذیرفته‌شده و citationها")
        self.result = QTextBrowser()
        self.result.setMinimumHeight(110)
        self.result.setPlaceholderText("پاسخ فقط پس از validation موفق نمایش داده می‌شود.")
        result_card.layout().addWidget(self.result)
        layout.addWidget(result_card)

        error_card = self._card("خطاهای امن")
        self.errors = QTextBrowser()
        self.errors.setMaximumHeight(95)
        self.errors.setPlaceholderText("خطایی ثبت نشده است.")
        error_card.layout().addWidget(self.errors)
        layout.addWidget(error_card)

        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.setCentralWidget(root)
        self._apply_style()

        self.drain_timer = QTimer(self)
        self.drain_timer.timeout.connect(self._drain_events)
        self.drain_timer.start(100)

        self.telemetry_worker = TelemetryWorker(self)
        self.telemetry_worker.telemetry_ready.connect(self._update_telemetry)
        self.telemetry_worker.start()

        if demo:
            self._start_demo()

    @staticmethod
    def _card(title: str, child: Optional[QWidget] = None) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setContentsMargins(14, 12, 14, 14)
        box.setSpacing(9)
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        box.addWidget(heading)
        if child is not None:
            box.addWidget(child)
        return card

    def publish_event(self, event: WorkflowEvent | Mapping[str, Any]) -> None:
        """Queue an event from any thread; widgets are changed by the UI timer."""
        if isinstance(event, Mapping):
            event = WorkflowEvent.from_dict(dict(event))
        if not isinstance(event, WorkflowEvent):
            raise TypeError("event باید WorkflowEvent یا mapping هم‌قرارداد باشد.")
        with self._event_lock:
            self.event_queue.put(event)

    def bind_workflow_engine(self, engine: Any, *, replay_job_id: str | None = None) -> None:
        """Connect to P10 and optionally load one job's persisted trace."""
        binder = getattr(engine, "set_event_sink", None)
        if not callable(binder):
            raise TypeError("engine از event sink پشتیبانی نمی‌کند.")
        binder(self.publish_event, replay_job_id=replay_job_id)
        self.banner.setText("متصل به workflow محلی — رویدادها به‌صورت زنده نمایش داده می‌شوند")

    def _drain_events(self) -> None:
        pending: list[WorkflowEvent] = []
        while True:
            try:
                pending.append(self.event_queue.get_nowait())
            except Empty:
                break
        if pending:
            self.events.extend(pending)
            self.events.sort(key=lambda item: (
                item.global_sequence is None,
                item.global_sequence if item.global_sequence is not None else item.timestamp,
                item.job_id,
                item.sequence,
            ))
            self.events = self.events[-self.MAX_VISIBLE_EVENTS:]
            self._render_events()

    def _render_events(self) -> None:
        self.event_table.setRowCount(0)
        for event in self.events:
            row = self.event_table.rowCount()
            self.event_table.insertRow(row)
            values = (
                event.timestamp,
                STAGE_LABELS.get(event.stage, event.stage or "—"),
                event.event_type,
                event.status,
                f"{event.duration_ms:g} ms" if event.duration_ms is not None else "—",
                event.error_code or "—",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.event_table.setItem(row, column, item)

        if not self.events:
            self.workflow.set_workflow(set(), None)
            return

        latest = self.events[-1]
        current_job_events = [item for item in self.events if item.job_id == latest.job_id]
        completed: set[str] = set()
        active_stage: Optional[str] = None
        durations: list[str] = []
        safe_errors: list[str] = []
        accepted_answer: Optional[WorkflowEvent] = None

        for event in current_job_events:
            status = event.status.lower()
            if event.stage in STAGES:
                if status in SUCCESS_STATUSES:
                    completed.add(event.stage)
                    if active_stage == event.stage:
                        active_stage = None
                elif status in ACTIVE_STATUSES:
                    active_stage = event.stage
                if event.duration_ms is not None:
                    durations.append(f"{event.stage}: {event.duration_ms:g} ms")

            if event.error_code:
                safe_errors.append(
                    f"{event.timestamp} — {event.stage or '—'} — {event.error_code}"
                )

            if (event.event_type == "answer_ready" and event.validated_answer
                    and status in SUCCESS_STATUSES | {"abstained"}):
                accepted_answer = event

        self.workflow.set_workflow(completed, active_stage)

        # Keep the latest known values when a later event omits optional metadata.
        def latest_value(attribute: str) -> Any:
            return next((getattr(item, attribute) for item in reversed(current_job_events)
                         if getattr(item, attribute) is not None), None)

        self.info_labels["job"].setText(latest.job_id or "—")
        self.info_labels["session"].setText(latest_value("session_id") or "—")
        self.info_labels["repository"].setText(latest_value("repository") or "—")
        self.info_labels["node"].setText(STAGE_LABELS.get(latest.stage, latest.stage or "—"))
        self.info_labels["state"].setText(latest.status or "—")
        model_parts = [value for value in (latest_value("model_slot"), latest_value("model_id")) if value]
        self.info_labels["model"].setText(" / ".join(model_parts) if model_parts else "—")
        self.info_labels["cache"].setText(latest_value("cache_status") or "—")
        evidence_count = latest_value("evidence_count")
        self.info_labels["evidence"].setText(str(evidence_count) if evidence_count is not None else "—")
        validation_status = latest_value("status") if accepted_answer else latest.status
        self.info_labels["validation"].setText("پذیرفته‌شده" if accepted_answer and accepted_answer.status == "accepted" else validation_status)
        repair_count = latest_value("repair_count")
        self.info_labels["repair"].setText(str(repair_count) if repair_count is not None else "—")
        self.info_labels["cancellation"].setText(latest_value("cancellation_status") or "—")
        self.info_labels["durations"].setText("، ".join(durations[-8:]) or "—")
        agent_name = latest_value("agent_name")
        self.info_labels["agent"].setText(agent_name or "agent جداگانه در این اجرا وجود ندارد")

        if accepted_answer:
            citations = (
                "\n\nCitationها:\n"
                + "\n".join(f"• {citation}" for citation in accepted_answer.citations)
                if accepted_answer.citations
                else ""
            )
            self.result.setPlainText(accepted_answer.validated_answer + citations)
        else:
            self.result.clear()

        self.errors.setPlainText("\n".join(safe_errors[-20:]) if safe_errors else "خطایی ثبت نشده است.")

        self.event_table.scrollToBottom()

    def _update_telemetry(self, data: dict[str, Any]) -> None:
        def gib(value: Any) -> str:
            return f"{value / (1024 ** 3):.1f} GiB"

        self.ram_label.setText(
            f"کل: {gib(data['ram_total'])}  |  آزاد: {gib(data['ram_available'])}"
            if "ram_total" in data and "ram_available" in data
            else data.get("ram_error", "در دسترس نیست")
        )
        self.process_label.setText(
            gib(data["process_rss"])
            if "process_rss" in data
            else data.get("process_error", "در دسترس نیست")
        )
        self.gpu_label.setText(
            f"استفاده: {data['gpu_utilization']}%  |  "
            f"VRAM: {gib(data['gpu_memory_used'])} / "
            f"{gib(data['gpu_memory_total'])}"
            if data.get("gpu_available")
            else f"در دسترس نیست — {data.get('gpu_reason', 'علت نامشخص')}"
        )

    def _start_demo(self) -> None:
        self._demo_events = [
            ("validate", "success", 8, {}),
            ("load_context", "success", 16, {}),
            ("persist_user", "success", 7, {}),
            ("retrieve", "success", 42, {"evidence_count": 3}),
            ("answer_cache", "miss", 4, {"cache_status": "miss"}),
            ("route", "success", 2, {"model_slot": "simple", "model_id": "demo-model"}),
            (
                "generate_validate",
                "success",
                180,
                {
                    "validated_answer": "این یک پاسخ ساختگی برای نمایش رابط کاربری است.",
                    "citations": ["src/example.py:10"],
                },
            ),
            ("persist", "success", 9, {}),
        ]
        self._demo_index = 0
        self._demo_sequence = 0
        self._demo_active = False
        self._demo_timer = QTimer(self)
        self._demo_timer.timeout.connect(self._emit_demo_event)
        self._demo_timer.start(450)

    def _emit_demo_event(self) -> None:
        if self._demo_index >= len(self._demo_events):
            self._demo_timer.stop()
            return

        stage, final_status, duration, extra = self._demo_events[self._demo_index]
        if not self._demo_active:
            event_type, status = "stage_started", "running"
            self._demo_active = True
            self._demo_timer.start(280)
            event_extra = {}
        else:
            event_type = "answer_ready" if stage == "generate_validate" else "stage_completed"
            status = "accepted" if stage == "generate_validate" else final_status
            self._demo_active = False
            self._demo_index += 1
            self._demo_timer.start(450)
            event_extra = extra
        self._demo_sequence += 1
        self.publish_event(
            WorkflowEvent(
                job_id="demo-job-001",
                sequence=self._demo_sequence,
                timestamp=datetime.now().strftime("%H:%M:%S"),
                event_type=event_type,
                stage=stage,
                status=status,
                duration_ms=duration if event_type != "stage_started" else None,
                session_id="demo-session",
                repository="demo-repository",
                **event_extra,
            )
        )

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QWidget { background: #f3f6fb; color: #243247; font-size: 13px; }
            QMainWindow { background: #f3f6fb; }
            QFrame#card { background: #ffffff; border: 1px solid #d8e0ec;
                          border-radius: 11px; }
            QLabel#sectionTitle { color: #172033; font-size: 15px;
                                  font-weight: 700; }
            QLabel#muted { color: #5b687c; }
            QLabel#banner { background: #eaf2ff; color: #174ea6; padding: 11px;
                            border: 1px solid #c8dcff; border-radius: 8px;
                            font-weight: 700; }
            QTableWidget { background: #ffffff; color: #243247;
                           alternate-background-color: #f2f6fb;
                           gridline-color: #e1e7ef; selection-background-color: #dbeafe;
                           selection-color: #172033; border: 1px solid #d8e0ec;
                           border-radius: 7px; }
            QHeaderView::section { background: #e9eff7; color: #33445c;
                                   padding: 8px; border: 0;
                                   border-bottom: 1px solid #d8e0ec; font-weight: 700; }
            QTextBrowser { background: #ffffff; color: #243247;
                           border: 1px solid #d8e0ec; border-radius: 7px; padding: 6px; }
            QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }
        """)

    def closeEvent(self, event: Any) -> None:
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """Stop the telemetry worker before this widget is destroyed."""
        if self._telemetry_stopped:
            return
        self._telemetry_stopped = True
        self.telemetry_worker.requestInterruption()
        self.telemetry_worker.wait()
