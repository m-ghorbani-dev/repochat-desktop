"""Repository, session, chat, and durable history controls for the desktop UI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.errors import AppError
from app.core.logging import log_event
from app.ui.repoc_dashboard.runtime import RepoChatRuntime, RepositoryImport


class _TaskSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, callback: Callable[[], Any]) -> None:
        super().__init__()
        self.callback = callback
        self.signals = _TaskSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(self.callback())
        except AppError as exc:
            log_event(logging.getLogger("repo_chat"), "ui_task_failed", component="desktop_ui", outcome="error", error_type=type(exc).__name__, code=exc.code)
            self.signals.failed.emit(exc.user_message)
        except Exception as exc:
            log_event(logging.getLogger("repo_chat"), "ui_task_failed", component="desktop_ui", outcome="error", error_type=type(exc).__name__)
            self.signals.failed.emit("عملیات کامل نشد؛ وضعیت مخزن و تنظیمات را بررسی کنید.")


class RepositoryChatPanel(QWidget):
    """Single-user chat UI; all expensive repository operations run off the UI thread."""

    def __init__(self, runtime: RepoChatRuntime, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        # Keep the QRunnable wrapper (and its QObject signals) alive until Qt
        # delivers the completion callback on the UI thread.
        self._active_task: _Task | None = None
        self._busy = False
        self._active_job_id: str | None = None
        self._history_before: str | None = None
        self._history_messages: list[Any] = []

        root = QVBoxLayout(self)
        repo_row = QHBoxLayout()
        self.repository = QComboBox()
        self.repository.currentIndexChanged.connect(self._repository_changed)
        self.choose_directory = QPushButton("افزودن پوشه")
        self.choose_zip = QPushButton("افزودن ZIP")
        import_scope_hint = "برای تعیین محدودهٔ ایندکس، مسیرهای include را در فایل ‎.repochatignore‎ در ریشهٔ مخزن بنویسید."
        self.choose_directory.setToolTip(import_scope_hint)
        self.choose_zip.setToolTip(import_scope_hint)
        self.choose_directory.clicked.connect(self._choose_directory)
        self.choose_zip.clicked.connect(self._choose_zip)
        repo_row.addWidget(QLabel("مخزن:"))
        repo_row.addWidget(self.repository, 1)
        repo_row.addWidget(self.choose_directory)
        repo_row.addWidget(self.choose_zip)
        root.addLayout(repo_row)

        session_row = QHBoxLayout()
        self.session = QComboBox()
        self.session.currentIndexChanged.connect(self._session_changed)
        self.new_session = QPushButton("گفت‌وگوی جدید")
        self.new_session.clicked.connect(self._new_session)
        session_row.addWidget(QLabel("گفت‌وگو:"))
        session_row.addWidget(self.session, 1)
        session_row.addWidget(self.new_session)
        root.addLayout(session_row)

        self.operation_status = QLabel("یک مخزن دارای index انتخاب کنید یا پوشه/ZIP جدید وارد کنید.")
        self.operation_status.setWordWrap(True)
        root.addWidget(self.operation_status)
        self.summary_status = QLabel("History کامل ذخیره می‌شود؛ context هر درخواست جداگانه انتخاب می‌شود.")
        self.summary_status.setWordWrap(True)
        root.addWidget(self.summary_status)

        self.history = QTextBrowser()
        self.history.setOpenExternalLinks(False)
        self.history.setPlaceholderText("پیام‌های این گفت‌وگو اینجا نمایش داده می‌شوند.")
        root.addWidget(self.history, 1)
        self.load_older = QPushButton("بارگذاری پیام‌های قدیمی‌تر")
        self.load_older.clicked.connect(self._load_older_messages)
        root.addWidget(self.load_older)

        compose = QHBoxLayout()
        self.prompt_mode = QComboBox()
        for value, label in (("auto", "خودکار"), ("simple", "ساده"), ("analytical", "تحلیلی")):
            self.prompt_mode.addItem(label, value)
        self.question = QTextEdit()
        self.question.setPlaceholderText("سؤال دربارهٔ مخزن…")
        self.question.setMaximumHeight(100)
        self.send = QPushButton("ارسال")
        self.cancel = QPushButton("لغو اجرا")
        self.cancel.setEnabled(False)
        self.send.clicked.connect(self._send_question)
        self.cancel.clicked.connect(self._cancel_question)
        compose.addWidget(self.prompt_mode)
        compose.addWidget(self.question, 1)
        buttons = QVBoxLayout()
        buttons.addWidget(self.send)
        buttons.addWidget(self.cancel)
        compose.addLayout(buttons)
        root.addLayout(compose)

        self._poll = QTimer(self)
        self._poll.timeout.connect(self._poll_job)
        self._poll.start(300)
        self.refresh_repositories()
        self.refresh_sessions()

    def refresh_repositories(self, select_id: str | None = None) -> None:
        self._reload_repository_items(select_id)
        self._repository_changed(self.repository.currentIndex())

    def _reload_repository_items(self, select_id: str | None = None) -> None:
        """Repopulate the combo without triggering index activation."""
        current = self.repository.currentData()
        selected_id = select_id or (current.get("id") if isinstance(current, dict) else None)
        self.repository.blockSignals(True)
        self.repository.clear()
        for item in self.runtime.list_repositories():
            label = item["name"]
            if item.get("chunk_count") is None:
                label += " — هنوز index نشده"
            else:
                label += f" — {item['chunk_count']} قطعه"
            self.repository.addItem(label, dict(item))
        if selected_id:
            for index in range(self.repository.count()):
                value = self.repository.itemData(index)
                if value.get("id") == selected_id or value.get("snapshot_hash") == selected_id:
                    self.repository.setCurrentIndex(index)
                    break
        self.repository.blockSignals(False)

    def refresh_sessions(self, select_id: str | None = None) -> None:
        previous = self.session.currentData()
        current = select_id or (previous.session_id if previous is not None else None)
        self.session.blockSignals(True)
        self.session.clear()
        for item in self.runtime.memory.list_sessions():
            self.session.addItem(item.title, item)
        if current:
            for index in range(self.session.count()):
                if self.session.itemData(index).session_id == current:
                    self.session.setCurrentIndex(index)
                    break
        self.session.blockSignals(False)
        self._session_changed(self.session.currentIndex())

    def _repository_changed(self, index: int) -> None:
        if index < 0:
            self._set_chat_enabled(False)
            return
        repository = self.repository.itemData(index)
        if not repository or not repository.get("artifact_path"):
            self._set_chat_enabled(False)
            return
        if self._busy or self._active_job_id:
            return
        self._set_busy(True, "در حال فعال‌کردن index مخزن…")
        task = _Task(lambda: self.runtime.activate_repository(repository["id"]))
        self._active_task = task
        task.signals.finished.connect(lambda active: self._repository_activated(repository, active))
        task.signals.failed.connect(self._task_failed)
        self.pool.start(task)

    def _repository_activated(self, repository: dict[str, Any], active: Any) -> None:
        self._active_task = None
        self._set_busy(False, f"مخزن آماده است؛ {active.chunk_count} قطعه در index.")
        self._set_chat_enabled(True)
        self._ensure_session_for_repository(repository["snapshot_hash"])
        self._load_history(reset=True)

    def _ensure_session_for_repository(self, repo_hash: str) -> None:
        session = self.session.currentData()
        if session and session.repo_hash == repo_hash:
            return
        matching = next(
            (index for index in range(self.session.count())
             if self.session.itemData(index).repo_hash == repo_hash),
            -1,
        )
        if matching >= 0:
            self.session.setCurrentIndex(matching)
        else:
            created = self.runtime.create_session(repo_hash=repo_hash)
            self.refresh_sessions(created.session_id)

    def _session_changed(self, index: int) -> None:
        self._history_before = None
        self._history_messages = []
        self._render_history()
        if index < 0:
            return
        session = self.session.itemData(index)
        self._refresh_summary_status(session.session_id)
        if session.repo_hash:
            for repo_index in range(self.repository.count()):
                repository = self.repository.itemData(repo_index)
                if repository.get("snapshot_hash") == session.repo_hash and self.repository.currentIndex() != repo_index:
                    self.repository.setCurrentIndex(repo_index)
                    return
        self._load_history(reset=True)

    def _refresh_summary_status(self, session_id: str) -> None:
        segments = self.runtime.memory.list_summary_segments(session_id)
        counts = {status: sum(item.status == status for item in segments)
                  for status in ("ready", "pending", "failed", "cancelled")}
        self.summary_status.setText(
            "History کامل ذخیره می‌شود؛ context هر درخواست گزینشی است. "
            f"خلاصه‌ها: آماده {counts['ready']}، در صف {counts['pending']}، "
            f"ناموفق {counts['failed']}، لغوشده {counts['cancelled']}."
        )

    def _new_session(self) -> None:
        repository = self.repository.currentData()
        session = self.runtime.create_session(repo_hash=repository.get("snapshot_hash") if repository else None)
        self.refresh_sessions(session.session_id)

    def _load_history(self, *, reset: bool) -> None:
        session = self.session.currentData()
        if not session:
            return
        messages = self.runtime.memory.list_messages(
            session.session_id, limit=50, before_id=None if reset else self._history_before,
        )
        if reset:
            self._history_messages = messages
        elif messages:
            seen = {item.id for item in self._history_messages}
            self._history_messages = messages + [item for item in self._history_messages if item.id not in seen]
        if messages:
            self._history_before = self._history_messages[0].id
        self.load_older.setEnabled(len(messages) == 50)
        self._render_history()

    def _load_older_messages(self) -> None:
        self._load_history(reset=False)

    def _render_history(self) -> None:
        if not self._history_messages:
            self.history.clear()
            return
        rows = []
        for item in self._history_messages:
            who = "شما" if item.role == "user" else "RepoChat"
            labels = self.runtime.citation_labels_for_message(item)
            display_citations = labels or item.citations
            citation_heading = "ارجاع‌ها" if labels else "شناسهٔ شواهد"
            citations = f"\n{citation_heading}: " + ", ".join(display_citations) if display_citations else ""
            rows.append(f"{who}  ·  {item.created_at}\n{item.content}{citations}\n")
        self.history.setPlainText("\n".join(rows))
        cursor = self.history.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.history.setTextCursor(cursor)

    def _choose_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "انتخاب پوشهٔ مخزن")
        if path:
            self._import_source(Path(path))

    def _choose_zip(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "انتخاب فایل ZIP", filter="ZIP (*.zip)")
        if path:
            self._import_source(Path(path))

    def _import_source(self, source: Path) -> None:
        self._set_busy(True, "در حال ورود امن، استخراج و ساخت index؛ ممکن است زمان‌بر باشد…")
        task = _Task(lambda: self.runtime.import_repository(source))
        self._active_task = task
        task.signals.finished.connect(self._import_finished)
        task.signals.failed.connect(self._task_failed)
        self.pool.start(task)

    def _import_finished(self, result: RepositoryImport) -> None:
        self._active_task = None
        intake = result.ingest.manifest.get("summary", {})
        accepted = intake.get("accepted", 0) if isinstance(intake, dict) else 0
        excluded = intake.get("excluded", 0) if isinstance(intake, dict) else 0
        self._set_busy(
            False,
            (f"ورود و index کامل شد: {accepted} فایل پذیرفته، {excluded} مورد حذف/رد، "
             f"{result.index.chunk_count} قطعهٔ قابل جست‌وجو." if result.index.chunk_count else
             f"مخزن وارد شد ({accepted} فایل پذیرفته، {excluded} مورد حذف/رد) ولی متن قابل جست‌وجو ندارد."),
        )
        self.refresh_repositories(result.ingest.repository_id)
        self.refresh_sessions()

    def _send_question(self) -> None:
        if self._busy or self._active_job_id:
            return
        repository = self.repository.currentData()
        session = self.session.currentData()
        question = self.question.toPlainText().strip()
        if not repository or not repository.get("artifact_path"):
            self.operation_status.setText("ابتدا یک مخزن دارای index آماده انتخاب کنید.")
            return
        if not session or session.repo_hash != repository["snapshot_hash"]:
            self.operation_status.setText("گفت‌وگوی انتخاب‌شده به snapshot دیگری وصل است؛ گفت‌وگوی جدید بسازید.")
            return
        if not question:
            return
        try:
            self._active_job_id = self.runtime.submit_question(
                session.session_id, repository["snapshot_hash"], question,
                self.prompt_mode.currentData(),
            )
        except AppError as exc:
            self.operation_status.setText(exc.user_message)
            return
        except ValueError as exc:
            self.operation_status.setText(str(exc))
            return
        except RuntimeError as exc:
            self.operation_status.setText("صف اجرای workflow پر است؛ پس از پایان job فعلی دوباره تلاش کنید.")
            return
        self.question.clear()
        self._set_chat_enabled(False)
        self.cancel.setEnabled(True)
        self.operation_status.setText(f"در حال اجرا — job {self._active_job_id}")
        self.refresh_sessions(session.session_id)
        self._load_history(reset=True)

    def _cancel_question(self) -> None:
        if self._active_job_id:
            accepted = self.runtime.engine.cancel(self._active_job_id)
            self.operation_status.setText("درخواست لغو ارسال شد." if accepted else "این job دیگر قابل لغو نیست.")

    def _poll_job(self) -> None:
        if not self._active_job_id:
            return
        job = self.runtime.engine.status(self._active_job_id)
        if job is None:
            self._active_job_id = None
            self.cancel.setEnabled(False)
            self.refresh_sessions()
            return
        self.operation_status.setText(f"وضعیت: {job.status}  ·  مرحله: {job.stage}")
        if job.status in {"completed", "failed", "cancelled"}:
            self._active_job_id = None
            self.cancel.setEnabled(False)
            self._set_chat_enabled(True)
            self.refresh_sessions(job.session_id)
            self._load_history(reset=True)
            if job.status == "failed":
                messages = {
                    "model_missing": "مدل پاسخ در مسیر تنظیم‌شده پیدا نشد.",
                    "generation_timeout": "زمان تولید پاسخ به پایان رسید.",
                    "out_of_memory": "حافظهٔ کافی برای اجرای مدل در دسترس نبود.",
                    "retrieval_failed": "بازیابی شواهد انجام نشد؛ نمایه و مدل embedding را بررسی کنید.",
                }
                detail = messages.get(job.error_code, "اجرای درخواست ناموفق بود.")
                self.operation_status.setText(detail)

    def _set_chat_enabled(self, enabled: bool) -> None:
        unlocked = not self._busy and self._active_job_id is None
        self.repository.setEnabled(unlocked)
        self.session.setEnabled(unlocked)
        self.choose_directory.setEnabled(unlocked)
        self.choose_zip.setEnabled(unlocked)
        self.new_session.setEnabled(unlocked)
        self.send.setEnabled(enabled and unlocked)
        self.question.setEnabled(enabled and unlocked)

    def _set_busy(self, busy: bool, message: str) -> None:
        self._busy = busy
        self.operation_status.setText(message)
        self.choose_directory.setEnabled(not busy and self._active_job_id is None)
        self.choose_zip.setEnabled(not busy and self._active_job_id is None)
        self.repository.setEnabled(not busy and self._active_job_id is None)
        self._set_chat_enabled(not busy and bool(self.repository.currentData() and self.repository.currentData().get("artifact_path")))

    def _task_failed(self, message: str) -> None:
        self._active_task = None
        # Ingestion may already have registered a repository before a later
        # stage failed; refresh the list so the recorded entry stays visible.
        self._reload_repository_items()
        self._set_busy(False, message)

    def shutdown(self) -> None:
        """Wait for an active local import/index task before releasing runtime services."""
        self._poll.stop()
        self.pool.waitForDone()
