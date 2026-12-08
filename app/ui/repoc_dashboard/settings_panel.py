"""Local model-path and active-index memory settings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.errors import AppError
from app.core.logging import log_event
from app.ui.repoc_dashboard.runtime import RepoChatRuntime

_GIB = 1024**3


class _SettingsSignals(QObject):
    finished = Signal()
    failed = Signal(str)


class _SaveSettings(QRunnable):
    def __init__(self, callback: Callable[[], None]) -> None:
        super().__init__()
        self.callback = callback
        self.signals = _SettingsSignals()

    def run(self) -> None:
        try:
            self.callback()
            self.signals.finished.emit()
        except AppError as exc:
            log_event(logging.getLogger("repo_chat"), "ui_settings_failed", component="desktop_ui", outcome="error", error_type=type(exc).__name__, code=exc.code)
            self.signals.failed.emit(exc.user_message)
        except ValueError as exc:
            self.signals.failed.emit(str(exc))
        except Exception as exc:
            log_event(logging.getLogger("repo_chat"), "ui_settings_failed", component="desktop_ui", outcome="error", error_type=type(exc).__name__)
            self.signals.failed.emit("ذخیرهٔ تنظیمات انجام نشد؛ مسیرها و فضای داده را بررسی کنید.")


class SettingsPanel(QWidget):
    def __init__(self, runtime: RepoChatRuntime, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._active_task: _SaveSettings | None = None

        root = QVBoxLayout(self)
        form = QFormLayout()
        self.simple_path = self._path_row(form, "مدل slot ساده")
        self.analytical_path = self._path_row(form, "مدل slot تحلیلی")
        self.memory_budget = QDoubleSpinBox()
        self.memory_budget.setRange(0.25, 128.0)
        self.memory_budget.setDecimals(1)
        self.memory_budget.setSingleStep(0.5)
        self.memory_budget.setSuffix(" GiB")
        self.memory_budget.setValue(runtime.config.memory_budget_bytes / _GIB)
        form.addRow("حد RAM برای بارگذاری index", self.memory_budget)
        root.addLayout(form)

        self.embedding_status = QLabel()
        self.embedding_status.setWordWrap(True)
        self._refresh_model_labels()
        root.addWidget(self.embedding_status)

        note = QLabel(
            "مسیر خالی از مدل مشترک answer استفاده می‌کند. انتخاب مدل فقط مسیر محلی را ذخیره می‌کند؛ "
            "مدل در شروع برنامه بارگذاری یا دانلود نمی‌شود. حد RAM مربوط به index فعال است."
        )
        note.setWordWrap(True)
        root.addWidget(note)
        self.status = QLabel("تنظیمات محلی برنامه")
        root.addWidget(self.status)
        self.save_button = QPushButton("ذخیره و اعمال")
        self.save_button.clicked.connect(self._save)
        root.addWidget(self.save_button)
        root.addStretch(1)

        self.simple_path.setText(str(runtime.model_slots.to_dict()["simple"].get("model_path") or ""))
        self.analytical_path.setText(str(runtime.model_slots.to_dict()["analytical"].get("model_path") or ""))

    @staticmethod
    def _path_row(form: QFormLayout, label: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText("برای استفاده از مدل مشترک خالی بگذارید")
        choose = QPushButton("انتخاب پوشه")
        choose.clicked.connect(lambda: SettingsPanel._choose_model_path(edit))
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(choose)
        form.addRow(label, row)
        return edit

    @staticmethod
    def _choose_model_path(edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(edit, "انتخاب پوشهٔ مدل محلی", edit.text())
        if path:
            edit.setText(path)

    def _refresh_model_labels(self) -> None:
        path = self.runtime.config.embedding_model_path
        available = bool(path and path.is_dir() and (path / "config.json").is_file())
        self.embedding_status.setText(
            f"مدل embedding محلی: {path} — {'آماده' if available else 'پیدا نشد؛ index جدید ساخته نمی‌شود'}"
        )

    @staticmethod
    def _normalize_path(value: str) -> Path | None:
        stripped = value.strip()
        return Path(stripped).expanduser().absolute() if stripped else None

    def _save(self) -> None:
        simple = self._normalize_path(self.simple_path.text())
        analytical = self._normalize_path(self.analytical_path.text())
        budget = int(self.memory_budget.value() * _GIB)
        self.save_button.setEnabled(False)
        self.status.setText("در حال ذخیره و اعمال تنظیمات…")
        task = _SaveSettings(lambda: self.runtime.update_local_settings(
            simple_model_path=simple,
            analytical_model_path=analytical,
            memory_budget_bytes=budget,
        ))
        self._active_task = task
        task.signals.finished.connect(self._save_finished)
        task.signals.failed.connect(self._save_failed)
        self.pool.start(task)

    def _save_finished(self) -> None:
        self._active_task = None
        self.save_button.setEnabled(True)
        self.status.setText("تنظیمات ذخیره و اعمال شد.")
        self._refresh_model_labels()

    def _save_failed(self, message: str) -> None:
        self._active_task = None
        self.save_button.setEnabled(True)
        self.status.setText(message)

    def shutdown(self) -> None:
        self.pool.waitForDone()
