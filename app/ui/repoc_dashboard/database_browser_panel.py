"""Desktop panel for browsing local SQLite files and deleting chosen rows."""

from __future__ import annotations

import json
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.ui.repoc_dashboard.database_browser import (
    ColumnInfo,
    DatabaseFile,
    DatabaseObject,
    DatabaseRow,
    DatabaseBrowserError,
    SQLiteBrowser,
    TablePage,
)


class _WorkerSignals(QObject):
    completed = Signal(int, object, object)


class _Worker(QRunnable):
    def __init__(self, task_id: int, function: Callable[[], Any]) -> None:
        super().__init__()
        self.task_id = task_id
        self.function = function
        self.signals = _WorkerSignals()
        self.setAutoDelete(False)

    def run(self) -> None:
        try:
            result = self.function()
            self.signals.completed.emit(self.task_id, result, None)
        except Exception as exc:  # surfaced safely in the UI thread
            self.signals.completed.emit(self.task_id, None, exc)


class DatabaseBrowserPanel(QWidget):
    """Paginated SQLite inspector; writes require a separate confirmed action."""

    PAGE_SIZE = 50
    MAX_DETAIL_CHARACTERS = 65_536

    def __init__(self, data_dir: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.browser = SQLiteBrowser(data_dir)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._next_task_id = 1
        self._workers: dict[
            int, tuple[_Worker, Callable[[Any], None], int | None]
        ] = {}
        self._generation = 0
        self._database_files: tuple[DatabaseFile, ...] = ()
        self._objects: tuple[DatabaseObject, ...] = ()
        self._page: TablePage | None = None
        self._page_index = 0
        self._build_ui()
        self.refresh_databases()

    def _build_ui(self) -> None:
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 18)
        outer.setSpacing(12)

        intro = QLabel(
            "پایگاه‌های SQLite پوشهٔ داده را بررسی کنید. خواندن فقط‌خواندنی است؛ "
            "حذف فقط برای ردیف‌های انتخاب‌شده و پس از تأیید انجام می‌شود."
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        database_row = QHBoxLayout()
        database_row.addWidget(QLabel("پایگاه‌داده"))
        self.database_combo = QComboBox()
        self.database_combo.setMinimumWidth(260)
        self.database_combo.currentIndexChanged.connect(self._on_database_changed)
        database_row.addWidget(self.database_combo, 1)
        self.refresh_button = QPushButton("بازخوانی فهرست")
        self.refresh_button.clicked.connect(self.refresh_databases)
        database_row.addWidget(self.refresh_button)
        outer.addLayout(database_row)

        object_row = QHBoxLayout()
        object_row.addWidget(QLabel("جدول / view"))
        self.object_combo = QComboBox()
        self.object_combo.currentIndexChanged.connect(self._on_object_changed)
        object_row.addWidget(self.object_combo, 1)
        self.status_label = QLabel("در حال آماده‌سازی…")
        self.status_label.setWordWrap(True)
        object_row.addWidget(self.status_label, 2)
        outer.addLayout(object_row)

        self.schema_table = QTableWidget(0, 5)
        self.schema_table.setHorizontalHeaderLabels(
            ["ستون", "نوع", "اجباری", "کلید اصلی", "مقدار پیش‌فرض"]
        )
        self._configure_table(self.schema_table)
        self.schema_table.setMaximumHeight(190)
        outer.addWidget(self.schema_table)

        page_row = QHBoxLayout()
        self.previous_button = QPushButton("صفحهٔ قبل")
        self.previous_button.clicked.connect(self._previous_page)
        self.page_label = QLabel("—")
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next_button = QPushButton("صفحهٔ بعد")
        self.next_button.clicked.connect(self._next_page)
        page_row.addWidget(self.previous_button)
        page_row.addWidget(self.page_label, 1)
        page_row.addWidget(self.next_button)
        self.delete_button = QPushButton("حذف ردیف‌های انتخاب‌شده")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete_selected_rows)
        page_row.addWidget(self.delete_button)
        outer.addLayout(page_row)

        self.data_table = QTableWidget(0, 0)
        self.data_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.data_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.itemSelectionChanged.connect(self._update_delete_enabled)
        self.data_table.itemSelectionChanged.connect(self._show_selected_row)
        outer.addWidget(self.data_table, 3)

        outer.addWidget(QLabel("جزئیات ردیف انتخاب‌شده"))
        self.row_details = QPlainTextEdit()
        self.row_details.setReadOnly(True)
        self.row_details.setPlaceholderText("برای دیدن مقادیر کامل‌تر، یک ردیف را انتخاب کنید.")
        self.row_details.setMaximumHeight(180)
        outer.addWidget(self.row_details)
        self._set_page_controls()

    @staticmethod
    def _configure_table(table: QTableWidget) -> None:
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table.horizontalHeader().setDefaultSectionSize(155)
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)

    def _launch(
        self,
        function: Callable[[], Any],
        on_success: Callable[[Any], None],
        *,
        generation: int | None = None,
    ) -> None:
        task_id = self._next_task_id
        self._next_task_id += 1
        worker = _Worker(task_id, function)
        self._workers[task_id] = (worker, on_success, generation)
        worker.signals.completed.connect(self._on_completed)
        self._pool.start(worker)

    @Slot(int, object, object)
    def _on_completed(
        self,
        task_id: int,
        result: Any,
        error: Exception | None,
    ) -> None:
        pending = self._workers.pop(task_id, None)
        if pending is None:
            return
        _worker, on_success, generation = pending
        if generation is not None and generation != self._generation:
            return
        if error is not None:
            self.status_label.setText(self._friendly_error(error))
            self.refresh_button.setEnabled(True)
            self._update_delete_enabled()
            return
        on_success(result)

    @staticmethod
    def _friendly_error(error: Exception) -> str:
        if isinstance(error, (DatabaseBrowserError, ValueError)):
            return str(error)
        return f"عملیات پایگاه‌داده ناموفق بود ({type(error).__name__})."

    def refresh_databases(self) -> None:
        self._generation += 1
        generation = self._generation
        self.refresh_button.setEnabled(False)
        self.status_label.setText("در حال یافتن پایگاه‌های SQLite…")
        self._launch(
            self.browser.discover_databases,
            lambda files: self._show_databases(files, generation),
            generation=generation,
        )

    def _show_databases(self, files: tuple[DatabaseFile, ...], generation: int) -> None:
        if generation != self._generation:
            return
        self._database_files = files
        self.database_combo.blockSignals(True)
        self.database_combo.clear()
        for item in files:
            try:
                relative = item.path.relative_to(self.browser.data_dir)
            except ValueError:
                relative = item.path.name
            self.database_combo.addItem(
                f"{relative}  ·  {self._human_size(item.size_bytes)}",
                str(item.path),
            )
        self.database_combo.blockSignals(False)
        self.refresh_button.setEnabled(True)
        if not files:
            self._clear_content()
            self.status_label.setText("فایل SQLite در پوشهٔ داده پیدا نشد.")
        else:
            self._on_database_changed(self.database_combo.currentIndex())

    def _on_database_changed(self, index: int) -> None:
        if index < 0:
            return
        database_path = str(self.database_combo.itemData(index))
        self._generation += 1
        generation = self._generation
        self.status_label.setText("در حال خواندن فهرست جدول‌ها…")
        self.object_combo.blockSignals(True)
        self.object_combo.clear()
        self.object_combo.blockSignals(False)
        self._clear_content()
        self._launch(
            lambda: self.browser.list_objects(database_path),
            lambda objects: self._show_objects(objects, generation),
            generation=generation,
        )

    def _show_objects(self, objects: tuple[DatabaseObject, ...], generation: int) -> None:
        if generation != self._generation:
            return
        self._objects = objects
        self.object_combo.blockSignals(True)
        self.object_combo.clear()
        for item in objects:
            kind_label = "جدول" if item.kind == "table" else "view"
            self.object_combo.addItem(f"{item.name}  ·  {kind_label}", item.name)
        self.object_combo.blockSignals(False)
        if objects:
            self._on_object_changed(self.object_combo.currentIndex())
        else:
            self.status_label.setText("این فایل جدول یا view قابل‌نمایشی ندارد.")

    def _on_object_changed(self, index: int) -> None:
        if index < 0:
            return
        self._page_index = 0
        self._load_page()

    def _load_page(self) -> None:
        database_path = self.database_combo.currentData()
        object_name = self.object_combo.currentData()
        if not database_path or not object_name:
            return
        self._generation += 1
        generation = self._generation
        page_index = self._page_index
        self.status_label.setText("در حال خواندن صفحه…")
        self._launch(
            lambda: self.browser.read_page(
                str(database_path), str(object_name),
                page_index=page_index, page_size=self.PAGE_SIZE,
            ),
            lambda page: self._show_page(page, generation),
            generation=generation,
        )

    def _show_page(self, page: TablePage, generation: int) -> None:
        if generation != self._generation:
            return
        self._page = page
        self._render_schema(page.columns)
        self.data_table.clear()
        self.data_table.setColumnCount(len(page.columns))
        self.data_table.setHorizontalHeaderLabels([column.name for column in page.columns])
        self.data_table.setRowCount(len(page.rows))
        for row_index, row in enumerate(page.rows):
            for column_index, value in enumerate(row.values):
                display = self._display_value(value)
                item = QTableWidgetItem(display)
                item.setToolTip(self._tooltip_value(value))
                self.data_table.setItem(row_index, column_index, item)
        self.data_table.clearSelection()
        start = page.page_index * page.page_size + (1 if page.total_rows else 0)
        end = min((page.page_index + 1) * page.page_size, page.total_rows)
        self.page_label.setText(
            f"ردیف‌های {start} تا {end} از {page.total_rows}  ·  صفحه {page.page_index + 1}"
        )
        self.status_label.setText(
            f"{page.object_kind}: {page.object_name}  ·  {len(page.columns)} ستون  ·  "
            f"{page.total_rows} ردیف"
        )
        self._set_page_controls()

    def _render_schema(self, columns: tuple[ColumnInfo, ...]) -> None:
        self.schema_table.setRowCount(len(columns))
        for row, column in enumerate(columns):
            values = (
                column.name,
                column.declared_type or "—",
                "بله" if column.not_null else "خیر",
                str(column.primary_key_position) if column.primary_key_position else "—",
                self._display_value(column.default_value),
            )
            for index, value in enumerate(values):
                self.schema_table.setItem(row, index, QTableWidgetItem(value))

    def _previous_page(self) -> None:
        if self._page_index > 0:
            self._page_index -= 1
            self._load_page()

    def _next_page(self) -> None:
        if self._page is not None and (self._page_index + 1) * self.PAGE_SIZE < self._page.total_rows:
            self._page_index += 1
            self._load_page()

    def _selected_row_indices(self) -> list[int]:
        return sorted({index.row() for index in self.data_table.selectedIndexes()})

    def _update_delete_enabled(self) -> None:
        selected = self._selected_row_indices()
        identities_available = bool(
            self._page
            and self._page.object_kind == "table"
            and selected
            and all(self._page.rows[index].identity is not None for index in selected)
        )
        self.delete_button.setEnabled(bool(identities_available))

    def _show_selected_row(self) -> None:
        indices = self._selected_row_indices()
        if self._page is None or not indices:
            self.row_details.clear()
            return
        row = self._page.rows[indices[0]]
        content = {
            column.name: self._json_value(value)
            for column, value in zip(self._page.columns, row.values, strict=True)
        }
        rendered = json.dumps(content, ensure_ascii=False, indent=2, default=str)
        if len(rendered) > self.MAX_DETAIL_CHARACTERS:
            rendered = rendered[:self.MAX_DETAIL_CHARACTERS] + "\n… (بخش باقی‌مانده برای جلوگیری از کندی نمایش کوتاه شد)"
        self.row_details.setPlainText(rendered)

    def _delete_selected_rows(self) -> None:
        if self._page is None:
            return
        selected = self._selected_row_indices()
        identities = [
            self._page.rows[index].identity
            for index in selected
        ]
        if not selected or any(identity is None for identity in identities):
            return
        database_path = str(self.database_combo.currentData())
        object_name = self._page.object_name
        count = len(selected)
        answer = QMessageBox.warning(
            self,
            "تأیید حذف ردیف‌ها",
            f"{count} ردیف از جدول «{object_name}» حذف شود؟\n\n"
            "این تغییر برگشت‌پذیر نیست. اگر پایگاه‌داده رابطهٔ آبشاری داشته باشد، "
            "ممکن است ردیف‌های مرتبط هم حذف شوند. پیش از حذف از دادهٔ مهم نسخهٔ پشتیبان بگیرید.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.delete_button.setEnabled(False)
        self.status_label.setText("در حال حذف اتمی ردیف‌های تأییدشده…")
        self._generation += 1
        generation = self._generation
        self._launch(
            lambda: self.browser.delete_rows(
                database_path, object_name,
                [identity for identity in identities if identity is not None],
            ),
            lambda deleted: self._after_delete(deleted, generation),
            generation=generation,
        )

    def _after_delete(self, deleted: int, generation: int) -> None:
        if generation != self._generation:
            return
        self.status_label.setText(f"{deleted} ردیف حذف شد؛ صفحه در حال بازخوانی است…")
        self._load_page()

    def _set_page_controls(self) -> None:
        self.previous_button.setEnabled(self._page_index > 0)
        has_next = bool(
            self._page
            and (self._page_index + 1) * self.PAGE_SIZE < self._page.total_rows
        )
        self.next_button.setEnabled(has_next)
        self._update_delete_enabled()

    def _clear_content(self) -> None:
        self._page = None
        self.schema_table.setRowCount(0)
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)
        self.page_label.setText("—")
        self.row_details.clear()
        self._page_index = 0
        self._set_page_controls()

    @staticmethod
    def _display_value(value: Any) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bytes):
            return f"<BLOB · {len(value)} بایت>"
        rendered = str(value)
        return rendered if len(rendered) <= 400 else rendered[:397] + "…"

    @classmethod
    def _tooltip_value(cls, value: Any) -> str:
        if isinstance(value, bytes):
            return f"BLOB · {len(value)} بایت · نمونهٔ hex: {value[:128].hex()}"
        rendered = "NULL" if value is None else str(value)
        return rendered[:cls.MAX_DETAIL_CHARACTERS]

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, bytes):
            return {"type": "BLOB", "bytes": len(value), "hex_preview": value[:128].hex()}
        return value

    @staticmethod
    def _human_size(size_bytes: int) -> str:
        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KiB"
        return f"{size_bytes / (1024 * 1024):.1f} MiB"

    def shutdown(self) -> None:
        """Finish short SQLite tasks before the owning window is destroyed."""
        self._pool.waitForDone()
