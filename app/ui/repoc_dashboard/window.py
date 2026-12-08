"""Top-level product window for the workbench and live workflow monitor."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QMainWindow, QTabWidget

from app.ui.repoc_dashboard.dashboard import Dashboard
from app.ui.repoc_dashboard.database_browser_panel import DatabaseBrowserPanel
from app.ui.repoc_dashboard.runtime import RepoChatRuntime
from app.ui.repoc_dashboard.settings_panel import SettingsPanel
from app.ui.repoc_dashboard.workbench import RepositoryChatPanel


class RepoChatWindow(QMainWindow):
    def __init__(self, runtime: RepoChatRuntime) -> None:
        super().__init__()
        self.runtime = runtime
        self.setWindowTitle("RepoChat — دستیار محلی مخزن")
        self.resize(1320, 900)
        self.setMinimumSize(900, 680)
        self.tabs = QTabWidget(self)
        self.workbench = RepositoryChatPanel(runtime, self.tabs)
        self.database_browser = DatabaseBrowserPanel(str(runtime.config.data_dir), self.tabs)
        self.settings = SettingsPanel(runtime, self.tabs)
        self.monitor = Dashboard(parent=self.tabs)
        self.monitor.bind_workflow_engine(runtime.engine)
        self.tabs.addTab(self.workbench, "مخزن و گفت‌وگو")
        self.tabs.addTab(self.database_browser, "پایگاه‌های داده")
        self.tabs.addTab(self.monitor, "نظارت زنده بر workflow")
        self.tabs.addTab(self.settings, "تنظیمات محلی")
        self.setCentralWidget(self.tabs)
        self.setStyleSheet("""
            QMainWindow, QTabWidget::pane { background: #f3f6fb; color: #172033; }
            QWidget { color: #243247; font-size: 13px; }
            QTabWidget::pane { border: 1px solid #d8e0ec; border-radius: 10px; }
            QComboBox, QLineEdit, QTextEdit, QTextBrowser, QDoubleSpinBox {
                background: #ffffff; color: #172033; border: 1px solid #c7d2e0;
                border-radius: 7px; padding: 7px 9px;
            }
            QComboBox:focus, QLineEdit:focus, QTextEdit:focus, QTextBrowser:focus,
            QDoubleSpinBox:focus { border: 2px solid #3b82f6; padding: 6px 8px; }
            QTableWidget {
                background: #ffffff; alternate-background-color: #f7f9fc;
                color: #172033; gridline-color: #e1e7ef;
                border: 1px solid #d6deea; border-radius: 6px;
                selection-background-color: #dbeafe; selection-color: #172033;
            }
            QHeaderView::section {
                background: #edf2f8; color: #334155; padding: 6px 8px;
                border: 0; border-bottom: 1px solid #d6deea; font-weight: 600;
            }
            QComboBox::drop-down { border: 0; width: 26px; }
            QComboBox QAbstractItemView {
                background: #ffffff; color: #172033; selection-background-color: #dbeafe;
                selection-color: #1d4ed8; border: 1px solid #c7d2e0;
            }
            QPushButton { background: #2563eb; color: #ffffff; padding: 8px 14px;
                          border: 1px solid #1d4ed8; border-radius: 7px; font-weight: 600; }
            QPushButton:hover { background: #1d4ed8; }
            QPushButton:pressed { background: #1e40af; }
            QPushButton:disabled { color: #8793a5; background: #e7ecf3;
                                   border-color: #d5deea; }
            QTabBar::tab { background: #e8edf5; color: #46566d; padding: 10px 18px;
                           border: 1px solid #d8e0ec; border-bottom: 0;
                           border-top-left-radius: 8px; border-top-right-radius: 8px; }
            QTabBar::tab:selected { background: #ffffff; color: #1d4ed8;
                                    font-weight: 700; }
            QTabBar::tab:hover:!selected { background: #f8faff; color: #1e40af; }
            QScrollBar:vertical { background: transparent; width: 12px; margin: 2px; }
            QScrollBar::handle:vertical { background: #b7c4d6; min-height: 28px;
                                          border-radius: 5px; }
            QScrollBar::handle:vertical:hover { background: #8da1bb; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QToolTip { background: #172033; color: #ffffff; border: 1px solid #334155;
                       padding: 5px; }
        """)

    def closeEvent(self, event: Any) -> None:
        self.workbench.shutdown()
        self.database_browser.shutdown()
        self.settings.shutdown()
        self.monitor.shutdown()
        self.runtime.close(wait=True)
        super().closeEvent(event)
