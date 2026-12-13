from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.ui.repoc_dashboard.database_browser import (
    DatabaseBrowserError,
    RowIdentity,
    SQLiteBrowser,
)
from app.ui.repoc_dashboard.database_browser_panel import DatabaseBrowserPanel


class SQLiteBrowserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"
        self.root.mkdir()
        self.path = self.root / "nested" / "history.sqlite3"
        self.path.parent.mkdir()
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                'CREATE TABLE "odd"" table" '
                '(id INTEGER PRIMARY KEY, title TEXT NOT NULL, payload BLOB)'
            )
            connection.executemany(
                'INSERT INTO "odd"" table" (title, payload) VALUES (?, ?)',
                [("first", b"\x00\x01"), ("second", b"data"), ("third", None)],
            )
            connection.execute(
                'CREATE VIEW "read view" AS SELECT id, title FROM "odd"" table"'
            )
        self.browser = SQLiteBrowser(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_discovers_nested_database_and_paginates_schema_and_rows(self):
        files = self.browser.discover_databases()
        self.assertEqual([item.path for item in files], [self.path.resolve()])

        objects = self.browser.list_objects(self.path)
        self.assertEqual({(item.name, item.kind) for item in objects}, {
            ('odd" table', "table"), ("read view", "view"),
        })
        page = self.browser.read_page(self.path, 'odd" table', page_size=2)
        self.assertEqual(page.total_rows, 3)
        self.assertEqual([row.values[1] for row in page.rows], ["first", "second"])
        self.assertEqual(page.columns[1].name, "title")
        self.assertEqual(page.rows[0].identity.strategy, "rowid")
        next_page = self.browser.read_page(self.path, 'odd" table', page_index=1, page_size=2)
        self.assertEqual([row.values[1] for row in next_page.rows], ["third"])

    def test_discovery_skips_uninspectable_nested_paths(self):
        from unittest import mock

        (self.root / "broken").mkdir()
        original = Path.is_symlink

        def flaky(path):
            if path.name == "broken":
                raise OSError(36, "File name too long")
            return original(path)

        with mock.patch.object(Path, "is_symlink", flaky):
            files = self.browser.discover_databases()
        self.assertEqual([item.path for item in files], [self.path.resolve()])

    def test_inspection_uses_read_only_connection(self):
        with self.browser._connection(self.path, read_only=True) as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute('DELETE FROM "odd"" table" WHERE id = 1')
        page = self.browser.read_page(self.path, 'odd" table')
        self.assertEqual(page.total_rows, 3)

    def test_view_cannot_be_deleted_and_row_has_no_delete_identity(self):
        page = self.browser.read_page(self.path, "read view")
        self.assertIsNone(page.rows[0].identity)
        with self.assertRaisesRegex(DatabaseBrowserError, "view"):
            self.browser.delete_rows(self.path, "read view", [RowIdentity("rowid", (1,))])

    def test_delete_is_atomic_and_refuses_a_stale_row(self):
        page = self.browser.read_page(self.path, 'odd" table')
        valid = page.rows[0].identity
        self.assertIsNotNone(valid)
        with self.assertRaisesRegex(DatabaseBrowserError, "تغییر کرده"):
            self.browser.delete_rows(
                self.path, 'odd" table',
                [valid, RowIdentity("rowid", (999999,))],
            )
        self.assertEqual(self.browser.read_page(self.path, 'odd" table').total_rows, 3)

        deleted = self.browser.delete_rows(self.path, 'odd" table', [valid])
        self.assertEqual(deleted, 1)
        remaining = self.browser.read_page(self.path, 'odd" table')
        self.assertEqual([row.values[1] for row in remaining.rows], ["second", "third"])

    def test_without_rowid_table_uses_composite_primary_key_for_deletion(self):
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "CREATE TABLE composite_rows (key_a TEXT, key_b INTEGER, value TEXT, "
                "PRIMARY KEY(key_a, key_b)) WITHOUT ROWID"
            )
            connection.executemany(
                "INSERT INTO composite_rows VALUES (?, ?, ?)",
                [("a", 1, "remove"), ("b", 2, "keep")],
            )
        page = self.browser.read_page(self.path, "composite_rows")
        self.assertEqual(page.rows[0].identity, RowIdentity("primary_key", ("a", 1)))
        self.assertEqual(
            self.browser.delete_rows(self.path, "composite_rows", [page.rows[0].identity]), 1
        )
        remaining = self.browser.read_page(self.path, "composite_rows")
        self.assertEqual([row.values[2] for row in remaining.rows], ["keep"])

    def test_rejects_path_outside_data_directory_and_corrupt_database(self):
        outside = Path(self.tmp.name) / "outside.db"
        sqlite3.connect(outside).close()
        with self.assertRaises(DatabaseBrowserError):
            self.browser.list_objects(outside)

        corrupt = self.root / "corrupt.db"
        corrupt.write_bytes(b"not a sqlite database")
        with self.assertRaises(DatabaseBrowserError):
            self.browser.list_objects(corrupt)

    def test_discovery_skips_symlinked_database(self):
        outside = Path(self.tmp.name) / "linked.sqlite"
        sqlite3.connect(outside).close()
        link = self.root / "linked.sqlite"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are unavailable")
        self.assertNotIn(link.resolve(), [item.path for item in self.browser.discover_databases()])


class DatabaseBrowserPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_panel_loads_schema_and_deletes_only_after_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database_path = root / "app.sqlite3"
            with sqlite3.connect(database_path) as connection:
                connection.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT)")
                connection.executemany(
                    "INSERT INTO records(value) VALUES (?)", [("keep",), ("remove",)]
                )

            panel = DatabaseBrowserPanel(str(root))
            try:
                panel.show()
                self.app.processEvents()
                self._wait_until(lambda: panel._page is not None)
                self.assertEqual(panel._page.total_rows, 2)
                self.assertEqual(panel.schema_table.rowCount(), 2)
                panel.data_table.setFocus()
                target = panel.data_table.visualItemRect(panel.data_table.item(1, 0)).center()
                QTest.mouseClick(panel.data_table.viewport(), Qt.MouseButton.LeftButton, pos=target)
                self.app.processEvents()
                self.assertTrue(
                    panel.delete_button.isEnabled(),
                    msg=(
                        f"selected={panel._selected_row_indices()}, "
                        f"rows={panel.data_table.rowCount()}, "
                        f"kind={panel._page.object_kind}, "
                        f"identities={[row.identity for row in panel._page.rows]}"
                    ),
                )
                with patch.object(
                    QMessageBox, "warning", return_value=QMessageBox.StandardButton.Cancel
                ):
                    panel._delete_selected_rows()
                with sqlite3.connect(database_path) as connection:
                    self.assertEqual(
                        connection.execute("SELECT COUNT(*) FROM records").fetchone()[0], 2
                    )
                with patch.object(
                    QMessageBox, "warning", return_value=QMessageBox.StandardButton.Yes
                ):
                    panel._delete_selected_rows()
                self._wait_until(
                    lambda: panel._page is not None and panel._page.total_rows == 1
                )
                with sqlite3.connect(database_path) as connection:
                    values = connection.execute("SELECT value FROM records").fetchall()
                self.assertEqual(values, [("keep",)])
            finally:
                panel.shutdown()
                panel.close()
                self.app.processEvents()

    def _wait_until(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("asynchronous SQLite panel operation timed out")


if __name__ == "__main__":
    unittest.main()
