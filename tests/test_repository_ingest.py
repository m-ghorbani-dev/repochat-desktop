import hashlib
import json
import os
import stat
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from app.core.config import AppConfig
from app.core.errors import RepositoryIngestionError
from app.repositories.ingest import ingest_directory, ingest_zip


class RepositoryIngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = AppConfig(
            data_dir=self.root / "app-data",
            max_file_bytes=1024 * 1024,
            max_repo_bytes=2 * 1024 * 1024,
            max_repo_files=100,
            max_archive_ratio=100,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_directory_creates_manifest_snapshot_and_excludes_secrets_and_binary(self):
        source = self.root / "sample"
        (source / "src").mkdir(parents=True)
        (source / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")
        (source / ".env").write_text("TOKEN=do-not-copy", encoding="utf-8")
        (source / "image.bin").write_bytes(b"\x00\x01binary")
        result = ingest_directory(source, self.config)

        self.assertTrue((result.snapshot_path / "source" / "src" / "main.py").is_file())
        self.assertFalse((result.snapshot_path / "source" / ".env").exists())
        entries = {entry["path"]: entry for entry in result.manifest["files"]}
        self.assertEqual(entries[".env"]["reason"], "sensitive_filename")
        self.assertEqual(entries["image.bin"]["reason"], "binary_file")
        self.assertEqual(entries["src/main.py"]["sha256"], hashlib.sha256(b"print('ok')\n").hexdigest())
        self.assertEqual(result.manifest["summary"]["accepted"], 1)

    def test_same_directory_reuses_content_addressed_snapshot(self):
        source = self.root / "repo"
        source.mkdir()
        (source / "README.md").write_text("hello", encoding="utf-8")
        first = ingest_directory(source, self.config)
        second = ingest_directory(source, self.config)
        self.assertEqual(first.snapshot_hash, second.snapshot_hash)
        self.assertEqual(first.snapshot_path, second.snapshot_path)
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)

    def test_folder_symlink_is_excluded_and_root_symlink_rejected(self):
        source = self.root / "repo"
        source.mkdir()
        target = self.root / "outside.txt"
        target.write_text("outside", encoding="utf-8")
        link = source / "link.txt"
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest("symlinks are unavailable on this platform")
        result = ingest_directory(source, self.config)
        self.assertEqual(result.manifest["files"][0]["reason"], "symlink")
        root_link = self.root / "repo-link"
        root_link.symlink_to(source, target_is_directory=True)
        with self.assertRaises(RepositoryIngestionError):
            ingest_directory(root_link, self.config)

    def test_zip_rejects_traversal_symlink_and_duplicate_paths(self):
        archive_path = self.root / "unsafe.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("src/main.py", "print('ok')")
            archive.writestr("../outside.txt", "escape")
            archive.writestr("src/./main.py", "duplicate")
            link = zipfile.ZipInfo("linked.txt")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(link, "target.txt")
        result = ingest_zip(archive_path, self.config)
        entries = {entry["path"]: entry for entry in result.manifest["files"]}
        self.assertTrue((result.snapshot_path / "source" / "src" / "main.py").is_file())
        self.assertIn("unsafe_path", [entry.get("reason") for entry in result.manifest["files"]])
        self.assertIn("duplicate_path", [entry.get("reason") for entry in result.manifest["files"]])
        self.assertEqual(entries["linked.txt"]["reason"], "symlink")
        self.assertFalse((self.root / "outside.txt").exists())

    def test_zip_enforces_compression_ratio_and_size_limits(self):
        archive_path = self.root / "large-ratio.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("repeated.txt", "A" * 50000)
        limited_config = replace(self.config, max_archive_ratio=5)
        result = ingest_zip(archive_path, limited_config)
        self.assertEqual(result.manifest["files"][0]["reason"], "compression_ratio_limit")

        oversize_path = self.root / "oversize.zip"
        with zipfile.ZipFile(oversize_path, "w") as archive:
            archive.writestr("too-large.txt", "x" * 2000)
        tiny_config = replace(self.config, max_file_bytes=100)
        oversize = ingest_zip(oversize_path, tiny_config)
        self.assertEqual(oversize.manifest["files"][0]["reason"], "file_size_limit")

    def test_manifest_and_repository_record_are_json_and_database_persisted(self):
        source = self.root / "repo"
        source.mkdir()
        (source / "file.txt").write_text("persist me", encoding="utf-8")
        result = ingest_directory(source, self.config)
        persisted = json.loads((result.snapshot_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted["snapshot_hash"], result.snapshot_hash)
        import sqlite3
        with sqlite3.connect(self.config.database_path) as connection:
            row = connection.execute("SELECT snapshot_hash, source_kind FROM repositories").fetchone()
        self.assertEqual(row, (result.snapshot_hash, "directory"))

    def test_directory_never_ingests_the_application_data_directory_into_itself(self):
        source = self.root / "repo"
        source.mkdir()
        (source / "main.py").write_text("print('ok')\n", encoding="utf-8")
        config = replace(self.config, data_dir=source / "data")
        first = ingest_directory(source, config)
        second = ingest_directory(source, config)

        entries = {entry["path"]: entry for entry in second.manifest["files"]}
        self.assertIn("main.py", entries)
        self.assertEqual(entries["data"]["reason"], "application_data_directory")
        self.assertFalse(
            any(path.startswith("data/") for path in entries),
            "snapshots inside data_dir must not be copied into a new snapshot",
        )
        self.assertEqual(first.snapshot_hash, second.snapshot_hash)

    def test_directory_never_ingests_the_application_model_directory(self):
        source = self.root / "repo"
        (source / "models" / "checkpoint").mkdir(parents=True)
        (source / "models" / "checkpoint" / "weights.bin").write_bytes(b"\x00" * 16)
        (source / "main.py").write_text("print('ok')\n", encoding="utf-8")
        config = replace(
            self.config,
            project_root=source,
            answer_model_path=source / "models" / "checkpoint",
        )

        result = ingest_directory(source, config)

        entries = {entry["path"]: entry for entry in result.manifest["files"]}
        self.assertIn("main.py", entries)
        self.assertEqual(entries["models"]["reason"], "application_model_directory")
        self.assertFalse(any(path.startswith("models/") for path in entries))
if __name__ == "__main__":
    unittest.main()
