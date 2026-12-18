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

    def test_import_policy_excludes_only_listed_paths_and_preserves_small_sources(self):
        source = self.root / "repo"
        paths = {
            ".repochatignore": "# Import the root project only\nvendor/project/\nconfig.toml\n",
            "vendor/project/README.md": "separate project",
            "vendor/keep.txt": "keep",
            ".pytest_cache/cache.txt": "generated",
            "data/schema.sql": "SELECT 1;",
            "config.toml": "local = true",
            "config.example.toml": "a=1",
            "empty.txt": "",
        }
        for name, content in paths.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        result = ingest_directory(source, self.config)
        entries = {entry["path"]: entry for entry in result.manifest["files"]}
        self.assertEqual(entries["vendor/project"]["reason"], "repository_import_policy")
        self.assertEqual(entries["config.toml"]["reason"], "repository_import_policy")
        self.assertEqual(entries[".pytest_cache"]["reason"], "cache_directory")
        self.assertEqual(entries["empty.txt"]["reason"], "empty_file")
        self.assertEqual(entries["data/schema.sql"]["status"], "accepted")
        self.assertEqual(entries["config.example.toml"]["status"], "accepted")
        self.assertEqual(entries["vendor/keep.txt"]["status"], "accepted")
        self.assertNotIn("vendor/project/README.md", entries)
        self.assertTrue(ingest_directory(source / "vendor/project", self.config).manifest["summary"]["accepted"])

    def test_zip_uses_import_policy_with_or_without_a_repository_wrapper(self):
        for prefix in ("", "repo-main/"):
            with self.subTest(prefix=prefix):
                archive_path = self.root / "repo.zip"
                with zipfile.ZipFile(archive_path, "w") as archive:
                    archive.writestr(prefix + ".repochatignore", "vendor/dep/\n")
                    archive.writestr(prefix + "vendor/dep/guide.md", "dependency guide")
                    archive.writestr(prefix + "README.md", "main guide")
                    archive.writestr(prefix + ".ruff_cache/cache.txt", "cache")
                    archive.writestr(prefix + "empty.txt", "")
                entries = {
                    row["path"]: row for row in ingest_zip(archive_path, self.config).manifest["files"]
                }
                self.assertEqual(entries[prefix + "vendor/dep/guide.md"]["reason"], "repository_import_policy")
                self.assertEqual(entries[prefix + ".ruff_cache/cache.txt"]["reason"], "cache_directory")
                self.assertEqual(entries[prefix + "empty.txt"]["reason"], "empty_file")
                self.assertEqual(entries[prefix + "README.md"]["status"], "accepted")

    def test_include_scope_applies_before_snapshot_copy_in_directory_and_zip(self):
        contents = {
            ".repochatignore": "include: src/core/\ninclude: docs/guide.md\nsrc/core/fixture.txt\n",
            "src/core/main.py": "print('included')",
            "src/core/fixture.txt": "explicitly excluded",
            "src/core_extra/main.py": "outside the selected directory",
            "docs/guide.md": "included guide",
            "docs/evaluation/questions.json": "excluded evaluation set",
        }
        source = self.root / "scope"
        for name, text in contents.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        archive_path = self.root / "scope.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name, text in contents.items():
                archive.writestr("scope/" + name, text)
        for result, prefix in ((ingest_directory(source, self.config), ""),
                               (ingest_zip(archive_path, self.config), "scope/")):
            with self.subTest(prefix=prefix):
                entries = {row["path"].removeprefix(prefix): row for row in result.manifest["files"]}
                self.assertEqual(
                    {name for name, row in entries.items() if row["status"] == "accepted"},
                    {"src/core/main.py", "docs/guide.md"},
                )
                self.assertEqual(entries["src/core/fixture.txt"]["reason"], "repository_import_policy")
                outside = "src/core_extra/main.py" if prefix else "src/core_extra"
                self.assertEqual(entries[outside]["reason"], "outside_repository_scope")
                self.assertFalse((result.snapshot_path / "source" / prefix / "docs/evaluation").exists())

    def test_include_scope_that_matches_no_file_fails_without_registering_a_snapshot(self):
        source = self.root / "wrong-scope"
        source.mkdir()
        (source / ".repochatignore").write_text("include: missing/\n", encoding="utf-8")
        (source / "guide.md").write_text("keep the data directory untouched", encoding="utf-8")
        with self.assertRaisesRegex(RepositoryIngestionError, "include paths"):
            ingest_directory(source, self.config)
        self.assertEqual(list((self.config.data_dir / "repositories").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
