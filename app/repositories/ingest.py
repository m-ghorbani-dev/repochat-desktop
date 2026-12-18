"""Safe folder/ZIP intake for the local prototype.

This module copies regular accepted files into content-addressed snapshots. It
never extracts archives with ZipFile.extract and never executes repository data.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import shutil
import stat
import tempfile
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable

from app.core.config import AppConfig
from app.core.errors import RepositoryIngestionError, RepositoryScopeError
from app.storage.database import initialize_database


PIPELINE_VERSION = "ingest-v3"
CHUNK_SIZE = 1024 * 1024
SAMPLE_SIZE = 8192
EXCLUDED_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv"}
CACHE_DIRS = {".pytest_cache", ".mypy_cache", ".ruff_cache"}
IMPORT_POLICY = ".repochatignore"
MAX_IMPORT_POLICY_BYTES = 64 * 1024
TEXT_SUFFIXES = {
    ".txt", ".md", ".rst", ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".java",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php",
    ".swift", ".kt", ".kts", ".scala", ".html", ".htm", ".css", ".scss", ".json",
    ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".sql", ".sh",
    ".bat", ".ps1", ".dockerfile", ".make", ".ipynb", ".tex", ".csv", ".tsv",
    ".bash", ".cxx", ".mjs", ".cjs", ".mts", ".cts", ".rake", ".sc",
    ".ex", ".exs", ".f", ".for", ".f90", ".f95", ".f03", ".groovy",
    ".jl", ".lua", ".m", ".mm", ".psm1", ".psd1", ".v", ".sv", ".zig",
}


@dataclass(frozen=True, slots=True)
class IngestResult:
    repository_id: str
    snapshot_hash: str
    snapshot_path: Path
    manifest: dict[str, object]
    reused: bool


def _safe_relative(raw_name: str) -> str | None:
    """Normalize a user/archive path, returning None for unsafe names."""
    if not raw_name or "\\" in raw_name or "\x00" in raw_name:
        return None
    name = unicodedata.normalize("NFC", raw_name)
    if name.startswith("/") or (len(name) >= 2 and name[1] == ":"):
        return None
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    if any(any(ord(char) < 32 for char in part) for part in path.parts):
        return None
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class _ImportPolicy:
    excluded: frozenset[str] = frozenset()
    included: frozenset[str] = frozenset()
    include_parents: frozenset[str] = frozenset()

    def exclusion_reason(self, path: str, *, is_directory: bool = False) -> str | None:
        if path == IMPORT_POLICY:
            return "repository_import_policy"
        if not self.excluded and not self.included:
            return None
        path_and_parents = {path, *(str(parent) for parent in PurePosixPath(path).parents)}
        if not self.excluded.isdisjoint(path_and_parents):
            return "repository_import_policy"
        if self.included and self.included.isdisjoint(path_and_parents):
            if not is_directory or path not in self.include_parents:
                return "outside_repository_scope"
        return None


def _read_import_policy(source: BinaryIO) -> _ImportPolicy:
    data = source.read(MAX_IMPORT_POLICY_BYTES + 1)
    if len(data) > MAX_IMPORT_POLICY_BYTES:
        raise RepositoryIngestionError(f"{IMPORT_POLICY} exceeds 64 KiB")
    excluded: set[str] = set()
    included: set[str] = set()
    try:
        for line in data.decode("utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            is_include = line.startswith("include:")
            path = line.removeprefix("include:").strip() if is_include else line
            relative = _safe_relative(path.rstrip("/"))
            if relative is None or relative == "." or any(char in path for char in "*?[]"):
                raise RepositoryIngestionError(f"{IMPORT_POLICY} requires literal repository-relative paths")
            (included if is_include else excluded).add(relative)
    except UnicodeDecodeError as exc:
        raise RepositoryIngestionError(f"{IMPORT_POLICY} must be UTF-8") from exc
    parents = frozenset(str(parent) for path in included for parent in PurePosixPath(path).parents)
    return _ImportPolicy(frozenset(excluded), frozenset(included), parents)


def _directory_exclusion(name: str) -> str | None:
    name = name.casefold()
    if name in CACHE_DIRS:
        return "cache_directory"
    if name in EXCLUDED_DIRS:
        return "generated_or_vcs_directory"
    return None


def _is_secret_path(relative_path: str) -> bool:
    path = PurePosixPath(relative_path)
    parts = {part.casefold() for part in path.parts}
    name = path.name.casefold()
    return (
        ".aws" in parts
        or ".ssh" in parts
        or name == ".env"
        or name.startswith(".env.")
        or name in {"credentials", "credentials.json", "secrets.json"}
        or path.suffix.casefold() in {".pem", ".key", ".p12", ".pfx"}
    )


def _classify(head: bytes, relative_path: str) -> str:
    suffix = PurePosixPath(relative_path).suffix.casefold()
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".docx":
        return "docx" if head.startswith(b"PK\x03\x04") else "binary"
    if b"\x00" in head:
        return "binary"
    if suffix in TEXT_SUFFIXES or not head:
        return "text"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "text"


def _entry(
    relative_path: str,
    *,
    status: str,
    reason: str | None = None,
    size_bytes: int = 0,
    sha256: str | None = None,
    classification: str = "unknown",
) -> dict[str, object]:
    result: dict[str, object] = {
        "path": relative_path,
        "status": status,
        "size_bytes": size_bytes,
        "classification": classification,
    }
    if reason:
        result["reason"] = reason
    if sha256:
        result["sha256"] = sha256
    return result


def _copy_stream(
    source: BinaryIO,
    destination: Path,
    *,
    relative_path: str,
    max_file_bytes: int,
    remaining_repo_bytes: int,
) -> tuple[str, str, int]:
    """Copy one stream into staging and return digest, class, and byte count."""
    digest = hashlib.sha256()
    total = 0
    head = bytearray()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("xb") as output:
            while True:
                block = source.read(CHUNK_SIZE)
                if not block:
                    break
                total += len(block)
                if total > max_file_bytes:
                    raise _LimitExceeded("file_too_large")
                if total > remaining_repo_bytes:
                    raise _LimitExceeded("repository_too_large")
                if len(head) < SAMPLE_SIZE:
                    head.extend(block[: SAMPLE_SIZE - len(head)])
                digest.update(block)
                output.write(block)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    classification = _classify(bytes(head), relative_path)
    if classification == "binary":
        destination.unlink(missing_ok=True)
    return digest.hexdigest(), classification, total


class _LimitExceeded(Exception):
    pass


def _safe_folder_file(path: Path) -> BinaryIO:
    """Open a regular file without following a final-component symlink."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    file_stat = os.fstat(descriptor)
    if not stat.S_ISREG(file_stat.st_mode):
        os.close(descriptor)
        raise OSError("not a regular file")
    return os.fdopen(descriptor, "rb")


def _snapshot_root(config: AppConfig) -> Path:
    return config.data_dir / "repositories"


def _hash_manifest_files(files: list[dict[str, object]]) -> str:
    digest = hashlib.sha256()
    digest.update(PIPELINE_VERSION.encode("ascii"))
    for item in sorted(files, key=lambda row: str(row["path"]).casefold()):
        path_bytes = str(item["path"]).encode("utf-8")
        status_bytes = str(item["status"]).encode("ascii")
        digest.update(len(path_bytes).to_bytes(8, "big"))
        digest.update(path_bytes)
        digest.update(status_bytes)
        digest.update(str(item.get("reason", "")).encode("ascii") + b"\0")
        digest.update(int(item["size_bytes"]).to_bytes(8, "big"))
        digest.update(str(item.get("sha256", "")).encode("ascii"))
    return digest.hexdigest()


def _persist_snapshot(
    config: AppConfig,
    *,
    source_kind: str,
    stage: Path,
    files: list[dict[str, object]],
    accepted_bytes: int,
) -> IngestResult:
    snapshot_hash = _hash_manifest_files(files)
    repository_id = uuid.uuid5(uuid.NAMESPACE_URL, f"repo-snapshot:{snapshot_hash}").hex
    repository_parent = _snapshot_root(config) / repository_id
    destination = repository_parent / snapshot_hash
    source_dir = stage / "source"
    accepted = sum(item["status"] == "accepted" for item in files)
    excluded = len(files) - accepted
    manifest: dict[str, object] = {
        "manifest_version": 1,
        "repository_id": repository_id,
        "snapshot_hash": snapshot_hash,
        "pipeline_version": PIPELINE_VERSION,
        "source_kind": source_kind,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": {"files_total": len(files), "accepted": accepted, "excluded": excluded, "accepted_bytes": accepted_bytes},
        "files": sorted(files, key=lambda row: str(row["path"]).casefold()),
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    reused = destination.exists()
    try:
        repository_parent.mkdir(parents=True, exist_ok=True)
        if reused:
            if destination.is_symlink() or not (destination / "source").is_dir():
                raise RepositoryIngestionError("Existing snapshot path is invalid")
            existing_manifest_path = destination / "manifest.json"
            if not existing_manifest_path.is_file() or existing_manifest_path.is_symlink():
                raise RepositoryIngestionError("Existing snapshot manifest is missing")
            manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
            if manifest.get("snapshot_hash") != snapshot_hash:
                raise RepositoryIngestionError("Existing snapshot manifest does not match its path")
            shutil.rmtree(stage)
        else:
            os.replace(stage, destination)

        initialize_database(config.database_path)
        import sqlite3

        with sqlite3.connect(config.database_path, timeout=5.0) as connection:
            connection.execute(
                """INSERT OR IGNORE INTO repositories
                   (id, name, snapshot_hash, pipeline_version, source_kind, status)
                   VALUES (?, ?, ?, ?, ?, 'registered')""",
                (repository_id, repository_id[:12], snapshot_hash, PIPELINE_VERSION, source_kind),
            )
    except RepositoryIngestionError:
        raise
    except (OSError, sqlite3.Error, ValueError, json.JSONDecodeError) as exc:
        raise RepositoryIngestionError("Could not persist repository snapshot") from exc

    return IngestResult(repository_id, snapshot_hash, destination, manifest, reused)


def _new_stage(config: AppConfig) -> Path:
    root = _snapshot_root(config)
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    (stage / "source").mkdir()
    return stage


def _finish_record(
    files: list[dict[str, object]],
    relative_path: str,
    *,
    source: BinaryIO | None,
    stage: Path,
    config: AppConfig,
    accepted_bytes: int,
    declared_size: int | None = None,
) -> int:
    if _is_secret_path(relative_path):
        files.append(_entry(relative_path, status="excluded", reason="sensitive_filename"))
        return accepted_bytes
    if declared_size is not None and declared_size > config.max_file_bytes:
        files.append(_entry(relative_path, status="excluded", reason="file_size_limit", size_bytes=declared_size))
        return accepted_bytes
    if declared_size is not None and declared_size > config.max_repo_bytes - accepted_bytes:
        files.append(_entry(relative_path, status="excluded", reason="repository_size_limit", size_bytes=declared_size))
        return accepted_bytes
    if source is None:
        files.append(_entry(relative_path, status="excluded", reason="unreadable"))
        return accepted_bytes

    destination = stage / "source" / Path(*PurePosixPath(relative_path).parts)
    try:
        file_hash, classification, actual_size = _copy_stream(
            source,
            destination,
            relative_path=relative_path,
            max_file_bytes=config.max_file_bytes,
            remaining_repo_bytes=config.max_repo_bytes - accepted_bytes,
        )
    except _LimitExceeded as exc:
        files.append(_entry(relative_path, status="excluded", reason=str(exc), size_bytes=declared_size or 0))
        return accepted_bytes
    except (OSError, RuntimeError, zipfile.BadZipFile):
        files.append(_entry(relative_path, status="error", reason="read_error", size_bytes=declared_size or 0))
        return accepted_bytes

    if classification == "binary":
        files.append(_entry(relative_path, status="excluded", reason="binary_file", size_bytes=actual_size, sha256=file_hash, classification=classification))
        return accepted_bytes
    if actual_size == 0:
        destination.unlink()
        files.append(_entry(relative_path, status="excluded", reason="empty_file", classification=classification))
        return accepted_bytes
    files.append(_entry(relative_path, status="accepted", size_bytes=actual_size, sha256=file_hash, classification=classification))
    return accepted_bytes + actual_size


def _managed_model_roots(config: AppConfig) -> set[Path]:
    """Model directories the application owns, when they live inside the project."""
    project_root = config.project_root.resolve()
    roots: set[Path] = set()
    for configured in (
        config.answer_model_path,
        config.simple_model_path,
        config.analytical_model_path,
        config.embedding_model_path,
    ):
        if configured is None:
            continue
        parent = Path(configured).expanduser().resolve().parent
        if parent != project_root and parent.is_relative_to(project_root):
            roots.add(parent)
    return roots


def ingest_directory(source_path: str | Path, config: AppConfig) -> IngestResult:
    """Create/reuse a snapshot from a local directory without following symlinks."""
    input_root = Path(source_path).expanduser()
    if input_root.is_symlink() or not input_root.is_dir():
        raise RepositoryIngestionError("Input is not a local directory")
    source_root = input_root.resolve()
    data_root = config.data_dir.resolve()
    if source_root.is_relative_to(data_root):
        raise RepositoryIngestionError("Cannot import the application's data directory or its contents")
    model_roots = _managed_model_roots(config)
    stage = _new_stage(config)
    files: list[dict[str, object]] = []
    accepted_bytes = 0
    seen: set[str] = set()
    count = 0

    def on_walk_error(_error: OSError) -> None:
        raise RepositoryIngestionError("A directory could not be inspected")

    try:
        policy_path = source_root / IMPORT_POLICY
        policy = _ImportPolicy()
        if not policy_path.is_symlink() and policy_path.is_file():
            with _safe_folder_file(policy_path) as handle:
                policy = _read_import_policy(handle)
        for current, directories, filenames in os.walk(source_root, topdown=True, followlinks=False, onerror=on_walk_error):
            current_path = Path(current)
            kept_dirs = []
            for name in sorted(directories):
                child = current_path / name
                relative = _safe_relative(child.relative_to(source_root).as_posix())
                if relative is None:
                    files.append(_entry(child.relative_to(source_root).as_posix(), status="excluded", reason="unsafe_path"))
                elif child.is_symlink():
                    files.append(_entry(relative, status="excluded", reason="symlink"))
                elif child.resolve() == data_root:
                    # Never ingest the application's own snapshots/indexes into a new
                    # snapshot: a source that contains data_dir would otherwise copy
                    # itself recursively on every import.
                    files.append(_entry(relative, status="excluded", reason="application_data_directory"))
                elif child.resolve() in model_roots:
                    # Bundled model weights are multi-gigabyte binaries managed by the
                    # application, not repository content; importing the project folder
                    # itself would otherwise hit the repository size limit.
                    files.append(_entry(relative, status="excluded", reason="application_model_directory"))
                elif reason := policy.exclusion_reason(relative, is_directory=True):
                    files.append(_entry(relative, status="excluded", reason=reason))
                elif reason := _directory_exclusion(name):
                    files.append(_entry(relative, status="excluded", reason=reason))
                else:
                    kept_dirs.append(name)
            directories[:] = kept_dirs

            for name in sorted(filenames):
                count += 1
                if count > config.max_repo_files:
                    raise RepositoryIngestionError("Repository file-count limit exceeded")
                source_file = current_path / name
                raw_relative = source_file.relative_to(source_root).as_posix()
                relative = _safe_relative(raw_relative)
                if relative is None:
                    files.append(_entry(raw_relative, status="excluded", reason="unsafe_path"))
                    continue
                collision_key = relative.casefold()
                if collision_key in seen:
                    files.append(_entry(relative, status="excluded", reason="duplicate_path"))
                    continue
                seen.add(collision_key)
                try:
                    metadata = source_file.lstat()
                    if stat.S_ISLNK(metadata.st_mode):
                        files.append(_entry(relative, status="excluded", reason="symlink"))
                        continue
                    if not stat.S_ISREG(metadata.st_mode):
                        files.append(_entry(relative, status="excluded", reason="not_regular_file"))
                        continue
                    if reason := policy.exclusion_reason(relative):
                        files.append(_entry(relative, status="excluded", reason=reason))
                        continue
                    with _safe_folder_file(source_file) as handle:
                        accepted_bytes = _finish_record(
                            files, relative, source=handle, stage=stage, config=config,
                            accepted_bytes=accepted_bytes, declared_size=metadata.st_size,
                        )
                except RepositoryIngestionError:
                    raise
                except OSError:
                    files.append(_entry(relative, status="error", reason="read_error"))

        if policy.included and not accepted_bytes:
            raise RepositoryScopeError(f"No accepted files matched the include paths in {IMPORT_POLICY}")
        return _persist_snapshot(config, source_kind="directory", stage=stage, files=files, accepted_bytes=accepted_bytes)
    except RepositoryIngestionError:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise RepositoryIngestionError("Could not scan local directory") from exc


def _zip_mode_is_regular(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    kind = stat.S_IFMT(mode)
    return kind in {0, stat.S_IFREG}


def _zip_import_policy(archive: zipfile.ZipFile, infos: list[zipfile.ZipInfo]) -> tuple[str, _ImportPolicy]:
    paths = {info.filename: _safe_relative(info.filename) for info in infos}
    valid_paths = [path for path in paths.values() if path is not None]
    roots = {path.partition("/")[0] for path in valid_paths}
    prefix = ""
    if len(roots) == 1 and all("/" in path for path in valid_paths):
        prefix = next(iter(roots)) + "/"
    policy_name = prefix + IMPORT_POLICY
    policies = [info for info in infos if paths[info.filename] == policy_name and _zip_mode_is_regular(info)]
    if not policies:
        return prefix, _ImportPolicy()
    if len(policies) != 1 or policies[0].flag_bits & 0x1:
        raise RepositoryIngestionError(f"ZIP contains an ambiguous or encrypted {IMPORT_POLICY}")
    with archive.open(policies[0], "r") as policy:
        return prefix, _read_import_policy(policy)


def ingest_zip(archive_path: str | Path, config: AppConfig) -> IngestResult:
    """Create/reuse a snapshot from a ZIP using safe streaming, never extract()."""
    input_zip = Path(archive_path).expanduser()
    if input_zip.is_symlink() or not input_zip.is_file():
        raise RepositoryIngestionError("Input is not a local ZIP file")
    zip_path = input_zip.resolve()
    stage = _new_stage(config)
    files: list[dict[str, object]] = []
    accepted_bytes = 0
    seen: set[str] = set()

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if len(infos) > config.max_repo_files:
                raise RepositoryIngestionError("Archive file-count limit exceeded")
            prefix, policy = _zip_import_policy(archive, infos)
            for info in infos:
                raw_name = info.filename.rstrip("/")
                relative = _safe_relative(raw_name)
                if relative is None:
                    files.append(_entry(raw_name, status="excluded", reason="unsafe_path", size_bytes=info.file_size))
                    continue
                collision_key = relative.casefold()
                if collision_key in seen:
                    files.append(_entry(relative, status="excluded", reason="duplicate_path", size_bytes=info.file_size))
                    continue
                seen.add(collision_key)
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    files.append(_entry(relative, status="excluded", reason="symlink", size_bytes=info.file_size))
                    continue
                if not _zip_mode_is_regular(info):
                    files.append(_entry(relative, status="excluded", reason="not_regular_file", size_bytes=info.file_size))
                    continue
                parents = PurePosixPath(relative).parts[:-1]
                if reason := policy.exclusion_reason(relative.removeprefix(prefix)):
                    files.append(_entry(relative, status="excluded", reason=reason))
                    continue
                reason = next((reason for part in parents if (reason := _directory_exclusion(part))), None)
                if reason:
                    files.append(_entry(relative, status="excluded", reason=reason))
                    continue
                if info.flag_bits & 0x1:
                    files.append(_entry(relative, status="error", reason="encrypted_archive_member", size_bytes=info.file_size))
                    continue
                if info.file_size and info.compress_size == 0:
                    files.append(_entry(relative, status="excluded", reason="compression_ratio_limit", size_bytes=info.file_size))
                    continue
                ratio = info.file_size / max(info.compress_size, 1)
                if ratio > config.max_archive_ratio:
                    files.append(_entry(relative, status="excluded", reason="compression_ratio_limit", size_bytes=info.file_size))
                    continue
                if PurePosixPath(relative).suffix.casefold() in {".zip", ".tar", ".gz", ".7z", ".rar"}:
                    files.append(_entry(relative, status="excluded", reason="nested_archive", size_bytes=info.file_size))
                    continue
                try:
                    with archive.open(info, "r") as handle:
                        accepted_bytes = _finish_record(
                            files, relative, source=handle, stage=stage, config=config,
                            accepted_bytes=accepted_bytes, declared_size=info.file_size,
                        )
                except (OSError, RuntimeError, zipfile.BadZipFile, zipfile.LargeZipFile):
                    files.append(_entry(relative, status="error", reason="read_error", size_bytes=info.file_size))

        if policy.included and not accepted_bytes:
            raise RepositoryScopeError(f"No accepted files matched the include paths in {IMPORT_POLICY}")
        return _persist_snapshot(config, source_kind="zip", stage=stage, files=files, accepted_bytes=accepted_bytes)
    except RepositoryIngestionError:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise RepositoryIngestionError("ZIP archive could not be read") from exc
    except Exception as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise RepositoryIngestionError("Could not process ZIP archive") from exc

