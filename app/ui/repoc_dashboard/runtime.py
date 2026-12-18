"""Composition root for the local PySide6 RepoChat application."""

from __future__ import annotations

import sqlite3
import threading
import logging
import json
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from PySide6.QtCore import QLockFile

from app.core.config import AppConfig
from app.core.errors import RetrievalError, StorageError
from app.indexing.active import ActiveIndex, ActiveIndexCache, IndexArtifactError
from app.indexing.builder import IndexBuildResult, _embedder_spec, _json_hash, _make_local_embedder, _model_fingerprint, build_index
from app.memory import ChatSession, ConversationMemory
from app.models.chat import ChatModelSlots
from app.parsers.extract import ExtractionResult, extract_snapshot
from app.repositories.ingest import IngestResult, ingest_directory, ingest_zip
from app.retrieval.service import EvidencePack, RetrievalConfig, RetrievalService
from app.safety.calibration import load_evidence_threshold
from app.storage.database import initialize_database
from app.ui.repoc_dashboard.local_settings import LocalSettingsStore
from app.workflows.engine import WorkflowEngine, WorkflowRequest
from app.workflows.events import WorkflowEvent


logger = logging.getLogger(__name__)


def _snapshot_layout(config: AppConfig, repository_id: str, snapshot_hash: str) -> tuple[tuple[str, ...], str]:
    """Read top-level directory names from the exact trusted snapshot manifest."""
    repositories_root = (config.data_dir / "repositories").resolve()
    manifest_path = repositories_root / repository_id / snapshot_hash / "manifest.json"
    try:
        current = repositories_root
        for component in (repository_id, snapshot_hash, "manifest.json"):
            current = current / component
            if current.is_symlink():
                return (), "repository-structure"
        resolved = manifest_path.resolve(strict=True)
        if not resolved.is_relative_to(repositories_root) or resolved.stat().st_size > 8 * 1024 * 1024:
            return (), "repository-structure"
        manifest = json.loads(resolved.read_text(encoding="utf-8"))
        if manifest.get("repository_id") != repository_id or manifest.get("snapshot_hash") != snapshot_hash:
            return (), "repository-structure"
        directories: set[str] = set()
        for entry in manifest.get("files", []):
            if not isinstance(entry, dict) or entry.get("status") != "accepted":
                continue
            relative = entry.get("path")
            if not isinstance(relative, str) or "\\" in relative or relative.startswith("/"):
                continue
            parts = PurePosixPath(relative).parts
            if len(parts) > 1 and all(part not in {"", ".", ".."} for part in parts):
                directories.add(parts[0])
        try:
            display_path = manifest_path.relative_to(config.project_root).as_posix()
        except ValueError:
            display_path = "repository-structure"
        return tuple(sorted(directories, key=str.casefold)), display_path
    except (OSError, ValueError, TypeError, AttributeError):
        return (), "repository-structure"


@dataclass(frozen=True, slots=True)
class RepositoryImport:
    ingest: IngestResult
    extraction: ExtractionResult
    index: IndexBuildResult


class _DesktopInUse(StorageError):
    default_user_message = "یک نمونهٔ دیگر از RepoChat در حال استفاده از این فضای داده است."


class _LazyQueryEmbedder:
    """Share one loaded embedding checkpoint across import and retrieval."""

    def __init__(self, loader: Callable[[], Any], fingerprint: Callable[[], str] | None) -> None:
        self._loader = loader
        self._local_fingerprint = fingerprint
        self._loaded_fingerprint: str | None = None
        self._instance: Any | None = None
        self._lock = threading.Lock()

    def _get(self, fingerprint: str | None = None) -> Any:
        with self._lock:
            if self._instance is None or (fingerprint is not None and fingerprint != self._loaded_fingerprint):
                identity = fingerprint
                if identity is None and self._local_fingerprint is not None:
                    identity = self._local_fingerprint()
                model = self._loader()
                previous = self._instance
                self._loaded_fingerprint = identity or _json_hash({"test_or_custom_embedder": _embedder_spec(model)})
                self._instance = model
                self._close_model(previous)
            return self._instance

    def verify_compatible(self, manifest: dict[str, Any]) -> None:
        expected = manifest.get("model_fingerprint")
        if expected != self._loaded_fingerprint and self._local_fingerprint is not None:
            actual = self._local_fingerprint()
            if expected != actual:
                raise RetrievalError("Configured embedding checkpoint does not match the index")
            self._get(actual)
        else:
            self._get()
        if expected != self._loaded_fingerprint:
            raise RetrievalError("Configured embedding checkpoint does not match the index")

    def embed_query(self, query: str) -> list[float]:
        return self._get().embed_query(query)

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return self._get().embed_documents(documents)

    @property
    def dimension(self) -> int:
        return int(self._get().dimension)

    def close(self) -> None:
        with self._lock:
            instance, self._instance = self._instance, None
            self._loaded_fingerprint = None
        self._close_model(instance)

    @staticmethod
    def _close_model(instance: Any) -> None:
        closer = getattr(instance, "close", None)
        if callable(closer):
            closer()


class RepoChatRuntime:
    """Own local services and connect them to the durable workflow engine."""

    def __init__(
        self,
        config: AppConfig,
        *,
        event_sink: Callable[[WorkflowEvent], None] | None = None,
        embedder_factory: Callable[[AppConfig], Any] | None = None,
        embedding_device: str | None = None,
    ) -> None:
        initialize_database(config.database_path)
        self._instance_lock = QLockFile(str(config.database_path.resolve()) + ".desktop.lock")
        self._instance_lock.setStaleLockTime(0)
        if not self._instance_lock.tryLock(0):
            raise _DesktopInUse()
        try:
            self._initialize(config, event_sink, embedder_factory, embedding_device)
        except Exception:
            self._instance_lock.unlock()
            raise

    def _initialize(
        self, config: AppConfig, event_sink: Callable[[WorkflowEvent], None] | None,
        embedder_factory: Callable[[AppConfig], Any] | None, embedding_device: str | None,
    ) -> None:
        self.settings = LocalSettingsStore(config.database_path)
        stored = self.settings.load()
        simple_path = (
            Path(stored["simple_model_path"]) if stored.get("simple_model_path")
            else None if "simple_model_path" in stored else config.simple_model_path
        )
        analytical_path = (
            Path(stored["analytical_model_path"]) if stored.get("analytical_model_path")
            else None if "analytical_model_path" in stored else config.analytical_model_path
        )
        config = replace(
            config,
            simple_model_path=simple_path,
            simple_model_id=simple_path.name if stored.get("simple_model_path") else (None if "simple_model_path" in stored else config.simple_model_id),
            analytical_model_path=analytical_path,
            analytical_model_id=analytical_path.name if stored.get("analytical_model_path") else (None if "analytical_model_path" in stored else config.analytical_model_id),
            memory_budget_bytes=int(stored.get("memory_budget_bytes", config.memory_budget_bytes)),
        )
        self.config = config
        self.memory = ConversationMemory(config.database_path)
        self.model_slots = ChatModelSlots(config)
        self.indexes = ActiveIndexCache(config)
        self.embedding_device = embedding_device
        self._uses_local_embedder = embedder_factory is None
        self._embedder_factory = embedder_factory or _make_local_embedder
        if embedder_factory is None:
            self._embedder = _LazyQueryEmbedder(
                lambda: _make_local_embedder(self.config, device=embedding_device),
                self._configured_model_fingerprint,
            )
        else:
            self._embedder = _LazyQueryEmbedder(lambda: self._embedder_factory(self.config), None)
        self._index_lock = threading.RLock()
        self._closed = False
        self.engine = WorkflowEngine(
            config.database_path,
            self.memory,
            self.model_slots,
            self._retrieval_for_snapshot,
            retrieve=self._retrieve_for_workflow,
            event_sink=event_sink,
        )
        self.engine.settle_interrupted()

    def _configured_model_fingerprint(self) -> str:
        path = self.config.embedding_model_path
        if path is None:
            raise RetrievalError("No local embedding checkpoint is configured")
        return _model_fingerprint(path.resolve())

    def list_repositories(self) -> list[dict[str, Any]]:
        """Return registered snapshots with their latest ready index, if any."""
        with self._index_lock:
            return self._list_repositories()

    def _list_repositories(self) -> list[dict[str, Any]]:
        while True:
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.row_factory = sqlite3.Row
                rows = [dict(row) for row in connection.execute(
                    """SELECT r.id, r.name, r.snapshot_hash, r.source_kind, r.status,
                          r.created_at, ri.artifact_path, ri.index_hash, ri.chunk_count,
                          ri.created_at AS indexed_at
                   FROM repositories AS r
                   LEFT JOIN repo_indexes AS ri ON ri.id = (
                     SELECT ri2.id FROM repo_indexes AS ri2
                     WHERE ri2.repository_id = r.id AND ri2.snapshot_hash = r.snapshot_hash
                        AND ri2.status = 'ready' AND ri2.chunk_count > 0
                     ORDER BY ri2.created_at DESC, ri2.index_hash DESC LIMIT 1
                   )
                   ORDER BY r.created_at DESC, r.id"""
                )]
            invalid = []
            for row in rows:
                if row["index_hash"] is None:
                    continue
                identity = (row["id"], row["snapshot_hash"], row["index_hash"])
                try:
                    self.indexes.inspect(self.config.data_dir / row["artifact_path"], expected_identity=identity)
                except IndexArtifactError:
                    invalid.append(identity)
            if not invalid:
                return rows
            for identity in invalid:
                self._mark_index_stale(identity)

    def _mark_index_stale(self, identity: tuple[str, str, str]) -> None:
        repository_id, _, index_hash = identity
        with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
            connection.execute(
                "UPDATE repo_indexes SET status = 'stale' WHERE repository_id = ? AND snapshot_hash = ? AND index_hash = ?",
                identity,
            )
            connection.execute(
                "UPDATE repositories SET active_index_version = NULL WHERE id = ? AND active_index_version = ?",
                (repository_id, index_hash),
            )
        self.indexes.invalidate(repository_id, index_hash)

    def has_active_jobs(self) -> bool:
        with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
            row = connection.execute(
                "SELECT 1 FROM workflow_jobs WHERE status IN ('queued', 'running', 'cancel_requested') LIMIT 1",
            ).fetchone()
        return row is not None

    def citation_labels_for_message(self, message: Any) -> tuple[str, ...]:
        """Resolve display citations from the exact workflow linked to a message."""
        if not message.workflow_job_id or message.role != "assistant":
            return ()
        job = self.engine.status(message.workflow_job_id)
        if job is not None and job.result and job.result.get("answer") == message.content:
            response = self.engine._decode_response(job.result)
            return tuple(self.engine._citation_label(citation) for citation in response.citations)
        for event in self.engine.events(message.workflow_job_id):
            if (event.event_type == "answer_ready" and event.status in {"accepted", "abstained"}
                    and event.validated_answer == message.content):
                return event.citations
        return ()

    def import_repository(self, source: str | Path) -> RepositoryImport:
        """Safely ingest, extract, index, and activate a local folder or ZIP."""
        with self._index_lock:
            return self._import_repository(source)

    def _import_repository(self, source: str | Path) -> RepositoryImport:
        if self.has_active_jobs():
            raise ValueError("تا پایان اجرای workflow نمی‌توان مخزن فعال را تغییر داد.")
        path = Path(source).expanduser()
        from_zip = not path.is_dir() and path.suffix.casefold() == ".zip"
        ingested = ingest_zip(path, self.config) if from_zip else ingest_directory(path, self.config)
        display_name = path.stem if from_zip else path.name
        if display_name.strip():
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.execute(
                    "UPDATE repositories SET name = ?, source_kind = ? WHERE id = ?",
                    (display_name.strip()[:160], "zip" if from_zip else "directory", ingested.repository_id),
                )
        extraction = extract_snapshot(ingested.snapshot_path, self.config)
        model_options = ({"local_embedder_factory": self._embedder._get} if self._uses_local_embedder
                         else {"embedder": self._embedder._get()})
        index = build_index(
            ingested.snapshot_path,
            self.config,
            **model_options,
        )
        if index.chunk_count:
            self._activate_index(index.index_path, (index.repository_id, index.snapshot_hash, index.index_hash))
        return RepositoryImport(ingested, extraction, index)

    def _activate_index(self, path: Path, identity: tuple[str, str, str]) -> ActiveIndex:
        try:
            return self.indexes.activate(path, expected_identity=identity)
        except IndexArtifactError:
            self._mark_index_stale(identity)
            raise

    def activate_repository(self, repository_id: str) -> ActiveIndex:
        """Activate the newest ready index recorded for a repository."""
        with self._index_lock:
            return self._activate_repository(repository_id)

    def _activate_repository(self, repository_id: str) -> ActiveIndex:
        if self.has_active_jobs():
            active = self.indexes.active
            if active is None or active.repository_id != repository_id:
                raise ValueError("تا پایان اجرای workflow نمی‌توان مخزن فعال را تغییر داد.")
        with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """SELECT ri.artifact_path, ri.index_hash, ri.snapshot_hash FROM repo_indexes AS ri
                   JOIN repositories AS r ON r.id = ri.repository_id
                   WHERE r.id = ? AND ri.snapshot_hash = r.snapshot_hash AND ri.status = 'ready' AND ri.chunk_count > 0
                   ORDER BY ri.created_at DESC, ri.index_hash DESC LIMIT 1""",
                (repository_id,),
            ).fetchone()
        if row is None:
            raise ValueError("برای این مخزن index آماده‌ای ثبت نشده است.")
        return self._activate_index(self.config.data_dir / row["artifact_path"], (
            repository_id, row["snapshot_hash"], row["index_hash"],
        ))

    def create_session(
        self, *, repo_hash: str | None = None, title: str = "گفت‌وگوی جدید",
    ) -> ChatSession:
        return self.memory.create_session(repo_hash=repo_hash, title=title)

    def submit_question(self, session_id: str, repo_hash: str, question: str, prompt_mode: str = "auto") -> str:
        with self._index_lock:
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                row = connection.execute("SELECT repo_hash FROM chat_sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row is None or (row[0] is not None and row[0] != repo_hash):
                raise ValueError("گفت‌وگو پیدا نشد یا به snapshot دیگری متصل است.")
            return self.engine.submit(WorkflowRequest(
                session_id=session_id,
                repo_hash=repo_hash,
                question=question,
                prompt_mode=prompt_mode,  # type: ignore[arg-type]
            ))

    def update_local_settings(
        self, *, simple_model_path: Path | None, analytical_model_path: Path | None,
        memory_budget_bytes: int,
    ) -> None:
        with self._index_lock:
            self._update_local_settings(
                simple_model_path=simple_model_path,
                analytical_model_path=analytical_model_path,
                memory_budget_bytes=memory_budget_bytes,
            )

    def _update_local_settings(
        self, *, simple_model_path: Path | None, analytical_model_path: Path | None,
        memory_budget_bytes: int,
    ) -> None:
        if self.has_active_jobs():
            raise ValueError("ابتدا باید jobهای در حال اجرا تمام شوند.")
        if memory_budget_bytes < 256 * 1024**2:
            raise ValueError("بودجهٔ حافظه کمتر از حد پشتیبانی‌شده است.")
        for model_path in (simple_model_path, analytical_model_path):
            if model_path is not None and (
                not model_path.is_dir() or model_path.is_symlink() or not (model_path / "config.json").is_file()
            ):
                raise ValueError("مسیر مدل باید پوشهٔ مدل محلی دارای config.json باشد.")
        values = {
            "simple_model_path": simple_model_path,
            "analytical_model_path": analytical_model_path,
            "memory_budget_bytes": int(memory_budget_bytes),
        }
        new_config = replace(
            self.config,
            simple_model_id=simple_model_path.name if simple_model_path else None,
            simple_model_path=simple_model_path,
            analytical_model_id=analytical_model_path.name if analytical_model_path else None,
            analytical_model_path=analytical_model_path,
            memory_budget_bytes=values["memory_budget_bytes"],
        )
        self.indexes.reconfigure(new_config, lambda: self.settings.save(values))
        slot_keys = ("simple_model_path", "analytical_model_path", "simple_model_id", "analytical_model_id")
        if any(getattr(self.config, key) != getattr(new_config, key) for key in slot_keys):
            self.model_slots.configure(new_config)
        self.config = new_config

    def _retrieve_for_workflow(self, question: str, repo_hash: str) -> EvidencePack:
        with self._index_lock:
            return self._retrieval_for_snapshot_locked(repo_hash).retrieve(question, repo_hash=repo_hash)

    def _retrieval_for_snapshot(self, repo_hash: str) -> RetrievalService:
        with self._index_lock:
            return self._retrieval_for_snapshot_locked(repo_hash)

    def _retrieval_for_snapshot_locked(self, repo_hash: str) -> RetrievalService:
        active = self.indexes.active
        if active is None or active.manifest.get("snapshot_hash") != repo_hash:
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    """SELECT artifact_path, repository_id, index_hash FROM repo_indexes
                       WHERE snapshot_hash = ? AND status = 'ready' AND chunk_count > 0
                       ORDER BY created_at DESC, index_hash DESC LIMIT 1""",
                    (repo_hash,),
                ).fetchone()
            if row is None:
                raise ValueError("برای snapshot انتخاب‌شده index آماده‌ای پیدا نشد.")
            active = self._activate_index(self.config.data_dir / row["artifact_path"], (
                row["repository_id"], repo_hash, row["index_hash"],
            ))
        retrieval_config = RetrievalConfig()
        default_embedder_path = Path(__file__).resolve().parents[3] / "models" / "multilingual-e5-small"
        if (
            self._uses_local_embedder
            and self.config.embedding_model_id == "intfloat/multilingual-e5-small"
            and self.config.embedding_model_path is not None
            and self.config.embedding_model_path.resolve() == default_embedder_path.resolve()
        ):
            calibration_path = Path(__file__).resolve().parents[3] / "config" / "p09_validation_e5_threshold.json"
            try:
                threshold = load_evidence_threshold(
                    calibration_path,
                    embedding_model_id=self.config.embedding_model_id,
                    rrf_constant=retrieval_config.rrf_constant,
                    candidate_limit=retrieval_config.candidate_limit,
                    result_limit=retrieval_config.result_limit,
                )
                retrieval_config = threshold.apply(retrieval_config)
            except (OSError, ValueError):
                logger.warning("P09 E5 relevance calibration is unavailable; semantic evidence gate is disabled")
        directories, manifest_path = _snapshot_layout(self.config, active.repository_id, repo_hash)
        return RetrievalService(
            active,
            self._embedder,
            config=retrieval_config,
            repository_directories=directories,
            repository_manifest_path=manifest_path,
            validate_embedder=lambda: self._embedder.verify_compatible(active.manifest),
        )

    def close(self, *, wait: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # The data lock and loaded services must outlive their workers.
            self.engine.close(wait=True)
            self.memory.close(wait=True)
            self.model_slots.unload()
            self.indexes.close()
            self._embedder.close()
        finally:
            self._instance_lock.unlock()


def create_runtime(
    config: AppConfig,
    *,
    event_sink: Callable[[WorkflowEvent], None] | None = None,
    embedder_factory: Callable[[AppConfig], Any] | None = None,
    embedding_device: str | None = None,
) -> RepoChatRuntime:
    """Build the default local composition; heavyweight models stay lazy."""
    return RepoChatRuntime(
        config,
        event_sink=event_sink,
        embedder_factory=embedder_factory,
        embedding_device=embedding_device,
    )
