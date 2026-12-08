"""Composition root for the local PySide6 RepoChat application."""

from __future__ import annotations

import sqlite3
import threading
import logging
import json
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from app.core.config import AppConfig
from app.indexing.active import ActiveIndex, ActiveIndexCache
from app.indexing.builder import IndexBuildResult, _make_local_embedder, build_index
from app.memory import ChatSession, ConversationMemory
from app.models.chat import ChatModelSlots
from app.parsers.extract import ExtractionResult, extract_snapshot
from app.repositories.ingest import IngestResult, ingest_directory, ingest_zip
from app.retrieval.service import RetrievalConfig, RetrievalService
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


class _LazyQueryEmbedder:
    """Load E5 only when a semantic query actually needs an embedding."""

    def __init__(self, loader: Callable[[], Any]) -> None:
        self._loader = loader
        self._instance: Any | None = None
        self._lock = threading.Lock()

    def _get(self) -> Any:
        with self._lock:
            if self._instance is None:
                self._instance = self._loader()
            return self._instance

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
        self._embedder_factory = embedder_factory or _make_local_embedder
        if embedder_factory is None and embedding_device is not None:
            self._embedder = _LazyQueryEmbedder(
                lambda: _make_local_embedder(self.config, device=embedding_device),
            )
        else:
            self._embedder = _LazyQueryEmbedder(lambda: self._embedder_factory(self.config))
        self._index_lock = threading.RLock()
        self._closed = False
        self.engine = WorkflowEngine(
            config.database_path,
            self.memory,
            self.model_slots,
            self._retrieval_for_snapshot,
            event_sink=event_sink,
        )

    def list_repositories(self) -> list[dict[str, Any]]:
        """Return registered snapshots with their latest ready index, if any."""
        with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """SELECT r.id, r.name, r.snapshot_hash, r.source_kind, r.status,
                          r.created_at, ri.artifact_path, ri.index_hash, ri.chunk_count,
                          ri.created_at AS indexed_at
                   FROM repositories AS r
                   LEFT JOIN repo_indexes AS ri ON ri.id = (
                     SELECT ri2.id FROM repo_indexes AS ri2
                     WHERE ri2.repository_id = r.id AND ri2.snapshot_hash = r.snapshot_hash
                       AND ri2.status = 'ready'
                     ORDER BY ri2.created_at DESC, ri2.index_hash DESC LIMIT 1
                   )
                   ORDER BY r.created_at DESC, r.id"""
            ).fetchall()
        return [dict(row) for row in rows]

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
        ingested = ingest_zip(path, self.config) if path.suffix.casefold() == ".zip" else ingest_directory(path, self.config)
        display_name = path.stem if path.suffix.casefold() == ".zip" else path.name
        if display_name.strip():
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.execute(
                    "UPDATE repositories SET name = ? WHERE id = ?",
                    (display_name.strip()[:160], ingested.repository_id),
                )
        extraction = extract_snapshot(ingested.snapshot_path, self.config)
        # Keep full local-model fingerprinting while allowing the assessment runner
        # to place the same E5 checkpoint on CPU to reserve GPU memory for Qwen.
        index = build_index(
            ingested.snapshot_path,
            self.config,
            embedding_device=self.embedding_device,
        )
        self.indexes.activate(index.index_path)
        return RepositoryImport(ingested, extraction, index)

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
                """SELECT ri.artifact_path FROM repo_indexes AS ri
                   JOIN repositories AS r ON r.id = ri.repository_id
                   WHERE r.id = ? AND ri.snapshot_hash = r.snapshot_hash AND ri.status = 'ready'
                   ORDER BY ri.created_at DESC LIMIT 1""",
                (repository_id,),
            ).fetchone()
        if row is None:
            raise ValueError("برای این مخزن index آماده‌ای ثبت نشده است.")
        artifact_path = (self.config.data_dir / row["artifact_path"]).resolve()
        index_root = (self.config.data_dir / "indexes").resolve()
        if not artifact_path.is_relative_to(index_root):
            raise ValueError("مسیر index خارج از فضای دادهٔ برنامه است.")
        active = self.indexes.active
        if active is not None and active.repository_id == repository_id and active.path == artifact_path:
            return active
        return self.indexes.activate(artifact_path)

    def create_session(
        self, *, repo_hash: str | None = None, title: str = "گفت‌وگوی جدید",
    ) -> ChatSession:
        return self.memory.create_session(repo_hash=repo_hash, title=title)

    def submit_question(self, session_id: str, repo_hash: str, question: str, prompt_mode: str = "auto") -> str:
        with self._index_lock:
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
        values = self.settings.save({
            "simple_model_path": simple_model_path,
            "analytical_model_path": analytical_model_path,
            "memory_budget_bytes": int(memory_budget_bytes),
        })
        new_config = replace(
            self.config,
            simple_model_id=simple_model_path.name if simple_model_path else None,
            simple_model_path=simple_model_path,
            analytical_model_id=analytical_model_path.name if analytical_model_path else None,
            analytical_model_path=analytical_model_path,
            memory_budget_bytes=values["memory_budget_bytes"],
        )
        active_path = self.indexes.active.path if self.indexes.active is not None else None
        self.model_slots.configure(new_config)
        self.indexes.close()
        self.config = new_config
        self.indexes.config = new_config
        if active_path is not None:
            self.indexes.activate(active_path)

    def _retrieval_for_snapshot(self, repo_hash: str) -> RetrievalService:
        with self._index_lock:
            return self._retrieval_for_snapshot_locked(repo_hash)

    def _retrieval_for_snapshot_locked(self, repo_hash: str) -> RetrievalService:
        active = self.indexes.active
        if active is None or active.manifest.get("snapshot_hash") != repo_hash:
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    """SELECT artifact_path FROM repo_indexes
                       WHERE snapshot_hash = ? AND status = 'ready'
                       ORDER BY created_at DESC LIMIT 1""",
                    (repo_hash,),
                ).fetchone()
            if row is None:
                raise ValueError("برای snapshot انتخاب‌شده index آماده‌ای پیدا نشد.")
            path = (self.config.data_dir / row["artifact_path"]).resolve()
            if not path.is_relative_to((self.config.data_dir / "indexes").resolve()):
                raise ValueError("مسیر index خارج از فضای دادهٔ برنامه است.")
            active = self.indexes.activate(path)
        retrieval_config = RetrievalConfig()
        default_embedder_path = Path(__file__).resolve().parents[3] / "models" / "multilingual-e5-small"
        if (
            self._embedder_factory == _make_local_embedder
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
        )

    def close(self, *, wait: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        self.engine.close(wait=wait)
        self.memory.close(wait=wait)
        self.model_slots.unload()
        self.indexes.close()
        self._embedder.close()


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
