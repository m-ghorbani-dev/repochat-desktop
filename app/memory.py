"""Persistent conversation messages and bounded, relevance-based history selection."""

from __future__ import annotations

import json
import hashlib
import re
import sqlite3
import uuid
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from app.core.errors import StorageError


_CONTEXT_STOP_WORDS = frozenset((
    "a an and are as at be by can do does for from how in is it of on or that the this to was were what when where which who will with "
    "از است اگر اما این آن برای بر با به تا چه چطور چگونه در را که کدام می شد شده شود هستند بود باشد کند کنند یا"
).split())


@dataclass(frozen=True, slots=True)
class ChatMessage:
    id: str
    session_id: str
    role: str
    content: str
    repo_hash: str | None
    citations: tuple[str, ...]
    status: str
    created_at: str
    token_estimate: int
    workflow_job_id: str | None = None


@dataclass(frozen=True, slots=True)
class ChatSession:
    session_id: str
    title: str
    repo_hash: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class ContextBundle:
    """History selected for one request, with measured token usage."""

    session_id: str
    question: str
    selected_history: tuple[dict[str, str], ...]
    history_tokens: int
    selected_summaries: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class SummarySegment:
    id: str
    session_id: str
    source_message_ids: tuple[str, ...]
    summary_text: str
    topics: tuple[str, ...]
    entities: tuple[str, ...]
    token_count: int
    version: str
    status: str
    idempotency_key: str
    created_at: str


def _terms(text: str) -> set[str]:
    words = re.findall(r"[\w.-]+", text.casefold())
    return {word for word in words if len(word) > 1 and word not in _CONTEXT_STOP_WORDS}


class ConversationMemory:
    """Store complete messages in SQLite and select relevant prior turns."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self._summary_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="repochat-summary")
        self._summary_lock = threading.Lock()
        self._summary_futures: dict[str, Future[SummarySegment]] = {}

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def create_session(
        self, *, title: str = "گفت‌وگوی جدید", repo_hash: str | None = None,
        session_id: str | None = None,
    ) -> ChatSession:
        """Create a durable, initially empty chat session."""
        normalized_title = title.strip()
        if not normalized_title or len(normalized_title) > 160:
            raise ValueError("title must contain between 1 and 160 characters")
        identifier = session_id or str(uuid.uuid4())
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO chat_sessions(session_id, title, repo_hash) VALUES (?, ?, ?)",
                    (identifier, normalized_title, repo_hash),
                )
                row = connection.execute(
                    "SELECT * FROM chat_sessions WHERE session_id = ?", (identifier,),
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise ValueError("session_id already exists") from exc
        except sqlite3.Error as exc:
            raise StorageError("Could not create conversation session") from exc
        return self._decode_session(row)

    def list_sessions(self, *, limit: int = 100) -> list[ChatSession]:
        """Return the most recently active sessions, including empty sessions."""
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT * FROM chat_sessions ORDER BY updated_at DESC, session_id LIMIT ?", (limit,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("Could not load conversation sessions") from exc
        return [self._decode_session(row) for row in rows]

    def add_message(
        self, session_id: str, role: str, content: str, *, repo_hash: str | None = None,
        citations: Iterable[str] = (), status: str = "complete", token_estimate: int | None = None,
        message_id: str | None = None, workflow_job_id: str | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> ChatMessage:
        if not session_id.strip() or role not in {"user", "assistant"} or not content.strip():
            raise ValueError("session_id, supported role, and non-empty content are required")
        tokens = token_estimate if token_estimate is not None else max(1, (len(content) + 3) // 4)
        if tokens < 0:
            raise ValueError("token_estimate must be non-negative")
        message_id = message_id or str(uuid.uuid4())
        try:
            with (self._connect() if connection is None else nullcontext(connection)) as connection:
                session = connection.execute(
                    """INSERT INTO chat_sessions(session_id, title, repo_hash)
                       VALUES (?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET
                       updated_at=CURRENT_TIMESTAMP,
                       repo_hash=COALESCE(chat_sessions.repo_hash, excluded.repo_hash)
                       WHERE chat_sessions.repo_hash IS NULL OR excluded.repo_hash IS NULL
                          OR chat_sessions.repo_hash = excluded.repo_hash""",
                    (session_id, "گفت‌وگوی قبلی" if role == "assistant" else content[:160], repo_hash),
                )
                if session.rowcount != 1:
                    raise ValueError("گفت‌وگو به snapshot دیگری متصل است.")
                connection.execute(
                    """INSERT OR IGNORE INTO chat_messages
                       (id, session_id, role, content, repo_hash, citations_json, status, token_estimate, workflow_job_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (message_id, session_id, role, content, repo_hash, json.dumps(list(citations)), status, tokens, workflow_job_id),
                )
                row = connection.execute("SELECT * FROM chat_messages WHERE id = ?", (message_id,)).fetchone()
                if row is None or row["session_id"] != session_id or row["role"] != role or row["content"] != content:
                    raise StorageError("Idempotent message key conflicts with existing history")
                if workflow_job_id is not None and row["workflow_job_id"] is None:
                    connection.execute(
                        "UPDATE chat_messages SET workflow_job_id = ? WHERE id = ?",
                        (workflow_job_id, message_id),
                    )
                    row = connection.execute("SELECT * FROM chat_messages WHERE id = ?", (message_id,)).fetchone()
                if workflow_job_id is not None and row["workflow_job_id"] != workflow_job_id:
                    raise StorageError("Idempotent message key belongs to a different workflow job")
                if role == "user":
                    connection.execute(
                        """UPDATE chat_sessions SET title = CASE
                           WHEN title = 'گفت‌وگوی جدید' OR title = 'گفت‌وگوی قبلی' THEN ? ELSE title END,
                           updated_at=CURRENT_TIMESTAMP,
                           repo_hash=COALESCE(?, repo_hash) WHERE session_id = ?""",
                        (content[:160], repo_hash, session_id),
                    )
        except sqlite3.Error as exc:
            raise StorageError("Could not save conversation message") from exc
        return self._decode(row)

    def list_messages(self, session_id: str, *, limit: int = 100, before_id: str | None = None) -> list[ChatMessage]:
        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")
        try:
            with self._connect() as connection:
                if before_id:
                    pivot = connection.execute(
                        "SELECT rowid FROM chat_messages WHERE id = ? AND session_id = ?",
                        (before_id, session_id),
                    ).fetchone()
                    if pivot is None:
                        return []
                    rows = connection.execute(
                        "SELECT * FROM chat_messages WHERE session_id = ? AND rowid < ? ORDER BY rowid DESC LIMIT ?",
                        (session_id, pivot["rowid"], limit),
                    ).fetchall()
                else:
                    rows = connection.execute(
                        "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY rowid DESC LIMIT ?",
                        (session_id, limit),
                    ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("Could not load conversation history") from exc
        return [self._decode(row) for row in reversed(rows)]

    def select_relevant(
        self, session_id: str, question: str, *, token_budget: int,
        count_tokens: Callable[[Sequence[dict[str, str]]], int] | None = None,
        recent_limit: int = 8,
        exclude_workflow_job_id: str | None = None,
    ) -> tuple[dict[str, str], ...]:
        """Select related history, preferring the latest raw messages within budget."""
        if token_budget < 0 or recent_limit < 0:
            raise ValueError("token_budget and recent_limit must be non-negative")
        current_terms = _terms(question)
        if not current_terms or token_budget == 0:
            return ()
        history = self.list_messages(session_id, limit=1000)
        if exclude_workflow_job_id is not None:
            history = [item for item in history if item.workflow_job_id != exclude_workflow_job_id]
        recent_start = max(0, len(history) - recent_limit)
        candidates = []
        for index, message in enumerate(history):
            overlap = len(current_terms & _terms(message.content))
            if overlap:
                candidates.append((index >= recent_start, overlap, index, message))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        selected: list[tuple[int, ChatMessage]] = []
        for _, _, index, message in candidates:
            selected.append((index, message))
            selected.sort(key=lambda item: item[0])
            history = [{"role": item.role, "content": item.content} for _, item in selected]
            measured = count_tokens(history) if count_tokens else sum(item.token_estimate for _, item in selected)
            if measured > token_budget:
                selected.remove((index, message))
        selected.sort(key=lambda item: item[0])
        return tuple({"role": message.role, "content": message.content} for _, message in selected)

    def assemble_context(
        self, session_id: str, question: str, *, history_token_budget: int,
        count_tokens: Callable[[Sequence[dict[str, str]]], int],
        recent_limit: int = 8,
        cache_version: str = "context-v1",
        exclude_workflow_job_id: str | None = None,
    ) -> ContextBundle:
        """Create a request-scoped history bundle measured by the selected model tokenizer."""
        if not cache_version.strip():
            raise ValueError("cache_version must not be empty")
        history = self.select_relevant(
            session_id, question, token_budget=history_token_budget, count_tokens=count_tokens,
            recent_limit=recent_limit, exclude_workflow_job_id=exclude_workflow_job_id,
        )
        summaries = self.select_summary_segments(
            session_id, question, token_budget=max(0, history_token_budget - (count_tokens(history) if history else 0)),
            count_tokens=count_tokens,
        )
        summary_context = tuple({
            "summary_text": item.summary_text,
            "source_message_ids": item.source_message_ids,
            "topics": item.topics,
            "entities": item.entities,
        } for item in summaries)
        summary_tokens = count_tokens([
            {"role": "system", "content": item.summary_text} for item in summaries
        ]) if summaries else 0
        bundle = ContextBundle(
            session_id=session_id, question=question, selected_history=history,
            history_tokens=(count_tokens(history) if history else 0) + summary_tokens,
            selected_summaries=summary_context,
        )
        revision = self._session_revision(session_id)
        key_data = json.dumps({
            "question": question, "budget": history_token_budget, "recent": recent_limit,
            "version": cache_version, "revision": revision,
            "history": history,
            "summaries": [item.id for item in summaries],
        }, ensure_ascii=False, sort_keys=True)
        cache_key = hashlib.sha256(key_data.encode("utf-8")).hexdigest()
        cached = self._get_context_cache(session_id, cache_key)
        if cached is not None:
            return cached
        self._put_context_cache(bundle, cache_key)
        return bundle

    def queue_summary(
        self, session_id: str, source_message_ids: Sequence[str], *,
        summarizer: Callable[[Sequence[ChatMessage]], str], version: str,
        topics: Iterable[str] = (), entities: Iterable[str] = (),
        count_tokens: Callable[[Sequence[dict[str, str]]], int] | None = None,
    ) -> Future[SummarySegment]:
        """Queue a low-priority, idempotent summary job without blocking the caller."""
        sources = tuple(dict.fromkeys(source_message_ids))
        if not sources or not version.strip():
            raise ValueError("source_message_ids and version are required")
        key = self.summary_idempotency_key(session_id, sources, version)
        with self._summary_lock:
            existing = self._summary_futures.get(key)
            if existing is not None:
                return existing
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM summary_segments WHERE idempotency_key = ?", (key,),
                ).fetchone()
                if row is not None and row["status"] == "ready":
                    done: Future[SummarySegment] = Future()
                    done.set_result(self._decode_summary(row))
                    return done
                if row is None:
                    self.save_summary_segment(
                        session_id, sources, "pending", token_count=0, version=version,
                        status="pending", idempotency_key=key,
                    )
            future = self._summary_executor.submit(
                self._run_summary_job, key, session_id, sources, summarizer, version,
                tuple(topics), tuple(entities), count_tokens,
            )
            self._summary_futures[key] = future
            return future

    def queue_summary_if_needed(
        self, session_id: str, *, summarizer: Callable[[Sequence[ChatMessage]], str],
        version: str, trigger_tokens: int = 15000, recent_limit: int = 8,
        count_tokens: Callable[[Sequence[dict[str, str]]], int] | None = None,
    ) -> Future[SummarySegment] | None:
        """Queue a summary for old messages after a configurable token threshold."""
        if trigger_tokens < 1 or recent_limit < 0:
            raise ValueError("trigger_tokens must be positive and recent_limit non-negative")
        messages = self.list_messages(session_id, limit=1000)
        if len(messages) <= recent_limit:
            return None
        older = messages[:-recent_limit] if recent_limit else messages
        token_total = sum(message.token_estimate for message in older)
        if count_tokens:
            token_total = count_tokens([{"role": message.role, "content": message.content} for message in older])
        if token_total < trigger_tokens:
            return None
        return self.queue_summary(
            session_id, [message.id for message in older], summarizer=summarizer,
            version=version, count_tokens=count_tokens,
        )

    def list_summary_segments(self, session_id: str) -> list[SummarySegment]:
        """Return persisted summary jobs and ready segments for one session."""
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT * FROM summary_segments WHERE session_id = ? ORDER BY created_at, id",
                    (session_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("Could not load conversation summaries") from exc
        return [self._decode_summary(row) for row in rows]

    @staticmethod
    def summary_idempotency_key(session_id: str, source_message_ids: Sequence[str], version: str) -> str:
        """Return a stable key for a session's source range and summarizer version."""
        return hashlib.sha256(json.dumps(
            [session_id, tuple(source_message_ids), version], ensure_ascii=False,
        ).encode("utf-8")).hexdigest()

    def _run_summary_job(self, key, session_id, sources, summarizer, version, topics, entities, count_tokens):
        try:
            messages = self.list_messages(session_id, limit=1000)
            by_id = {message.id: message for message in messages}
            if any(message_id not in by_id for message_id in sources):
                raise ValueError("summary source messages must belong to the same session")
            source_messages = [by_id[message_id] for message_id in sources]
            summary = summarizer(source_messages)
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("summarizer returned an empty summary")
            tokens = count_tokens([{"role": "system", "content": summary}]) if count_tokens else max(1, (len(summary) + 3) // 4)
            with self._connect() as connection:
                connection.execute(
                    "UPDATE summary_segments SET summary_text = ?, topics_json = ?, entities_json = ?, token_count = ?, status = 'ready' WHERE idempotency_key = ? AND status = 'pending'",
                    (summary, json.dumps(topics), json.dumps(entities), tokens, key),
                )
                row = connection.execute("SELECT * FROM summary_segments WHERE idempotency_key = ?", (key,)).fetchone()
            return self._decode_summary(row)
        except Exception:
            with self._connect() as connection:
                connection.execute(
                    "UPDATE summary_segments SET status = 'failed' WHERE idempotency_key = ? AND status = 'pending'",
                    (key,),
                )
            raise

    def close(self, *, wait: bool = True) -> None:
        """Shut down the low-priority summary worker."""
        self._summary_executor.shutdown(wait=wait, cancel_futures=not wait)

    def cancel_summary(self, idempotency_key: str) -> bool:
        """Cancel a queued summary before execution and mark its reservation cancelled."""
        with self._summary_lock:
            future = self._summary_futures.get(idempotency_key)
            if future is None or not future.cancel():
                return False
            with self._connect() as connection:
                connection.execute(
                    "UPDATE summary_segments SET status = 'cancelled' WHERE idempotency_key = ? AND status = 'pending'",
                    (idempotency_key,),
                )
            return True

    def _session_revision(self, session_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COALESCE(MAX(rowid), 0) FROM chat_messages WHERE session_id = ?", (session_id,)).fetchone()
        return int(row[0])

    def _get_context_cache(self, session_id: str, cache_key: str) -> ContextBundle | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload_json FROM context_cache WHERE session_id = ? AND cache_key = ?",
                (session_id, cache_key),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        return ContextBundle(
            session_id=session_id, question=payload["question"],
            selected_history=tuple(payload["selected_history"]), history_tokens=payload["history_tokens"],
            selected_summaries=tuple({
                **item,
                "source_message_ids": tuple(item["source_message_ids"]),
                "topics": tuple(item["topics"]),
                "entities": tuple(item["entities"]),
            } for item in payload["selected_summaries"]),
        )

    def _put_context_cache(self, bundle: ContextBundle, cache_key: str) -> None:
        payload = json.dumps({
            "question": bundle.question, "selected_history": bundle.selected_history,
            "history_tokens": bundle.history_tokens, "selected_summaries": bundle.selected_summaries,
        }, ensure_ascii=False)
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO context_cache(session_id, cache_key, payload_json) VALUES (?, ?, ?)",
                (bundle.session_id, cache_key, payload),
            )

    def save_summary_segment(
        self, session_id: str, source_message_ids: Sequence[str], summary_text: str, *,
        topics: Iterable[str] = (), entities: Iterable[str] = (), token_count: int,
        version: str, status: str = "ready", idempotency_key: str | None = None,
    ) -> SummarySegment:
        """Persist an immutable summary linked to its original messages."""
        sources = tuple(dict.fromkeys(source_message_ids))
        if not session_id.strip() or not sources or not summary_text.strip() or not version.strip():
            raise ValueError("session, source messages, summary text and version are required")
        if token_count < 0 or status not in {"pending", "ready", "failed", "cancelled"}:
            raise ValueError("invalid summary token count or status")
        key = idempotency_key or str(uuid.uuid4())
        segment_id = str(uuid.uuid4())
        try:
            with self._connect() as connection:
                source_rows = connection.execute(
                    f"SELECT id FROM chat_messages WHERE session_id = ? AND id IN ({','.join('?' for _ in sources)})",
                    (session_id, *sources),
                ).fetchall()
                if {row["id"] for row in source_rows} != set(sources):
                    raise ValueError("summary source messages must belong to the same session")
                connection.execute(
                    "INSERT INTO summary_segments(id, session_id, source_message_ids_json, summary_text, topics_json, entities_json, token_count, version, status, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING",
                    (segment_id, session_id, json.dumps(sources), summary_text, json.dumps(list(topics)),
                     json.dumps(list(entities)), token_count, version, status, key),
                )
                row = connection.execute(
                    "SELECT * FROM summary_segments WHERE idempotency_key = ?", (key,),
                ).fetchone()
        except ValueError:
            raise
        except sqlite3.Error as exc:
            raise StorageError("Could not save conversation summary") from exc
        return self._decode_summary(row)

    def select_summary_segments(
        self, session_id: str, question: str, *, token_budget: int,
        count_tokens: Callable[[Sequence[dict[str, str]]], int] | None = None,
    ) -> tuple[SummarySegment, ...]:
        """Select ready summaries that overlap the question, without chaining summaries."""
        if token_budget < 0:
            raise ValueError("token_budget must be non-negative")
        query_terms = _terms(question)
        if not query_terms or token_budget == 0:
            return ()
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT * FROM summary_segments WHERE session_id = ? AND status = 'ready' ORDER BY created_at DESC, id DESC",
                    (session_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("Could not load conversation summaries") from exc
        candidates = [
            (len(query_terms & (_terms(" ".join(json.loads(row["topics_json"]))) |
                                _terms(" ".join(json.loads(row["entities_json"]))) |
                                _terms(row["summary_text"]))), row)
            for row in rows
        ]
        candidates = [item for item in candidates if item[0] > 0]
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected: list[SummarySegment] = []
        for _, row in candidates:
            segment = self._decode_summary(row)
            trial = selected + [segment]
            if count_tokens:
                measured = count_tokens([{"role": "system", "content": item.summary_text} for item in trial])
            else:
                measured = sum(item.token_count for item in trial)
            if measured <= token_budget:
                selected.append(segment)
        return tuple(selected)

    @staticmethod
    def _decode(row: sqlite3.Row) -> ChatMessage:
        return ChatMessage(
            id=row["id"], session_id=row["session_id"], role=row["role"], content=row["content"],
            repo_hash=row["repo_hash"], citations=tuple(json.loads(row["citations_json"])),
            status=row["status"], created_at=row["created_at"], token_estimate=row["token_estimate"],
            workflow_job_id=row["workflow_job_id"],
        )

    @staticmethod
    def _decode_session(row: sqlite3.Row) -> ChatSession:
        return ChatSession(
            session_id=row["session_id"], title=row["title"], repo_hash=row["repo_hash"],
            created_at=row["created_at"], updated_at=row["updated_at"],
        )

    def close(self, *, wait: bool = True) -> None:
        """Stop the background summary executor during application shutdown."""
        self._summary_executor.shutdown(wait=wait, cancel_futures=not wait)

    @staticmethod
    def _decode_summary(row: sqlite3.Row) -> SummarySegment:
        return SummarySegment(
            id=row["id"], session_id=row["session_id"],
            source_message_ids=tuple(json.loads(row["source_message_ids_json"])),
            summary_text=row["summary_text"], topics=tuple(json.loads(row["topics_json"])),
            entities=tuple(json.loads(row["entities_json"])), token_count=row["token_count"],
            version=row["version"], status=row["status"], idempotency_key=row["idempotency_key"],
            created_at=row["created_at"],
        )
