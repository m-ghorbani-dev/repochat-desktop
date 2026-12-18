"""Local LangGraph workflow, durable job lifecycle and validated answer handoff."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.memory import ContextBundle, ConversationMemory
from app.models.chat import AnswerCandidate, ChatModelSlots, GenerationRequest
from app.retrieval.service import EvidencePack, RetrievalService
from app.safety import ValidatedAnswer, generate_validated, validate_candidate
from app.safety.service import SafetyOutcome
from app.safety.validation import localized_abstention
from app.storage.database import initialize_database
from app.workflows.store import WorkflowBatch, WorkflowJob, WorkflowJobStore
from app.workflows.events import WorkflowEvent


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkflowRequest:
    session_id: str
    repo_hash: str
    question: str
    prompt_mode: Literal["simple", "analytical", "auto"] = "auto"
    prefetch: EvidencePack | None = None
    prefetch_query_hash: str | None = None

    def to_persisted_dict(self) -> dict[str, str]:
        return {
            "session_id": self.session_id,
            "repo_hash": self.repo_hash,
            "question": self.question,
            "prompt_mode": self.prompt_mode,
        }


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    job_id: str
    status: str
    response: ValidatedAnswer | None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class BatchSubmission:
    batch_id: str
    job_ids: tuple[str, ...]


class WorkflowState(TypedDict, total=False):
    """Checkpoint-safe routing state; private prompts/evidence stay in run memory."""

    job_id: str
    stage: str
    branch: str
    error_code: str


class ResourceManager:
    """Serialize local generation and let answer jobs take priority over summaries."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._active_generation = False
        self._waiting_answers = 0

    @contextmanager
    def answer_generation(self, cancel_event: threading.Event):
        with self._condition:
            self._waiting_answers += 1
            try:
                while self._active_generation:
                    if cancel_event.is_set():
                        raise InterruptedError("cancelled")
                    self._condition.wait(timeout=0.05)
                if cancel_event.is_set():
                    raise InterruptedError("cancelled")
                self._active_generation = True
            finally:
                self._waiting_answers -= 1
        try:
            yield
        finally:
            with self._condition:
                self._active_generation = False
                self._condition.notify_all()

    @contextmanager
    def background_generation(self):
        """Acquire the shared model only while no answer is active or waiting."""
        with self._condition:
            while self._active_generation or self._waiting_answers:
                self._condition.wait(timeout=0.1)
            self._active_generation = True
        try:
            yield True
        finally:
            with self._condition:
                self._active_generation = False
                self._condition.notify_all()


class WorkflowEngine:
    """Run local RepoChat requests through LangGraph with durable job status."""

    PROMPT_VERSION = "repochat-prompt-v31"
    SCHEMA_VERSION = "validated-answer-v3"

    def __init__(
        self,
        database_path: str | Path,
        memory: ConversationMemory,
        model_slots: ChatModelSlots,
        retrieval_factory: Callable[[str], RetrievalService],
        *,
        retrieve: Callable[[str, str], EvidencePack] | None = None,
        token_counter: Callable[[list[dict[str, str]]], int] | None = None,
        prefetch_provider: Callable[[WorkflowRequest], tuple[str, str, EvidencePack] | None] | None = None,
        event_sink: Callable[[WorkflowEvent], None] | None = None,
        max_queued_jobs: int = 8,
    ) -> None:
        initialize_database(database_path)
        self.database_path = Path(database_path).expanduser().resolve()
        self.jobs = WorkflowJobStore(self.database_path)
        self.memory = memory
        self.model_slots = model_slots
        self.retrieval_factory = retrieval_factory
        self._retrieve = retrieve
        self.token_counter = token_counter or self._estimate_tokens
        self.prefetch_provider = prefetch_provider
        self.event_sink = event_sink
        self.resources = ResourceManager()
        self._requests: dict[str, WorkflowRequest] = {}
        self._run_context: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[WorkflowResult]] = {}
        self._lock = threading.RLock()
        self._event_lock = threading.Lock()
        self._event_sink_lock = threading.Lock()
        self._fallback_event_sequences: dict[str, int] = {}
        self._queue_slots = threading.BoundedSemaphore(max_queued_jobs)
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=max(1, min(max_queued_jobs, 4)), thread_name_prefix="repochat-workflow")
        self._graph = self._build_graph()

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, str]]) -> int:
        return sum(max(1, (len(item.get("content", "")) + 3) // 4) for item in messages)

    def submit(self, request: WorkflowRequest, *, batch_id: str | None = None) -> str:
        if not request.session_id.strip() or not request.repo_hash.strip() or not request.question.strip():
            raise ValueError("session_id, repo_hash and question are required")
        if request.prompt_mode not in {"simple", "analytical", "auto"}:
            raise ValueError("unsupported prompt mode")
        if not self._queue_slots.acquire(blocking=False):
            raise RuntimeError("workflow_queue_full")
        job_id = str(uuid.uuid4())
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("workflow_engine_closed")
                self.jobs.create(job_id, request.session_id, request.to_persisted_dict(), batch_id=batch_id)
                self._requests[job_id] = request
                self._cancel_events[job_id] = threading.Event()
                self._emit_event(job_id, "job_queued", "validate", "queued")
                self._futures[job_id] = self._executor.submit(self._run, job_id)
                self._futures[job_id].add_done_callback(lambda future: self._forget_run(job_id, future))
        except Exception:
            self._queue_slots.release()
            raise
        return job_id

    def submit_batch(self, requests: list[WorkflowRequest]) -> BatchSubmission:
        """Submit independent, resumable/cancellable parts as an ordered batch."""
        if not requests:
            raise ValueError("batch must contain at least one request")
        batch_id = str(uuid.uuid4())
        self.jobs.create_batch(batch_id)
        submitted: list[str] = []
        try:
            for item in requests:
                submitted.append(self.submit(item, batch_id=batch_id))
            self.jobs.set_batch_jobs(batch_id, submitted)
        except Exception:
            self.jobs.set_batch_jobs(batch_id, submitted)
            for job_id in submitted:
                self.cancel(job_id)
            self.jobs.refresh_batch(batch_id)
            raise
        self.jobs.refresh_batch(batch_id)
        return BatchSubmission(batch_id, tuple(submitted))

    def batch_status(self, batch_id: str) -> WorkflowBatch | None:
        return self.jobs.refresh_batch(batch_id)

    def cancel_batch(self, batch_id: str) -> bool:
        batch = self.jobs.get_batch(batch_id)
        if batch is None:
            return False
        accepted = False
        for job_id in batch.job_ids:
            accepted = self.cancel(job_id) or accepted
        self.jobs.refresh_batch(batch_id)
        return accepted

    def resume_batch(self, batch_id: str) -> list[str]:
        batch = self.jobs.get_batch(batch_id)
        if batch is None:
            return []
        resumed = [job_id for job_id in batch.job_ids if self.resume(job_id)]
        self.jobs.refresh_batch(batch_id)
        return resumed

    def queue_summary(self, session_id: str, source_message_ids: list[str], *, summarizer, version: str):
        """Queue P08 summary work behind answer generation on the shared local model."""
        def lower_priority_summarizer(messages):
            with self.resources.background_generation():
                return summarizer(messages)
        return self.memory.queue_summary(
            session_id, source_message_ids, summarizer=lower_priority_summarizer, version=version,
        )

    def status(self, job_id: str) -> WorkflowJob | None:
        return self.jobs.get(job_id)

    def events(self, job_id: str, *, after_sequence: int = 0, limit: int = 1000) -> list[WorkflowEvent]:
        """Load the durable, privacy-filtered event history for one job."""
        return [WorkflowEvent.from_dict(item) for item in self.jobs.list_events(
            job_id, after_sequence=after_sequence, limit=limit,
        )]

    def set_event_sink(
        self, event_sink: Callable[[WorkflowEvent], None] | None, *, replay_job_id: str | None = None,
    ) -> None:
        """Attach an observer and optionally replay one job's persisted events."""
        with self._event_sink_lock:
            self.event_sink = event_sink
        if event_sink is not None and replay_job_id is not None:
            for event in self.events(replay_job_id):
                event_sink(event)

    def result(self, job_id: str, *, timeout: float | None = None) -> WorkflowResult:
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            try:
                return future.result(timeout=timeout)
            except CancelledError:
                job = self.jobs.get(job_id)
                return WorkflowResult(job_id, job.status if job else "cancelled", None, job.error_code if job else None)
            finally:
                if future.done():
                    self._forget_run(job_id, future)
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError("workflow job not found")
        response = self._decode_response(job.result) if job.result else None
        return WorkflowResult(job_id, job.status, response, job.error_code)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancel_events.get(job_id)
            future = self._futures.get(job_id)
            if event is not None:
                event.set()
            accepted = self.jobs.request_cancel(job_id)
            if accepted:
                self._emit_event(job_id, "cancellation_requested", "cancelled", "cancel_requested",
                                 cancellation_status="requested")
            if future is not None and future.cancel():
                self.jobs.transition(job_id, status="cancelled", stage="cancelled")
                self._emit_event(job_id, "job_cancelled", "cancelled", "cancelled",
                                 cancellation_status="cancelled")
                return True
            return accepted

    def resume(self, job_id: str) -> bool:
        """Replay an interrupted request from its durable input, using idempotent writes."""
        job = self.jobs.get(job_id)
        if job is None or job.status not in {"queued", "running", "failed"}:
            return False
        request = WorkflowRequest(**job.request)
        with self._lock:
            if self._closed:
                return False
            previous = self._futures.get(job_id)
            if previous is not None:
                if not previous.done():
                    return False
                self._forget_run(job_id, previous)
            if not self._queue_slots.acquire(blocking=False):
                return False
            try:
                if not self.jobs.requeue(job_id):
                    self._queue_slots.release()
                    return False
                self._requests[job_id] = request
                self._cancel_events[job_id] = threading.Event()
                self._emit_event(job_id, "job_resumed", "validate", "queued")
                future = self._executor.submit(self._run, job_id)
                self._futures[job_id] = future
                future.add_done_callback(lambda done: self._forget_run(job_id, done))
                return True
            except Exception:
                self._queue_slots.release()
                raise

    def recover_interrupted(self) -> list[str]:
        """Return durable jobs eligible for explicit replay after process restart."""
        return [job.job_id for job in self.jobs.interrupted()]

    def settle_interrupted(self) -> None:
        """Finalize interrupted jobs when the desktop has exclusive use of its data."""
        for job_id, status in self.jobs.settle_interrupted():
            self._emit_event(
                job_id, f"job_{status}", "recovery", status,
                error_code="workflow_interrupted" if status == "failed" else None,
                cancellation_status="cancelled" if status == "cancelled" else None,
            )
            with self._event_lock:
                self._fallback_event_sequences.pop(job_id, None)

    def _forget_run(self, job_id: str, future: Future[WorkflowResult]) -> None:
        with self._lock:
            if self._futures.get(job_id) is not future:
                return
            self._futures.pop(job_id)
            self._requests.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._run_context.pop(job_id, None)
            with self._event_lock:
                self._fallback_event_sequences.pop(job_id, None)
            self._queue_slots.release()

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            for event in self._cancel_events.values():
                event.set()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def _run(self, job_id: str) -> WorkflowResult:
        try:
            if self.jobs.start_stage(job_id, "starting"):
                self._emit_event(job_id, "job_started", "validate", "running")
                self._graph.invoke({"job_id": job_id, "stage": "starting", "branch": "continue"})
            job = self.jobs.get(job_id)
            response = self._decode_response(job.result) if job and job.result else None
            result = WorkflowResult(job_id, job.status if job else "failed", response, job.error_code if job else "job_missing")
            if job and job.batch_id:
                self.jobs.refresh_batch(job.batch_id)
            self._emit_event(
                job_id,
                "job_completed" if result.status == "completed" else f"job_{result.status}",
                "persist" if result.status == "completed" else result.status,
                result.status,
                error_code=result.error_code,
            )
            return result
        except Exception:
            job = self.jobs.get(job_id)
            if job and job.status == "completed" and job.result:
                return WorkflowResult(job_id, job.status, self._decode_response(job.result), job.error_code)
            self.jobs.transition(job_id, status="failed", stage="failed", error_code="workflow_failed")
            job = self.jobs.get(job_id)
            self._emit_event(job_id, "job_failed", "workflow", "failed", error_code="workflow_failed")
            if job and job.batch_id:
                self.jobs.refresh_batch(job.batch_id)
            return WorkflowResult(job_id, "failed", None, job.error_code if job else "workflow_failed")

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        nodes = {
            "validate": self._node_validate,
            "load_context": self._node_context,
            "persist_user": self._node_user_message,
            "retrieve": self._node_retrieve,
            "answer_cache": self._node_cache,
            "route": self._node_route,
            "generate_validate": self._node_generate,
            "persist": self._node_persist,
        }
        for name, node in nodes.items():
            graph.add_node(name, self._tracked_node(name, node))
        graph.add_edge(START, "validate")
        graph.add_conditional_edges("validate", self._next, {"continue": "load_context", "end": END})
        graph.add_conditional_edges("load_context", self._next, {"continue": "persist_user", "end": END})
        graph.add_conditional_edges("persist_user", self._next, {"continue": "retrieve", "end": END})
        graph.add_conditional_edges("retrieve", self._next, {"continue": "answer_cache", "end": END})
        graph.add_conditional_edges("answer_cache", self._after_cache, {"hit": "persist", "continue": "route", "end": END})
        graph.add_conditional_edges("route", self._next, {"continue": "generate_validate", "end": END})
        graph.add_conditional_edges("generate_validate", self._next, {"continue": "persist", "end": END})
        graph.add_edge("persist", END)
        return graph.compile()

    def _tracked_node(self, name: str, node: Callable[[WorkflowState], dict[str, str]]):
        def run(state: WorkflowState) -> dict[str, str]:
            job_id = state["job_id"]
            started = time.perf_counter()
            self._emit_event(job_id, "stage_started", name, "running")
            try:
                result = node(state)
            except Exception:
                job = self.jobs.get(job_id)
                self._emit_event(
                    job_id, "stage_failed", name, "failed",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    error_code=job.error_code if job else "workflow_failed",
                )
                raise
            job = self.jobs.get(job_id)
            if job and job.status == "failed":
                event_type, status = "stage_failed", "failed"
            elif job and job.status in {"cancelled", "cancel_requested"}:
                event_type, status = "stage_cancelled", "cancelled"
            else:
                event_type, status = "stage_completed", "success"
            self._emit_event(
                job_id, event_type, name, status,
                duration_ms=(time.perf_counter() - started) * 1000,
                error_code=job.error_code if job and status == "failed" else None,
                cancellation_status="cancelled" if status == "cancelled" else None,
            )
            return result
        return run

    def _emit_event(
        self, job_id: str, event_type: str, stage: str, status: str, **metadata: Any,
    ) -> None:
        """Persist and publish only operational metadata and validated answers."""
        try:
            job = self.jobs.get(job_id)
        except Exception:
            job = None
        request = self._requests.get(job_id)
        payload: dict[str, Any] = {
            "job_id": job_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event_type": event_type,
            "stage": stage,
            "status": status,
            "session_id": job.session_id if job else None,
            "repository": request.repo_hash if request else job.request.get("repo_hash") if job else None,
            **metadata,
        }
        try:
            recorded = self.jobs.record_event(payload)
        except Exception:
            # Observability must not make a valid answer workflow fail.
            with self._event_lock:
                sequence = self._fallback_event_sequences.get(job_id, 0) + 1
                self._fallback_event_sequences[job_id] = sequence
            recorded = {**payload, "sequence": sequence, "event_id": None}
        with self._event_sink_lock:
            event_sink = self.event_sink
        if event_sink is not None:
            try:
                event_sink(WorkflowEvent.from_dict(recorded))
            except Exception:
                # UI observers are best-effort and never run inside the Qt thread.
                pass

    def _request(self, state: WorkflowState) -> WorkflowRequest:
        return self._requests[state["job_id"]]

    def _event(self, state: WorkflowState) -> threading.Event:
        return self._cancel_events[state["job_id"]]

    def _begin(self, state: WorkflowState, stage: str) -> dict[str, str]:
        job_id = state["job_id"]
        if self._event(state).is_set() or not self.jobs.start_stage(job_id, stage):
            self.jobs.transition(job_id, status="cancelled", stage="cancelled")
            return {"stage": "cancelled", "branch": "end"}
        return {"stage": stage, "branch": "continue"}

    def _next(self, state: WorkflowState) -> str:
        return state.get("branch", "continue") if state.get("branch") == "end" else "continue"

    def _node_validate(self, state: WorkflowState) -> dict[str, str]:
        request = self._request(state)
        if not request.session_id.strip() or not request.repo_hash.strip() or not request.question.strip():
            self.jobs.transition(state["job_id"], status="failed", stage="failed", error_code="invalid_request")
            return {"branch": "end", "stage": "failed"}
        progress = self._begin(state, "validating_request")
        if progress["branch"] == "end":
            return progress
        return progress

    def _node_context(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "loading_context")
        if progress["branch"] == "end":
            return progress
        request = self._request(state)
        try:
            context = self.memory.assemble_context(
                request.session_id, request.question, history_token_budget=800,
                count_tokens=self.token_counter, exclude_workflow_job_id=state["job_id"],
            )
            with self._lock:
                self._run_context[state["job_id"]] = {"context": context}
        except Exception:
            self.jobs.transition(state["job_id"], status="failed", stage="failed", error_code="context_load_failed")
            return {"branch": "end", "stage": "failed"}
        return progress

    def _node_user_message(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "persisting_user_message")
        if progress["branch"] == "end":
            return progress
        request = self._request(state)
        try:
            self.memory.add_message(
                request.session_id, "user", request.question, repo_hash=request.repo_hash,
                status="submitted", message_id=self._message_id(state["job_id"], "user"),
                workflow_job_id=state["job_id"],
            )
        except Exception:
            self.jobs.transition(state["job_id"], status="failed", stage="failed", error_code="history_write_failed")
            return {"branch": "end", "stage": "failed"}
        return progress

    def _node_retrieve(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "retrieving")
        if progress["branch"] == "end":
            return progress
        request = self._request(state)
        query_hash = self._query_hash(request.question)
        pack = None
        prefetched = request.prefetch
        prefetch_query_hash = request.prefetch_query_hash
        if prefetched is None and self.prefetch_provider is not None:
            try:
                supplied = self.prefetch_provider(request)
                if supplied is not None:
                    p_query_hash, p_repo_hash, p_pack = supplied
                    if p_query_hash == query_hash and p_repo_hash == request.repo_hash and p_pack.repo_hash == request.repo_hash:
                        prefetched = p_pack
                        prefetch_query_hash = p_query_hash
            except Exception:
                prefetched = None
        if prefetched is not None and prefetch_query_hash == query_hash and prefetched.repo_hash == request.repo_hash:
            pack = prefetched
        if pack is None:
            try:
                if self._retrieve is not None:
                    pack = self._retrieve(request.question, request.repo_hash)
                else:
                    pack = self.retrieval_factory(request.repo_hash).retrieve(request.question, repo_hash=request.repo_hash)
            except Exception:
                self.jobs.transition(state["job_id"], status="failed", stage="failed", error_code="retrieval_failed")
                return {"branch": "end", "stage": "failed"}
        with self._lock:
            self._run_context[state["job_id"]]["evidence"] = pack
        self._emit_event(
            state["job_id"], "retrieval_completed", "retrieve", "success",
            evidence_count=len(pack.evidence),
        )
        return progress

    def _node_cache(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "checking_answer_cache")
        if progress["branch"] == "end":
            return progress
        request = self._request(state)
        runtime = self._run_context[state["job_id"]]
        pack: EvidencePack = runtime["evidence"]
        model_mode = self._model_mode(request)
        model_config = self.model_slots.to_dict()[model_mode]
        cache_key, model_id = self._answer_cache_key(request, runtime["context"], pack, model_config)
        try:
            cached = self.jobs.cache_get(cache_key)
        except Exception:
            logger.warning("Could not read the validated answer cache", exc_info=True)
            cached = None
        if (
            cached and cached.get("repo_hash") == request.repo_hash
            and cached.get("model_id") == model_id
            and cached.get("prompt_version") == self.PROMPT_VERSION
            and cached.get("schema_version") == self.SCHEMA_VERSION
            and cached.get("evidence_ids") == [item.chunk_id for item in pack.evidence]
        ):
            candidate = AnswerCandidate(
                answer=cached.get("answer", ""), citations=tuple(cached.get("citation_ids", [])),
                insufficient_evidence=False, uncertainty=cached.get("uncertainty"), raw_text="",
            )
            validated = validate_candidate(candidate, pack)
            if validated.accepted:
                runtime["response"] = validated.response
                runtime["cache_hit"] = True
                runtime["cache_key"], runtime["model_id"] = cache_key, model_id
                runtime["prompt_mode"] = model_mode
                self._emit_event(
                    state["job_id"], "cache_checked", "answer_cache", "success",
                    cache_status="hit", model_slot=model_mode, model_id=model_id,
                )
                return {"branch": "hit", "stage": "cache_hit"}
        if pack.insufficient_evidence or not pack.evidence:
            runtime["response"] = ValidatedAnswer(
                answer=localized_abstention(request.question), status="abstained", citations=(), uncertainty=None,
            )
            runtime["cache_key"], runtime["model_id"] = cache_key, model_id
            runtime["prompt_mode"] = model_mode
            self._emit_event(
                state["job_id"], "cache_checked", "answer_cache", "success",
                cache_status="miss", model_slot=model_mode, model_id=model_id,
            )
            return {"branch": "hit", "stage": "insufficient_evidence"}
        self._emit_event(
            state["job_id"], "cache_checked", "answer_cache", "success",
            cache_status="miss", model_slot=model_mode, model_id=model_id,
        )
        runtime["cache_key"], runtime["model_id"] = cache_key, model_id
        return {"branch": "continue", "stage": "cache_miss"}

    def _after_cache(self, state: WorkflowState) -> str:
        if state.get("branch") == "end":
            return "end"
        runtime = self._run_context.get(state["job_id"], {})
        if runtime.get("response") is not None:
            return "hit"
        return "continue"

    def _node_route(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "routing_model")
        if progress["branch"] == "end":
            return progress
        mode = self._model_mode(self._request(state))
        runtime = self._run_context[state["job_id"]]
        runtime["prompt_mode"] = mode
        config = self.model_slots.to_dict()[mode]
        runtime["model_id"] = str(config["model_id"])
        self._emit_event(
            state["job_id"], "model_selected", "route", "success",
            model_slot=mode, model_id=runtime["model_id"],
        )
        return progress

    def _node_generate(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "generating_and_validating")
        if progress["branch"] == "end":
            return progress
        job_id = state["job_id"]
        request = self._request(state)
        runtime = self._run_context[job_id]
        pack: EvidencePack = runtime["evidence"]
        gen_request = GenerationRequest.with_context_bundle(
            runtime["context"], pack, prompt_mode=runtime["prompt_mode"],
        )
        cancel_event = self._event(state)
        self._emit_event(
            job_id, "generation_started", "generate_validate", "running",
            model_slot=runtime["prompt_mode"], model_id=runtime["model_id"], repair_count=0,
        )

        def generate(current_request):
            with self.resources.answer_generation(cancel_event):
                started = time.perf_counter()
                for event in self.model_slots.stream(current_request, cancel_event=cancel_event):
                    if event.type == "retrying":
                        self._emit_event(
                            job_id, "model_retrying", "generate_validate", "retrying",
                            model_slot=runtime["prompt_mode"], model_id=runtime["model_id"],
                            error_code=event.error_code,
                            repair_count=runtime.get("repair_count", 0),
                        )
                    elif event.type == "failed":
                        self._emit_event(
                            job_id, "model_call_failed", "generate_validate", "failed",
                            model_slot=runtime["prompt_mode"], model_id=runtime["model_id"],
                            error_code=event.error_code,
                        )
                    elif event.type == "cancelled":
                        self._emit_event(
                            job_id, "model_call_cancelled", "generate_validate", "cancelled",
                            model_slot=runtime["prompt_mode"], model_id=runtime["model_id"],
                            cancellation_status="cancelled",
                        )
                    if event.type in {"complete", "failed", "cancelled"}:
                        self._emit_event(
                            job_id, "model_attempt_finished", "generate_validate",
                            {"complete": "success", "failed": "failed", "cancelled": "cancelled"}[event.type],
                            duration_ms=(time.perf_counter() - started) * 1000,
                            model_slot=runtime["prompt_mode"], model_id=runtime["model_id"],
                            repair_count=runtime.get("repair_count", 0), error_code=event.error_code,
                        )
                    yield event

        repair_error = None

        def repair(_candidate, errors, same_pack):
            nonlocal repair_error
            runtime["repair_count"] = runtime.get("repair_count", 0) + 1
            self._emit_event(
                job_id, "repair_started", "generate_validate", "running",
                model_slot=runtime["prompt_mode"], model_id=runtime["model_id"],
                repair_count=runtime["repair_count"],
            )
            repair_request = replace(gen_request, evidence_pack=same_pack, repair_errors=tuple(errors))
            repaired = None
            with closing(generate(repair_request)) as events:
                for event in events:
                    if event.type == "complete" and event.candidate is not None:
                        repaired = event.candidate
                        break
                    if event.type == "failed":
                        repair_error = event.error_code or "generation_failed"
                        break
                    if event.type == "cancelled":
                        break
            if repaired is None:
                raise RuntimeError("repair generation did not produce a candidate")
            return repaired

        outcome = generate_validated(generate, gen_request, repair=repair)
        if cancel_event.is_set():
            self.jobs.transition(job_id, status="cancelled", stage="cancelled")
            return {"branch": "end", "stage": "cancelled"}
        generation_error = outcome.reason_code if outcome.attempts == 0 else repair_error
        if generation_error is not None:
            self.jobs.transition(job_id, status="failed", stage="failed", error_code=generation_error)
            return {"branch": "end", "stage": "failed"}
        runtime["outcome"] = outcome
        runtime["response"] = outcome.response
        return progress

    def _emit_answer_ready(
        self, job_id: str, stage: str, response: ValidatedAnswer, *, error_code: str | None = None,
    ) -> None:
        status = "accepted" if response.status == "answered" else "abstained"
        citations = tuple(self._citation_label(item) for item in response.citations)
        self._emit_event(
            job_id, "answer_ready", stage, status,
            validated_answer=response.answer, citations=citations, error_code=error_code,
        )

    @staticmethod
    def _citation_label(citation: Any) -> str:
        location = citation.path
        if citation.line_start is not None:
            location += f":{citation.line_start}"
            if citation.line_end is not None and citation.line_end != citation.line_start:
                location += f"-{citation.line_end}"
        elif citation.page_start is not None:
            location += f" p.{citation.page_start}"
            if citation.page_end is not None and citation.page_end != citation.page_start:
                location += f"-{citation.page_end}"
        return location

    def _node_persist(self, state: WorkflowState) -> dict[str, str]:
        progress = self._begin(state, "persisting_result")
        if progress["branch"] == "end":
            return progress
        job_id = state["job_id"]
        request = self._request(state)
        runtime = self._run_context[job_id]
        response: ValidatedAnswer = runtime["response"]
        ids = [item.chunk_id for item in response.citations]

        def write_message(connection):
            assistant_id = self._message_id(job_id, "assistant")
            # Older releases could save an assistant message and fail before the job result.
            connection.execute(
                "DELETE FROM chat_messages WHERE id = ? AND session_id = ? AND role = 'assistant' AND workflow_job_id = ?",
                (assistant_id, request.session_id, job_id),
            )
            self.memory.add_message(
                request.session_id, "assistant", response.answer, repo_hash=request.repo_hash,
                citations=ids, status=response.status,
                message_id=assistant_id,
                workflow_job_id=job_id, connection=connection,
            )

        outcome: SafetyOutcome | None = runtime.get("outcome")
        reason = outcome.reason_code if outcome else None
        try:
            completed = not self._event(state).is_set() and self.jobs.complete(
                job_id, stage=response.status, result=self._encode_response(response),
                error_code=reason, write_message=write_message,
            )
        except Exception:
            self.jobs.transition(job_id, status="failed", stage="failed", error_code="result_persistence_failed")
            return {"branch": "end", "stage": "failed"}
        if not completed:
            self.jobs.transition(job_id, status="cancelled", stage="cancelled")
            return {"branch": "end", "stage": "cancelled"}

        stage = "generate_validate" if outcome else "answer_cache"
        self._emit_answer_ready(job_id, stage, response, error_code=reason)
        if response.status == "answered" and not runtime.get("cache_hit"):
            try:
                self.jobs.cache_put(
                    cache_key=runtime["cache_key"], repo_hash=request.repo_hash,
                    model_id=runtime["model_id"], prompt_version=self.PROMPT_VERSION,
                    schema_version=self.SCHEMA_VERSION, evidence_ids=[item.chunk_id for item in runtime["evidence"].evidence],
                    response={"repo_hash": request.repo_hash, "answer": response.answer,
                              "citation_ids": ids, "uncertainty": response.uncertainty},
                )
            except Exception:
                logger.warning("Could not cache the completed workflow answer", exc_info=True)
        return {"branch": "end", "stage": "completed"}

    def _answer_cache_key(self, request, context, pack, model_config):
        model_id = str(model_config["model_id"])
        payload = {
            "repo_hash": request.repo_hash,
            "question": " ".join(request.question.casefold().split()),
            "model": model_config,
            "prompt_version": self.PROMPT_VERSION,
            "schema_version": self.SCHEMA_VERSION,
            "threshold_version": pack.evidence_threshold_version,
            "evidence_ids": [item.chunk_id for item in pack.evidence],
            "history": context.selected_history,
            "summaries": context.selected_summaries,
        }
        key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
        return key, model_id

    @staticmethod
    def _model_mode(request: WorkflowRequest) -> str:
        if request.prompt_mode in {"simple", "analytical"}:
            return request.prompt_mode
        query = request.question.casefold()
        analytical_hints = (
            "compare", "versus", "difference", "across", " and ", " when ", " while ",
            " then ", " steps ", " in order ", " plus ", " additionally ", "چند فایل",
            "مقایسه", "تفاوت", "وقتی", "همچنین", "سپس", "مراحل", "به‌ترتیب", " و ",
        )
        return "analytical" if any(hint in query for hint in analytical_hints) or len(request.question.split()) > 24 else "simple"

    @staticmethod
    def _query_hash(question: str) -> str:
        return hashlib.sha256(" ".join(question.casefold().split()).encode()).hexdigest()

    @staticmethod
    def _message_id(job_id: str, role: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"repochat:{job_id}:{role}"))

    @staticmethod
    def _encode_response(response: ValidatedAnswer) -> dict[str, Any]:
        return {
            "answer": response.answer, "status": response.status,
            "citations": [asdict(item) for item in response.citations],
            "uncertainty": response.uncertainty, "clarification": response.clarification,
        }

    @staticmethod
    def _decode_response(value: dict[str, Any]) -> ValidatedAnswer:
        from app.safety.validation import CitationReference

        return ValidatedAnswer(
            answer=value["answer"], status=value["status"],
            citations=tuple(CitationReference(**item) for item in value.get("citations", [])),
            uncertainty=value.get("uncertainty"), clarification=value.get("clarification"),
        )

