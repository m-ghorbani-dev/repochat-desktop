import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.memory import ConversationMemory
from app.models import AnswerCandidate, GenerationEvent
from app.retrieval import Evidence, EvidencePack
from app.storage.database import initialize_database
from app.workflows import WorkflowEngine, WorkflowRequest


class FakeRetrieval:
    def __init__(self, pack):
        self.pack = pack

    def retrieve(self, query, *, repo_hash):
        assert self.pack.repo_hash == repo_hash
        return self.pack


class FakeSlots:
    def __init__(self, *, blocking=False, insufficient=False):
        self.calls = 0
        self.started = threading.Event()
        self.blocking = blocking
        self.insufficient = insufficient

    def to_dict(self):
        return {
            "simple": {"model_id": "local-qwen", "model_path": "/models/qwen", "max_context_tokens": 2048},
            "analytical": {"model_id": "local-qwen", "model_path": "/models/qwen", "max_context_tokens": 2048},
        }

    def stream(self, request, *, cancel_event=None):
        self.calls += 1
        self.started.set()
        if self.blocking:
            while not cancel_event.is_set():
                time.sleep(0.01)
            yield GenerationEvent(type="cancelled")
            return
        yield GenerationEvent(type="complete", candidate=AnswerCandidate(
            answer="Search returns matching chunks.", citations=("chunk-1",),
            insufficient_evidence=False, uncertainty=None, raw_text="{}",
        ))


class WorkflowEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "repochat.sqlite3"
        initialize_database(self.db)
        self.memory = ConversationMemory(self.db)
        evidence = Evidence(
            source_id="src", chunk_id="chunk-1", repo_hash="repo-hash", path="src/search.py",
            symbol="search", line_start=1, line_end=4, page_start=None, page_end=None,
            excerpt="def search(): return chunks", score=0.04, score_metadata={"bm25": 0.7},
        )
        self.pack = EvidencePack("how search works", "semantic", "repo-hash", (evidence,), False)
        self.slots = FakeSlots()
        self.engine = WorkflowEngine(
            self.db, self.memory, self.slots,
            retrieval_factory=lambda _repo: FakeRetrieval(self.pack),
            max_queued_jobs=1,
        )

    def tearDown(self):
        self.engine.close()
        self.memory.close()
        self.temp.cleanup()

    def test_auto_mode_selects_analytical_for_multi_part_questions(self):
        questions = (
            "Which packages do the faiss and pdf extras install?",
            "When citations are enabled, what fields are stored and which errors are reported?",
            "در RAGPipeline.query ابتدا چه می‌شود؟ وقتی citations فعال است چه فیلدهایی نگه داشته می‌شوند؟",
            "What steps run in order to build the answer?",
        )
        for question in questions:
            with self.subTest(question=question):
                request = WorkflowRequest("s", "repo-hash", question, "auto")
                self.assertEqual(self.engine._model_mode(request), "analytical")

        simple = WorkflowRequest("s", "repo-hash", "What command runs mypy?", "auto")
        self.assertEqual(self.engine._model_mode(simple), "simple")

    def test_graph_completes_only_with_validated_answer_and_persists_idempotently(self):
        job_id = self.engine.submit(WorkflowRequest("s1", "repo-hash", "how search works", "simple"))
        result = self.engine.result(job_id, timeout=3)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.response.status, "answered")
        rows = self.memory.list_messages("s1")
        self.assertEqual([(row.role, row.status) for row in rows], [("user", "submitted"), ("assistant", "answered")])
        self.assertEqual(rows[-1].citations, ("chunk-1",))
        self.assertEqual({row.workflow_job_id for row in rows}, {job_id})

    def test_validated_answer_cache_is_reused_across_empty_sessions(self):
        first = self.engine.submit(WorkflowRequest("s1", "repo-hash", "how search works", "simple"))
        self.assertEqual(self.engine.result(first, timeout=3).status, "completed")
        second = self.engine.submit(WorkflowRequest("s2", "repo-hash", "how search works", "simple"))
        result = self.engine.result(second, timeout=3)
        self.assertEqual(result.response.status, "answered")
        self.assertEqual(self.slots.calls, 1)

    def test_cache_write_failure_does_not_fail_a_committed_answer(self):
        with patch.object(self.engine.jobs, "cache_put", side_effect=OSError("simulated cache write failure")):
            job_id = self.engine.submit(WorkflowRequest("cache-failure", "repo-hash", "how search works"))
            result = self.engine.result(job_id, timeout=3)
        self.assertEqual(result.status, "completed")
        self.assertEqual(self.memory.list_messages("cache-failure")[-1].content, result.response.answer)
        self.assertEqual(self.engine.result(job_id), result)
        self.assertEqual(self.engine._requests, {})
        self.assertEqual(self.engine._cancel_events, {})
        self.assertEqual(self.engine._run_context, {})

    def test_assistant_write_and_terminal_job_result_roll_back_together(self):
        original = self.memory.add_message

        def fail_after_insert(session_id, role, content, **kwargs):
            message = original(session_id, role, content, **kwargs)
            if role == "assistant":
                raise OSError("simulated failure after insert")
            return message

        with patch.object(self.memory, "add_message", side_effect=fail_after_insert):
            job_id = self.engine.submit(WorkflowRequest("rollback", "repo-hash", "how search works"))
            result = self.engine.result(job_id, timeout=3)
        self.assertEqual((result.status, result.error_code, result.response), ("failed", "result_persistence_failed", None))
        self.assertEqual([msg.role for msg in self.memory.list_messages("rollback")], ["user"])
        self.assertNotIn("answer_ready", [event.event_type for event in self.engine.events(job_id)])
        self.assertTrue(self.engine.resume(job_id))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "completed")
        self.assertEqual([msg.role for msg in self.memory.list_messages("rollback")], ["user", "assistant"])

    def test_empty_evidence_abstains_without_loading_model(self):
        empty = EvidencePack("q", "semantic", "repo-hash", (), True)
        self.engine.retrieval_factory = lambda _repo: FakeRetrieval(empty)
        job_id = self.engine.submit(WorkflowRequest("s", "repo-hash", "unanswerable question", "simple"))
        result = self.engine.result(job_id, timeout=3)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.response.status, "abstained")
        self.assertEqual(self.slots.calls, 0)

    def test_missing_model_is_a_failed_job_not_an_evidence_abstention(self):
        failure = GenerationEvent(type="failed", error_code="model_missing")
        with patch.object(self.slots, "stream", return_value=iter((failure,))):
            job_id = self.engine.submit(WorkflowRequest("missing-model", "repo-hash", "how search works"))
            result = self.engine.result(job_id, timeout=3)
        self.assertEqual((result.status, result.error_code, result.response), ("failed", "model_missing", None))
        self.assertEqual([row.role for row in self.memory.list_messages("missing-model")], ["user"])

    def test_repair_generation_timeout_reports_a_failed_job(self):
        invalid = GenerationEvent(type="complete", candidate=AnswerCandidate(
            answer="", citations=(), insufficient_evidence=False, uncertainty=None, raw_text="{}",
        ))
        timeout = GenerationEvent(type="failed", error_code="generation_timeout")
        with patch.object(self.slots, "stream", side_effect=[iter((invalid,)), iter((timeout,))]):
            job_id = self.engine.submit(WorkflowRequest("repair-timeout", "repo-hash", "how search works"))
            result = self.engine.result(job_id, timeout=3)
        self.assertEqual((result.status, result.error_code, result.response), ("failed", "generation_timeout", None))
        self.assertEqual([row.role for row in self.memory.list_messages("repair-timeout")], ["user"])

    def test_cancel_during_generation_never_persists_partial_answer(self):
        self.engine.close()
        self.slots = FakeSlots(blocking=True)
        self.engine = WorkflowEngine(
            self.db, self.memory, self.slots,
            retrieval_factory=lambda _repo: FakeRetrieval(self.pack), max_queued_jobs=1,
        )
        job_id = self.engine.submit(WorkflowRequest("cancel-session", "repo-hash", "how search works", "simple"))
        self.assertTrue(self.slots.started.wait(timeout=2))
        self.assertTrue(self.engine.cancel(job_id))
        result = self.engine.result(job_id, timeout=3)
        self.assertEqual(result.status, "cancelled")
        rows = self.memory.list_messages("cancel-session")
        self.assertEqual([row.role for row in rows], ["user"])

    def test_prefetch_is_used_only_when_query_and_repository_hash_match(self):
        calls = []
        self.engine.retrieval_factory = lambda _repo: calls.append("retrieved") or FakeRetrieval(self.pack)
        query = "how search works"
        job_id = self.engine.submit(WorkflowRequest(
            "prefetch", "repo-hash", query, "simple", prefetch=self.pack,
            prefetch_query_hash=self.engine._query_hash(query),
        ))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "completed")
        self.assertEqual(calls, [])

    def test_batch_submits_independent_resumable_jobs(self):
        self.engine.close()
        self.engine = WorkflowEngine(
            self.db, self.memory, self.slots,
            retrieval_factory=lambda _repo: FakeRetrieval(self.pack), max_queued_jobs=4,
        )
        batch = self.engine.submit_batch([
            WorkflowRequest("batch", "repo-hash", "how search works", "simple"),
            WorkflowRequest("batch", "repo-hash", "explain search", "analytical"),
        ])
        results = [self.engine.result(job_id, timeout=4) for job_id in batch.job_ids]
        self.assertEqual(len(batch.job_ids), 2)
        self.assertTrue(all(item.status == "completed" for item in results))
        self.assertEqual(self.engine.batch_status(batch.batch_id).status, "completed")

    def test_failed_job_can_resume_from_durable_request_without_duplicate_user_message(self):
        calls = []

        class FlakyRetrieval:
            def retrieve(inner, query, *, repo_hash):
                calls.append(query)
                if len(calls) == 1:
                    raise RuntimeError("temporary retrieval failure")
                return self.pack

        self.engine.retrieval_factory = lambda _repo: FlakyRetrieval()
        job_id = self.engine.submit(WorkflowRequest("resume", "repo-hash", "how search works", "simple"))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "failed")
        self.assertTrue(self.engine.resume(job_id))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "completed")
        rows = self.memory.list_messages("resume")
        self.assertEqual([row.role for row in rows].count("user"), 1)

    def test_interrupted_job_replays_after_engine_restart(self):
        calls = []

        class FlakyRetrieval:
            def retrieve(inner, query, *, repo_hash):
                calls.append(query)
                if len(calls) == 1:
                    raise RuntimeError("temporary retrieval failure")
                return self.pack

        self.engine.retrieval_factory = lambda _repo: FlakyRetrieval()
        job_id = self.engine.submit(WorkflowRequest("restart", "repo-hash", "how search works", "simple"))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "failed")
        self.engine.jobs.transition(job_id, status="running", stage="retrieving")
        self.engine.close()
        self.engine = WorkflowEngine(
            self.db, self.memory, self.slots,
            retrieval_factory=lambda _repo: FlakyRetrieval(), max_queued_jobs=1,
        )
        self.assertEqual(self.engine.recover_interrupted(), [job_id])
        self.assertTrue(self.engine.resume(job_id))
        self.assertEqual(self.engine.result(job_id, timeout=3).status, "completed")
        rows = self.memory.list_messages("restart")
        self.assertEqual([row.role for row in rows].count("user"), 1)

    def test_workflow_emits_durable_ordered_safe_events(self):
        observed = []
        self.engine.event_sink = observed.append
        job_id = self.engine.submit(WorkflowRequest("trace", "repo-hash", "how search works", "simple"))
        result = self.engine.result(job_id, timeout=3)
        self.assertEqual(result.status, "completed")

        events = self.engine.events(job_id)
        self.assertGreater(len(events), 10)
        self.assertEqual([event.sequence for event in events], list(range(1, len(events) + 1)))
        self.assertEqual([event.global_sequence for event in events], sorted(event.global_sequence for event in events))
        self.assertEqual(events[0].event_type, "job_queued")
        self.assertEqual(events[-1].event_type, "job_completed")
        self.assertIn("retrieve", [event.stage for event in events if event.event_type == "stage_started"])
        accepted = next(event for event in events if event.event_type == "answer_ready")
        self.assertEqual(accepted.status, "accepted")
        self.assertEqual(accepted.validated_answer, "Search returns matching chunks.")
        self.assertEqual(accepted.citations, ("src/search.py:1-4",))
        assistant = self.memory.list_messages("trace")[-1]
        self.assertEqual(assistant.workflow_job_id, job_id)
        self.assertTrue(all("question" not in event.to_dict() for event in events))
        self.assertTrue(all("raw_text" not in event.to_dict() for event in events))
        self.assertTrue(observed)
        self.assertEqual(observed[-1].event_type, "job_completed")
        replayed = []
        self.engine.set_event_sink(replayed.append, replay_job_id=job_id)
        self.assertEqual([item.sequence for item in replayed], [item.sequence for item in events])


if __name__ == "__main__":
    unittest.main()
