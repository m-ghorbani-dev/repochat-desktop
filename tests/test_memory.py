import tempfile
import threading
import unittest
from pathlib import Path

from app.memory import ConversationMemory
from app.storage.database import initialize_database


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "repochat.sqlite3"
        initialize_database(self.db)
        self.memory = ConversationMemory(self.db)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_messages_persist_with_metadata_and_are_session_scoped(self):
        saved = self.memory.add_message("s1", "assistant", "Found handler", repo_hash="abc", citations=["chunk-1"])
        self.memory.add_message("s2", "user", "private question")
        reopened = ConversationMemory(self.db)
        rows = reopened.list_messages("s1")
        self.assertEqual([m.id for m in rows], [saved.id])
        self.assertEqual(rows[0].citations, ("chunk-1",))
        self.assertEqual(rows[0].repo_hash, "abc")

    def test_empty_sessions_persist_and_first_user_message_sets_title(self):
        created = self.memory.create_session(title="گفت‌وگوی آزمایشی", repo_hash="repo-hash")
        self.assertEqual(self.memory.list_sessions()[0].session_id, created.session_id)
        self.assertEqual(self.memory.list_sessions()[0].title, "گفت‌وگوی آزمایشی")

        self.memory.create_session(session_id="auto-title")
        self.memory.add_message("auto-title", "user", "تحلیل مسیر پاسخ")
        row = next(item for item in self.memory.list_sessions() if item.session_id == "auto-title")
        self.assertEqual(row.title, "تحلیل مسیر پاسخ")

    def test_session_rejects_invalid_title(self):
        with self.assertRaises(ValueError):
            self.memory.create_session(title="  ")

    def test_related_history_selected_within_budget_and_unrelated_omitted(self):
        self.memory.add_message("s", "user", "Explain parser tokenization", token_estimate=6)
        self.memory.add_message("s", "assistant", "Parser splits tokens", token_estimate=5)
        self.memory.add_message("s", "user", "What is the weather", token_estimate=5)
        result = self.memory.select_relevant("s", "How does parser tokenization work", token_budget=11)
        self.assertEqual([item["role"] for item in result], ["user", "assistant"])
        self.assertEqual(self.memory.select_relevant("s", "unrelated astronomy", token_budget=100), ())

    def test_selected_history_never_crosses_session_boundary(self):
        self.memory.add_message("s1", "user", "parser configuration question")
        self.memory.add_message("s2", "user", "parser configuration answer")
        self.assertEqual(self.memory.select_relevant("s1", "parser configuration", token_budget=100)[0]["content"], "parser configuration question")

    def test_question_words_do_not_reuse_an_unrelated_persian_turn(self):
        old_question = "ایندکس چه زمانی با mmap باز می‌شود؟"
        self.memory.add_message("s", "user", old_question)
        self.memory.add_message("s", "assistant", "ایندکس از فایل حافظه‌نگاشت بارگذاری می‌شود.")
        self.assertEqual(self.memory.select_relevant(
            "s", "برنامه بر چه اساسی تصمیم می‌گیرد از پاسخ دادن خودداری کند؟", token_budget=100,
        ), ())
        related = self.memory.select_relevant("s", "mmap چه اثری دارد؟", token_budget=100)
        self.assertEqual([item["content"] for item in related], [old_question])

    def test_context_bundle_uses_supplied_tokenizer_measurement(self):
        self.memory.add_message("s", "user", "parser token analysis", token_estimate=1)
        self.memory.add_message("s", "assistant", "parser token answer", token_estimate=1)

        def count_tokens(messages):
            return sum(len(message["content"].split()) * 3 for message in messages)

        bundle = self.memory.assemble_context(
            "s", "parser token", history_token_budget=12, count_tokens=count_tokens,
        )
        self.assertEqual(bundle.history_tokens, count_tokens(bundle.selected_history))
        self.assertLessEqual(bundle.history_tokens, 12)
        self.assertEqual(bundle.question, "parser token")

    def test_recent_related_raw_messages_are_preferred_but_unrelated_are_omitted(self):
        self.memory.add_message("s", "user", "parser parser parser token", token_estimate=6)
        for index in range(8):
            self.memory.add_message("s", "user", f"unrelated note {index}", token_estimate=2)
        self.memory.add_message("s", "assistant", "parser token explanation", token_estimate=5)
        bundle = self.memory.assemble_context(
            "s", "parser token", history_token_budget=5,
            count_tokens=lambda items: sum(len(item["content"].split()) for item in items),
        )
        self.assertEqual([item["content"] for item in bundle.selected_history], ["parser token explanation"])

    def test_summary_segment_preserves_sources_and_is_selected_for_related_question(self):
        source = self.memory.add_message("s", "user", "Explain parser architecture")
        segment = self.memory.save_summary_segment(
            "s", [source.id], "Parser architecture uses a registry", topics=["architecture"],
            entities=["registry"], token_count=6, version="summary-v1", idempotency_key="sum-1",
        )
        restored = ConversationMemory(self.db).select_summary_segments(
            "s", "parser registry", token_budget=6,
        )
        self.assertEqual(restored[0].id, segment.id)
        self.assertEqual(restored[0].source_message_ids, (source.id,))
        self.assertEqual(self.memory.list_messages("s")[0].content, "Explain parser architecture")

    def test_summary_rejects_cross_session_sources_and_omits_failed_segments(self):
        other = self.memory.add_message("other", "user", "parser details")
        with self.assertRaises(ValueError):
            self.memory.save_summary_segment("s", [other.id], "parser details", token_count=2, version="v1")
        source = self.memory.add_message("s", "user", "parser details")
        self.memory.save_summary_segment(
            "s", [source.id], "parser details", token_count=2, version="v1", status="failed",
        )
        self.assertEqual(self.memory.select_summary_segments("s", "parser", token_budget=10), ())

    def test_summary_job_is_idempotent_and_persisted(self):
        source = self.memory.add_message("s", "user", "Explain parser registry")
        calls = []

        def summarize(messages):
            calls.append(messages[0].id)
            return "Parser uses a registry"

        first = self.memory.queue_summary("s", [source.id], summarizer=summarize, version="v1")
        duplicate = self.memory.queue_summary("s", [source.id], summarizer=summarize, version="v1")
        self.assertIs(first, duplicate)
        segment = first.result(timeout=3)
        self.assertEqual(segment.status, "ready")
        self.assertEqual(calls, [source.id])
        self.assertEqual(self.memory.select_summary_segments("s", "parser registry", token_budget=20)[0].id, segment.id)

    def test_context_bundle_cache_is_versioned_and_invalidated_by_new_message(self):
        count_calls = []

        def counter(messages):
            count_calls.append(1)
            return len(messages)

        first = self.memory.assemble_context("s", "independent question", history_token_budget=20, count_tokens=counter)
        cached = self.memory.assemble_context("s", "independent question", history_token_budget=20, count_tokens=lambda _: 99)
        self.assertEqual(cached, first)
        self.memory.add_message("s", "user", "new independent message")
        fresh = self.memory.assemble_context("s", "independent question", history_token_budget=20, count_tokens=counter)
        self.assertNotEqual(fresh, first)
        self.assertGreaterEqual(len(count_calls), 2)

    def test_queued_summary_can_be_cancelled_before_worker_starts(self):
        source_one = self.memory.add_message("s", "user", "parser first")
        source_two = self.memory.add_message("s", "user", "parser second")
        started, release = threading.Event(), threading.Event()

        def blocking(_messages):
            started.set()
            release.wait(timeout=3)
            return "parser summary"

        first = self.memory.queue_summary("s", [source_one.id], summarizer=blocking, version="v1")
        self.assertTrue(started.wait(timeout=2))
        key = self.memory.summary_idempotency_key("s", [source_two.id], "v1")
        queued = self.memory.queue_summary("s", [source_two.id], summarizer=lambda _: "unused", version="v1")
        self.assertTrue(self.memory.cancel_summary(key))
        release.set()
        first.result(timeout=3)
        self.assertTrue(queued.cancelled())
        self.assertEqual(self.memory.select_summary_segments("s", "second", token_budget=20), ())

    def test_summary_trigger_excludes_latest_eight_messages(self):
        for index in range(9):
            self.memory.add_message("s", "user", f"parser note {index}", token_estimate=2)
        self.assertIsNone(self.memory.queue_summary_if_needed(
            "s", summarizer=lambda _: "summary", version="v1", trigger_tokens=3,
        ))
        job = self.memory.queue_summary_if_needed(
            "s", summarizer=lambda messages: f"summary of {messages[0].content}",
            version="v1", trigger_tokens=2,
        )
        self.assertIsNotNone(job)
        result = job.result(timeout=3)
        self.assertEqual(result.source_message_ids, (self.memory.list_messages("s", limit=9)[0].id,))


if __name__ == "__main__":
    unittest.main()
