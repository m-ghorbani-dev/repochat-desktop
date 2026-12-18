import unittest
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from app.models import AnswerCandidate, GenerationEvent, GenerationRequest
from app.retrieval import Evidence, EvidencePack
from app.safety import generate_validated, load_evidence_threshold, validate_candidate, validate_or_repair
from app.safety.validation import bind_inline_literal_citations, localized_validation_failure


class SafetyValidationTests(unittest.TestCase):
    def setUp(self):
        self.evidence = Evidence(
            source_id="src-1", chunk_id="chunk-1", repo_hash="snapshot-1",
            path="src/search.py", symbol="search", line_start=3, line_end=8,
            page_start=None, page_end=None, excerpt="def search(): ...", score=0.03,
            score_metadata={"bm25": 0.8},
        )
        self.pack = EvidencePack(
            query="What does search do?", route="semantic", repo_hash="snapshot-1",
            evidence=(self.evidence,), insufficient_evidence=False,
        )

    def candidate(self, **overrides):
        values = dict(
            answer="Search returns matching source chunks.", citations=("chunk-1",),
            insufficient_evidence=False, uncertainty=None, raw_text="ignored raw output",
        )
        values.update(overrides)
        return AnswerCandidate(**values)

    def test_valid_candidate_returns_only_trusted_provenance(self):
        result = validate_candidate(self.candidate(), self.pack)
        self.assertTrue(result.accepted)
        self.assertEqual(result.response.status, "answered")
        self.assertEqual(result.response.citations[0].path, "src/search.py")
        self.assertFalse(hasattr(result.response, "raw_text"))

    def test_rejects_forged_duplicate_or_missing_citations(self):
        for candidate in (
            self.candidate(citations=("forged",)),
            self.candidate(citations=("chunk-1", "chunk-1")),
            self.candidate(citations=()),
        ):
            self.assertFalse(validate_candidate(candidate, self.pack).accepted)
        malformed = validate_candidate(self.candidate(citations=(["not", "hashable"],)), self.pack)
        self.assertIn("invalid_citations_schema", malformed.errors)

    def test_rejects_foreign_snapshot_or_unsafe_evidence(self):
        foreign = EvidencePack(
            query=self.pack.query, route=self.pack.route, repo_hash="snapshot-2",
            evidence=(self.evidence,), insufficient_evidence=False,
        )
        self.assertIn("invalid_evidence_provenance", validate_candidate(self.candidate(), foreign).errors)
        unsafe = Evidence(
            source_id=self.evidence.source_id, chunk_id=self.evidence.chunk_id,
            repo_hash=self.evidence.repo_hash, path="../secret.txt", symbol=self.evidence.symbol,
            line_start=self.evidence.line_start, line_end=self.evidence.line_end,
            page_start=self.evidence.page_start, page_end=self.evidence.page_end,
            excerpt=self.evidence.excerpt, score=self.evidence.score,
            score_metadata=self.evidence.score_metadata,
        )
        bad_pack = EvidencePack(self.pack.query, self.pack.route, self.pack.repo_hash, (unsafe,), False)
        self.assertFalse(validate_candidate(self.candidate(), bad_pack).accepted)

    def test_rejects_malformed_candidate_and_accepts_clean_abstention(self):
        malformed = validate_candidate(self.candidate(parse_error="invalid_candidate_json"), self.pack)
        self.assertIn("invalid_candidate_schema", malformed.errors)
        abstention = AnswerCandidate(
            answer="Insufficient evidence.", citations=(), insufficient_evidence=True,
            uncertainty=None, raw_text="ignored",
        )
        result = validate_candidate(abstention, EvidencePack("q", "semantic", "hash", (), True))
        self.assertTrue(result.accepted)
        self.assertEqual(result.response.status, "abstained")

    def test_rejects_numeric_values_missing_from_the_cited_evidence(self):
        numeric_pack = EvidencePack(
            query="What p95 latency did the benchmark report?", route=self.pack.route,
            repo_hash=self.pack.repo_hash, evidence=self.pack.evidence, insufficient_evidence=False,
        )
        result = validate_candidate(
            self.candidate(answer="The p95 latency is 4.0 seconds."), numeric_pack
        )
        self.assertIn("unsupported_numeric_claim", result.errors)

        supported = EvidencePack(
            query=numeric_pack.query, route=self.pack.route, repo_hash=self.pack.repo_hash,
            evidence=(replace(self.evidence, excerpt="The p95 latency is 4.0 seconds."),),
            insufficient_evidence=False,
        )
        accepted = validate_candidate(self.candidate(answer="The p95 latency is 4 seconds."), supported)
        self.assertTrue(accepted.accepted)

        unrelated_number_pack = EvidencePack(
            query=numeric_pack.query, route=numeric_pack.route, repo_hash=numeric_pack.repo_hash,
            evidence=(replace(self.evidence, excerpt="There are 4 tokens in the sample."),),
            insufficient_evidence=False,
        )
        unit_mismatch = validate_candidate(
            self.candidate(answer="The p95 latency is 4 seconds."), unrelated_number_pack
        )
        self.assertIn("unsupported_numeric_claim", unit_mismatch.errors)

        steps = validate_candidate(
            self.candidate(answer="1. Retrieve the context. 2. Build the prompt."), self.pack
        )
        self.assertTrue(steps.accepted)

    def test_byte_setting_assignments_support_exact_values_with_units(self):
        pack = replace(
            self.pack, query="سقف حجم فایل و مخزن چند بایت است؟",
            evidence=(replace(self.evidence, excerpt="max_file_bytes = 20971520\nmax_repo_bytes = 2147483648"),),
        )
        for answer in ("سقف فایل ۲۰٬۹۷۱٬۵۲۰ بایت و مخزن ۲٬۱۴۷٬۴۸۳٬۶۴۸ بایت است.",
                       "The file limit is 20971520 bytes."):
            with self.subTest(answer=answer):
                self.assertTrue(validate_candidate(self.candidate(answer=answer), pack).accepted)
        for answer in ("سقف فایل 20971521 بایت است.", "The file limit is 20MB."):
            with self.subTest(answer=answer):
                result = validate_candidate(self.candidate(answer=answer), pack)
                self.assertIn("unsupported_numeric_claim", result.errors)

        answer = self.candidate(answer="The file limit is 20 bytes.")
        for excerpt in ("max_repo_files = 20", "max_file_bytes = 20 * 1024 * 1024"):
            with self.subTest(excerpt=excerpt):
                other_pack = replace(pack, evidence=(replace(self.evidence, excerpt=excerpt),))
                self.assertIn("unsupported_numeric_claim", validate_candidate(answer, other_pack).errors)

    def test_exact_command_must_appear_in_the_cited_excerpt(self):
        command_evidence = replace(self.evidence, excerpt="Run `mypy --strict` for strict type checking.")
        command_pack = EvidencePack(
            query="What exact command is listed for mypy?", route="exact",
            repo_hash=self.pack.repo_hash, evidence=(command_evidence,), insufficient_evidence=False,
        )
        wrong = validate_candidate(self.candidate(answer="mypy src"), command_pack)
        self.assertIn("unsupported_command_claim", wrong.errors)
        code = replace(command_evidence, excerpt="def main():\n    return app.exec()")
        wrong = validate_candidate(self.candidate(answer="return app.exec()"), replace(command_pack, evidence=(code,)))
        self.assertIn("unsupported_command_claim", wrong.errors)
        wrong = validate_candidate(
            self.candidate(answer="داشبورد با دستور `return app.exec()` اجرا می‌شود."),
            replace(command_pack, query="داشبورد با چه دستوری اجرا می‌شود؟", evidence=(code,)),
        )
        self.assertIn("unsupported_command_claim", wrong.errors)
        correct = validate_candidate(self.candidate(answer="mypy --strict"), command_pack)
        self.assertTrue(correct.accepted)
        rebound = validate_or_repair(
            self.candidate(answer="mypy --strict", citations=("wrong-chunk",)), command_pack
        )
        self.assertEqual(rebound.response.status, "answered")
        self.assertEqual(rebound.response.citations[0].chunk_id, command_evidence.chunk_id)

    def test_candidate_and_repair_cannot_bind_evidence_omitted_from_their_prompts(self):
        command = replace(self.evidence, chunk_id="command", excerpt="Run `python -m app.ui.repoc_dashboard`.")
        pack = replace(self.pack, query="What command launches the dashboard?", evidence=(self.evidence, command))
        candidate = replace(self.candidate(answer="python -m app.ui.repoc_dashboard"), visible_evidence_ids=("chunk-1",))
        rejected = validate_or_repair(candidate, pack, repair=lambda *_: candidate)
        self.assertEqual(rejected.response.status, "abstained")
        accepted = validate_or_repair(candidate, pack, repair=lambda *_: replace(candidate, visible_evidence_ids=("command",)))
        self.assertEqual([item.chunk_id for item in accepted.response.citations], ["command"])

    def test_question_literals_are_allowed_and_answered_symbols_bind_to_their_exact_span(self):
        tick = chr(96)
        symbol_evidence = replace(
            self.evidence, chunk_id="query-method", symbol="RAGPipeline.query",
            excerpt="contexts = self.retrieve(question, k=k, mode=mode)",
        )
        pack = EvidencePack(
            query=f"In {tick}RAGPipeline.query{tick}, what happens first in {tick}persian-rag-main/src/pipeline.py{tick}?",
            route="hybrid", repo_hash=self.pack.repo_hash,
            evidence=(self.evidence, symbol_evidence), insufficient_evidence=False,
        )
        candidate = self.candidate(
            answer=f"{tick}RAGPipeline.query{tick} first retrieves {tick}contexts{tick}.",
            citations=("chunk-1",),
        )
        bound = bind_inline_literal_citations(candidate, pack)
        self.assertEqual(bound.citations, ("chunk-1", "query-method"))
        self.assertTrue(validate_candidate(bound, pack).accepted)

        echoed_question_term = self.candidate(
            answer=f"{tick}not_in_source{tick} is the requested symbol.",
            citations=("chunk-1",),
        )
        question_term_pack = replace(
            self.pack, query=f"Explain the code identifier {tick}not_in_source{tick}."
        )
        self.assertTrue(validate_candidate(echoed_question_term, question_term_pack).accepted)

    def test_repaired_candidate_binds_exact_literal_citation_before_final_validation(self):
        tick = chr(96)
        second = replace(
            self.evidence,
            chunk_id="literal-source",
            excerpt=f"The result stores {tick}field_x{tick} in the report.",
        )
        pack = replace(self.pack, evidence=(self.evidence, second))
        invalid = self.candidate(
            answer="", citations=(), insufficient_evidence=None,
            parse_error="invalid_candidate_json",
        )
        repaired = self.candidate(
            answer=f"The report stores {tick}field_x{tick}.",
            citations=("chunk-1",),
        )
        outcome = validate_or_repair(
            invalid, pack, repair=lambda *_args: repaired,
        )
        self.assertEqual(outcome.response.status, "answered")
        self.assertEqual(
            {item.chunk_id for item in outcome.response.citations},
            {"chunk-1", "literal-source"},
        )

    def test_inline_code_literals_must_appear_in_the_cited_evidence(self):
        result = validate_candidate(self.candidate(answer="Call `build_prompt` next."), self.pack)
        self.assertIn("unsupported_literal_claim", result.errors)

        literal_evidence = replace(self.evidence, chunk_id="chunk-2", excerpt="`build_prompt` uses `Citation`.")
        pack = replace(self.pack, evidence=(self.evidence, literal_evidence))
        rebound = validate_or_repair(
            self.candidate(answer="Call `build_prompt` and use `Citation`."), pack
        )
        self.assertEqual(rebound.response.status, "answered")
        self.assertEqual([item.chunk_id for item in rebound.response.citations], ["chunk-1", "chunk-2"])

    def test_inline_file_basename_in_answer_matches_path_named_in_question(self):
        evidence = replace(
            self.evidence,
            path="persian-rag-main/pyproject.toml",
            excerpt='faiss = ["faiss-cpu>=1.8.0", "numpy>=1.26.0"]; pdf = ["pypdf>=4.0.0"]',
        )
        pack = EvidencePack(
            query="In `persian-rag-main/pyproject.toml`, which packages do faiss and pdf extras install?",
            route="hybrid", repo_hash=self.pack.repo_hash, evidence=(evidence,),
            insufficient_evidence=False,
        )
        valid = validate_candidate(self.candidate(
            answer="`pyproject.toml` lists `faiss-cpu>=1.8.0`, `numpy>=1.26.0`, and `pypdf>=4.0.0`.",
        ), pack)
        unrelated = validate_candidate(self.candidate(
            answer="`README.md` lists `faiss-cpu>=1.8.0`.",
        ), pack)
        self.assertTrue(valid.accepted)
        self.assertIn("unsupported_literal_claim", unrelated.errors)

    def test_rejects_an_answer_that_only_repeats_requested_item_names(self):
        evidence = replace(
            self.evidence,
            excerpt="faiss = ['faiss-cpu', 'numpy']; pdf = ['pypdf']",
        )
        pack = EvidencePack(
            query="Which packages do faiss and pdf extras install?", route="semantic",
            repo_hash=self.pack.repo_hash, evidence=(evidence,), insufficient_evidence=False,
        )
        nonresponsive = validate_candidate(self.candidate(answer="faiss and pdf"), pack)
        self.assertIn("nonresponsive_answer", nonresponsive.errors)
        responsive = validate_candidate(
            self.candidate(answer="faiss-cpu, numpy, and pypdf"), pack
        )
        self.assertTrue(responsive.accepted)

    def test_nonresponsive_check_normalizes_persian_zero_width_joiner(self):
        question = "p95 تأخیر تولید پاسخ در این پروژه چقدر اندازه‌گیری شده است؟"
        evidence = replace(self.evidence, excerpt="The benchmark reports retrieval latency only.")
        pack = EvidencePack(
            query=question, route="hybrid", repo_hash=self.pack.repo_hash,
            evidence=(evidence,), insufficient_evidence=False,
        )
        repeated_question = validate_candidate(
            self.candidate(answer="p95 تأخیر تولید پاسخ در این پروژه چقدر اندازهگیری شده است؟"), pack,
        )
        self.assertIn("nonresponsive_answer", repeated_question.errors)

    def test_abstention_text_is_localized_to_the_question_language(self):
        persian_pack = EvidencePack("هوای تهران چند درجه است؟", "semantic", "hash", (), True)
        english_pack = EvidencePack("What is the live weather?", "semantic", "hash", (), True)
        model_abstention = AnswerCandidate(
            "Cannot be determined", (), True, None, "ignored",
        )
        persian_result = validate_candidate(model_abstention, persian_pack)
        english_result = validate_candidate(model_abstention, english_pack)
        self.assertIn("شواهد کافی", persian_result.response.answer)
        self.assertIn("repository", english_result.response.answer)

    def test_repair_runs_once_and_failed_repair_abstains_without_raw_candidate(self):
        invalid = self.candidate(citations=("fake",))
        repair_calls = []

        def repair(candidate, errors, pack):
            repair_calls.append((candidate, errors, pack))
            return self.candidate()

        outcome = validate_or_repair(invalid, self.pack, repair=repair)
        self.assertEqual(outcome.response.status, "answered")
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(len(repair_calls), 1)
        failed = validate_or_repair(invalid, self.pack, repair=lambda *_: invalid)
        self.assertEqual(failed.response.status, "abstained")
        self.assertEqual(failed.response.answer, localized_validation_failure(self.pack.query))
        self.assertNotIn("شواهد کافی", failed.response.answer)
        self.assertFalse(hasattr(failed.response, "raw_text"))

    def test_evidence_gate_abstains_without_invoking_repair(self):
        empty = EvidencePack("q", "semantic", "snapshot", (), True)
        called = []
        outcome = validate_or_repair(self.candidate(), empty, repair=lambda *_: called.append(True))
        self.assertEqual(outcome.response.status, "abstained")
        self.assertEqual(called, [])

    def test_threshold_artifact_must_match_embedder_and_rrf_settings(self):
        artifact = {
            "threshold": 0.03, "score_kind": "reciprocal_rank_fusion_fused_score",
            "threshold_calibrated": True, "embedding_model_id": "local-e5",
            "retrieval_config": {"rrf_constant": 60, "candidate_limit": 20, "result_limit": 5},
            "calibration_version": "v1", "dataset_version": "fixture-v1", "scope": "provisional",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "threshold.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            threshold = load_evidence_threshold(
                path, embedding_model_id="local-e5", rrf_constant=60,
                candidate_limit=20, result_limit=5,
            )
            self.assertEqual(threshold.apply(self.pack_config()).evidence_threshold_version, "v1")
            with self.assertRaises(ValueError):
                load_evidence_threshold(
                    path, embedding_model_id="other-model", rrf_constant=60,
                    candidate_limit=20, result_limit=5,
                )

    def test_dense_validation_calibration_preserves_its_score_and_route_scope(self):
        artifact = {
            "threshold": 0.835, "score_kind": "dense_similarity", "route_scope": "semantic",
            "threshold_calibrated": True, "embedding_model_id": "local-e5",
            "retrieval_config": {"rrf_constant": 60, "candidate_limit": 20, "result_limit": 5},
            "calibration_version": "p09-v1", "dataset_version": "assessment-v4",
            "scope": "validation-only",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "threshold.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            threshold = load_evidence_threshold(
                path, embedding_model_id="local-e5", rrf_constant=60,
                candidate_limit=20, result_limit=5,
            )
        config = threshold.apply(self.pack_config())
        self.assertEqual(config.evidence_threshold_score_kind, "dense_similarity")
        self.assertEqual(config.evidence_threshold_scope, "semantic")

    def test_generation_handoff_consumes_raw_tokens_and_returns_only_validated_answer(self):
        request = GenerationRequest("What does search do?", self.pack)

        def fake_generate(_request):
            yield GenerationEvent(type="token", text="unvalidated internal text")
            yield GenerationEvent(type="complete", candidate=self.candidate())

        outcome = generate_validated(fake_generate, request)
        self.assertEqual(outcome.response.status, "answered")
        self.assertNotIn("unvalidated internal text", outcome.response.answer)

        failed = generate_validated(
            lambda _: iter([GenerationEvent(type="complete", candidate=self.candidate(citations=("fake",)))]),
            request,
        )
        self.assertEqual(failed.response.status, "abstained")

    def test_inline_literal_matching_a_cited_evidence_path_is_supported(self):
        evidence = replace(
            self.evidence, path="docs/submission/README.md",
            excerpt="مسیرهای پیش‌فرض با محل مدل‌ها منطبق‌اند.",
        )
        pack = replace(self.pack, evidence=(evidence,))
        named = validate_candidate(
            self.candidate(answer="مسیرها در `docs/submission/README.md` توضیح داده شده‌اند."), pack,
        )
        self.assertTrue(named.accepted)
        invented = validate_candidate(
            self.candidate(answer="مسیرها در `made_up.md` توضیح داده شده‌اند."), pack,
        )
        self.assertIn("unsupported_literal_claim", invented.errors)

    def test_bind_inline_literal_citation_matches_an_evidence_path(self):
        config_evidence = replace(
            self.evidence, chunk_id="config-chunk", path="app/core/config.py",
            excerpt='answer_model_path: Path | None = PROJECT_ROOT / "models" / "Qwen3-1.7B-4bit"',
        )
        pack = replace(self.pack, evidence=(self.evidence, config_evidence))
        candidate = self.candidate(answer="مسیر مدل در `app/core/config.py` تعیین می‌شود.")
        bound = bind_inline_literal_citations(candidate, pack)
        self.assertIn("config-chunk", bound.citations)
        self.assertTrue(validate_candidate(bound, pack).accepted)

    def test_echoing_a_prior_user_turn_is_rejected(self):
        prior = ("فایل config.example.toml چه تنظیماتی دارد و هر کدام چه معنایی دارند؟",)
        echoed = validate_candidate(
            self.candidate(answer="فایل config.example.toml چه تنظیماتی دارد و هر کدام چه معنایی دارند؟"),
            replace(self.pack, query="اگر حافظهٔ سیستم کم باشد (حالت mmap)، خواندن index چه تفاوتی دارد؟"),
            prior_user_messages=prior,
        )
        self.assertIn("echoes_prior_turn", echoed.errors)
        normal = validate_candidate(self.candidate(), self.pack, prior_user_messages=prior)
        self.assertTrue(normal.accepted)

    def test_repetition_loops_are_collapsed_before_validation(self):
        looped = "دستور فوق اجرا است. " * 6
        outcome = validate_or_repair(
            self.candidate(
                answer="Search returns matching chunks. " + looped,
                citations=("chunk-1",),
            ),
            self.pack,
        )
        self.assertEqual(outcome.response.status, "answered")
        self.assertEqual(outcome.response.answer.count("دستور فوق اجرا است."), 1)
        self.assertTrue(outcome.response.answer.startswith("Search returns matching chunks."))

    def test_collapse_repetitions_keeps_marker_varied_and_unique_sentences(self):
        from app.models.chat import collapse_repetitions
        text = (
            "الف) در حالت mmap انتقال از memmap انجام می شود.\n"
            "ب) در حالت mmap انتقال از memmap انجام می شود.\n"
            "ج) در حالت in-memory داده در حافظه برنامه است.\n"
            "د) در حالت mmap انتقال از memmap انجام می شود.\n"
        )
        collapsed = collapse_repetitions(text)
        self.assertEqual(collapsed.count("انتقال از memmap انجام می شود."), 1)
        self.assertIn("in-memory", collapsed)
        self.assertEqual(collapse_repetitions("First sentence. Second sentence."), "First sentence. Second sentence.")

    def test_question_echo_is_stripped_before_validation(self):
        from app.models.chat import strip_question_echo
        question = "اگر حافظهٔ سیستم کم باشد (حالت mmap)، خواندن index چه تفاوتی با حالت in-memory دارد؟"
        self.assertEqual(strip_question_echo(question, question), "")
        prefixed = question + "\n\nدر حالت mmap بردارها از دیسک خوانده می‌شوند."
        self.assertEqual(
            strip_question_echo(prefixed, question),
            "در حالت mmap بردارها از دیسک خوانده می‌شوند.",
        )
        # A truncation of the question (model dropped the first word) is still an echo.
        truncated = question.split("، ", 1)[1]
        self.assertEqual(strip_question_echo(truncated, question), "")
        # A genuine answer that only shares topic words is left untouched.
        genuine = "در حالت mmap بردارها با memmap از دیسک خوانده می‌شوند و RAM کمتری مصرف می‌شود."
        self.assertEqual(strip_question_echo(genuine, question), genuine)

    def test_question_echo_candidate_is_not_accepted_as_an_answer(self):
        question = "اگر حافظهٔ سیستم کم باشد (حالت mmap)، خواندن index چه تفاوتی با حالت in-memory دارد؟"
        pack = replace(self.pack, query=question)
        outcome = validate_or_repair(
            self.candidate(answer=question, citations=("chunk-1",)), pack,
        )
        self.assertEqual(outcome.response.status, "abstained")

    @staticmethod
    def pack_config():
        from app.retrieval import RetrievalConfig
        return RetrievalConfig()


if __name__ == "__main__":
    unittest.main()
