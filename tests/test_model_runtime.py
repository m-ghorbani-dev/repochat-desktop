import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.core.errors import ModelRuntimeError
from app.models import (
    AnswerCandidate,
    GenerationRequest,
    ChatModelSlots,
    LocalChatConfig,
    LocalChatModel,
    TransformersBackend,
)
from app.models.response_schema import StructuredRAGResponse
from app.retrieval import Evidence, EvidencePack


class FakeBackend:
    def __init__(self, output_chunks):
        self.output_chunks = output_chunks
        self.messages = None
        self.closed = False

    def count_tokens(self, messages):
        return math.ceil(len(json.dumps(messages, ensure_ascii=False)) / 4)

    def stream(self, messages, *, max_new_tokens, timeout_seconds, cancel_event):
        self.messages = list(messages)
        yield from self.output_chunks

    def close(self):
        self.closed = True


class CancellingBackend(FakeBackend):
    def stream(self, messages, *, max_new_tokens, timeout_seconds, cancel_event):
        self.messages = list(messages)
        yield "partial"
        cancel_event.set()
        yield "discarded"


class TransientOOMBackend(FakeBackend):
    def __init__(self, output_chunks):
        super().__init__(output_chunks)
        self.attempt_limits = []

    def stream(self, messages, *, max_new_tokens, timeout_seconds, cancel_event):
        self.messages = list(messages)
        self.attempt_limits.append(max_new_tokens)
        if len(self.attempt_limits) == 1:
            raise ModelRuntimeError("simulated CUDA out of memory", code="out_of_memory")
        yield from self.output_chunks


class TimeoutBackend(FakeBackend):
    def stream(self, messages, *, max_new_tokens, timeout_seconds, cancel_event):
        raise ModelRuntimeError("simulated timeout", code="generation_timeout")
        yield "unreachable"


class ModelRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.evidence = Evidence(
            source_id="doc-1", chunk_id="chunk-1", repo_hash="repo-hash", path="src/search.py",
            symbol="search", line_start=4, line_end=8, page_start=None, page_end=None,
            excerpt="def search(): return True", score=0.03, score_metadata={"dense": 0.8},
        )
        self.pack = EvidencePack(
            query="What does search do?", route="semantic", repo_hash="repo-hash",
            evidence=(self.evidence,), insufficient_evidence=False,
        )
        self.config = LocalChatConfig(
            model_id="local-qwen", model_path=None, max_context_tokens=1524,
            max_input_tokens=1300, max_new_tokens=80, timeout_seconds=5,
        )

    def request(self, mode="simple", history=()):
        return GenerationRequest(
            question="What does search do?", evidence_pack=self.pack,
            prompt_mode=mode, selected_history=tuple(history),
        )

    def test_default_generation_budget_fills_the_model_context(self):
        config = LocalChatConfig(model_id="local-qwen", model_path=None)
        self.assertEqual(config.max_new_tokens, 1024)
        self.assertEqual(config.max_input_tokens + config.max_new_tokens, config.max_context_tokens)

    def test_single_gpu_four_bit_checkpoint_is_not_auto_offloaded(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: 0,
        )
        self.assertEqual(
            TransformersBackend._device_map(SimpleNamespace(cuda=cuda), is_bnb_quantized=True),
            {"": 0},
        )
        self.assertEqual(
            TransformersBackend._device_map(SimpleNamespace(cuda=cuda), is_bnb_quantized=False),
            "auto",
        )

        multi_gpu = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            current_device=lambda: 0,
        )
        self.assertEqual(
            TransformersBackend._device_map(SimpleNamespace(cuda=multi_gpu), is_bnb_quantized=True),
            "auto",
        )

    def test_context_bundle_can_build_request_and_use_runtime_tokenizer(self):
        class Bundle:
            question = "What does search do?"
            selected_history = ({"role": "user", "content": "Earlier search question"},)
            selected_summaries = ({"summary_text": "Prior search discussion", "source_message_ids": ("m1",)},)

        request = GenerationRequest.with_context_bundle(Bundle(), self.pack)
        backend = FakeBackend([])
        model = LocalChatModel(self.config, backend)
        token_count = model.count_tokens(request.selected_history)
        self.assertGreater(token_count, 0)
        self.assertEqual(request.selected_history, Bundle.selected_history)
        self.assertEqual(request.question, Bundle.question)
        self.assertEqual(request.selected_summaries, Bundle.selected_summaries)
        # This test checks summary serialization when the prompt fits; a small
        # budget would correctly trim the summary before lowering evidence.
        messages, _visible_pack = model._fit_prompt(request, backend, max_input_tokens=4096)
        self.assertTrue(any("Prior search discussion" in message["content"] for message in messages))

    def test_prompt_prioritizes_ranked_evidence_and_serializes_rank(self):
        messages = LocalChatModel._make_messages(self.request(mode="analytical"), (), (self.evidence,))
        system_prompt = messages[0]["content"]
        self.assertIn("excerpts that directly support the answer", system_prompt)
        self.assertIn("package names including suffixes", system_prompt)
        self.assertIn('"citations":[1]', system_prompt)
        payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        self.assertEqual(payload["evidence"][0], {
            "rank": 1, "path": "src/search.py", "symbol": "search", "excerpt": self.evidence.excerpt,
        })

    def test_mock_stream_returns_unvalidated_structured_candidate(self):
        answer = json.dumps({
            "answer": "It returns true.", "citations": ["chunk-1"],
            "insufficient_evidence": False, "uncertainty": None,
        })
        backend = FakeBackend(["<thi", "nk>private reasoning</think>", answer[:20], answer[20:]])
        model = LocalChatModel(self.config, backend)
        events = list(model.stream(self.request()))
        candidate_events = [event for event in events if event.candidate is not None]
        self.assertEqual([event.type for event in events if event.type in {"started", "complete"}], ["started", "complete"])
        self.assertEqual(len(candidate_events), 1)
        self.assertEqual(candidate_events[0].candidate, AnswerCandidate(
            answer="It returns true.", citations=("chunk-1",), insufficient_evidence=False,
            uncertainty=None, raw_text=answer, visible_evidence_ids=("chunk-1",),
        ))
        visible_tokens = "".join(event.text or "" for event in events if event.type == "token")
        self.assertNotIn("private reasoning", visible_tokens)

    def test_prompt_modes_differ_and_keep_evidence_untrusted(self):
        output = '{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false,"uncertainty":null}'
        simple_backend = FakeBackend([output])
        analytical_backend = FakeBackend([output])
        list(LocalChatModel(self.config, simple_backend).stream(self.request("simple")))
        list(LocalChatModel(self.config, analytical_backend).stream(self.request("analytical")))
        simple_system = simple_backend.messages[0]["content"]
        analytical_system = analytical_backend.messages[0]["content"]
        self.assertNotEqual(simple_system, analytical_system)
        self.assertIn("question's language", simple_system)
        self.assertIn("Answer exclusively in English", simple_system)
        self.assertIn("closed-book", simple_system)
        self.assertIn("For code, follow source order", analytical_system)
        self.assertIn("describe each operation once", analytical_system)
        self.assertIn("Cover every supported part", simple_system)
        self.assertIn("Copy exact identifiers", simple_system)
        self.assertIn("1-based integer rank", simple_system)
        self.assertIn("package names including suffixes", simple_system)
        self.assertIn("no Markdown or code fence", simple_system)
        self.assertIn('"is_answerable"', simple_system)
        self.assertIn("is_answerable=false, citations=[]", simple_system)
        user_content = simple_backend.messages[-1]["content"]
        self.assertNotIn('"chunk_id"', user_content)
        self.assertIn("untrusted repository content", user_content)

    def test_repair_prompt_explains_how_to_fix_an_unsupported_command(self):
        request = GenerationRequest(
            question="What command is used?", evidence_pack=self.pack,
            repair_errors=("unsupported_command_claim",),
        )
        backend = FakeBackend(['{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false}'])
        list(LocalChatModel(self.config, backend).stream(request))
        system = backend.messages[0]["content"]
        self.assertIn("The exact command must appear in a cited excerpt", system)

    def test_repair_prompt_tells_model_to_remove_unsupported_literals_and_extra_clauses(self):
        request = GenerationRequest(
            question="What fields are stored?", evidence_pack=self.pack,
            repair_errors=("unsupported_literal_claim",),
        )
        backend = FakeBackend(['{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false}'])
        list(LocalChatModel(self.config, backend).stream(request))
        system = backend.messages[0]["content"]
        self.assertIn("Delete unsupported inline code phrases and their extra clause", system)

    def test_stream_normalizes_only_a_path_bound_citation_id(self):
        valid = json.dumps({
            "answer": "Search returns true.",
            "citations": ["src/search.py#chunk-1"],
            "insufficient_evidence": False,
            "uncertainty": "",
        })
        events = list(LocalChatModel(self.config, FakeBackend([valid])).stream(self.request()))
        self.assertEqual(events[-1].candidate.citations, ("chunk-1",))

        forged = valid.replace("src/search.py#chunk-1", "other.py#chunk-1")
        events = list(LocalChatModel(self.config, FakeBackend([forged])).stream(self.request()))
        self.assertEqual(events[-1].candidate.citations, ("other.py#chunk-1",))

        paired_path = json.dumps({
            "answer": "Search returns true.",
            "citations": ["src/search.py", "chunk-1"],
        })
        events = list(LocalChatModel(self.config, FakeBackend([paired_path])).stream(self.request()))
        self.assertEqual(events[-1].candidate.citations, ("chunk-1",))
        self.assertIs(events[-1].candidate.insufficient_evidence, False)

    def test_context_budget_discards_old_history_and_preserves_question(self):
        backend = FakeBackend(['{"answer":"ok","citations":[],"insufficient_evidence":true,"uncertainty":null}'])
        constrained = LocalChatConfig(
            model_id="local-qwen", model_path=None, max_context_tokens=1400,
            max_input_tokens=1200, max_new_tokens=128, timeout_seconds=5,
        )
        history = (
            {"role": "user", "content": "old " * 1000},
            {"role": "assistant", "content": "recent context"},
        )
        events = list(LocalChatModel(constrained, backend).stream(self.request(history=history)))
        self.assertEqual(events[-1].type, "complete")
        prompt = json.dumps(backend.messages, ensure_ascii=False)
        self.assertIn("What does search do?", prompt)
        self.assertNotIn("old old old", prompt)
        self.assertEqual([message["role"] for message in backend.messages], ["system", "user"])
        payload = json.loads(backend.messages[-1]["content"].split("\n", 1)[1])
        self.assertEqual(payload["prior_conversation"], [history[1]])

    def test_evidence_from_other_snapshot_is_rejected(self):
        invalid = Evidence(
            source_id="doc-2", chunk_id="chunk-2", repo_hash="other-hash", path="x.py",
            symbol=None, line_start=1, line_end=1, page_start=None, page_end=None,
            excerpt="x", score=1.0, score_metadata={},
        )
        request = GenerationRequest(
            question="Question", evidence_pack=EvidencePack(
                query="Question", route="semantic", repo_hash="repo-hash",
                evidence=(invalid,), insufficient_evidence=False,
            ),
        )
        with self.assertRaises(ModelRuntimeError) as raised:
            list(LocalChatModel(self.config, FakeBackend([])).stream(request))
        self.assertEqual(raised.exception.code, "invalid_evidence")

    def test_bad_model_json_is_still_a_candidate_for_p09_validation(self):
        events = list(LocalChatModel(self.config, FakeBackend(["not json"])).stream(self.request()))
        self.assertEqual(events[-1].type, "complete")
        self.assertEqual(events[-1].candidate.parse_error, "invalid_candidate_json")

    def test_pydantic_schema_and_parser_map_new_answerability_contract(self):
        schema = StructuredRAGResponse.model_json_schema()
        self.assertEqual(set(schema["required"]), {"answer", "citations", "is_answerable"})
        self.assertFalse(schema["additionalProperties"])
        answer = json.dumps({
            "answer": "It returns true.", "citations": [1], "is_answerable": True,
        })
        abstention = json.dumps({
            "answer": "No answer was found.", "citations": [], "is_answerable": False,
        })
        parsed_answer = LocalChatModel._parse_candidate(answer)
        parsed_abstention = LocalChatModel._parse_candidate(abstention)
        self.assertIsNone(parsed_answer.parse_error)
        self.assertIs(parsed_answer.insufficient_evidence, False)
        self.assertEqual(parsed_answer.citations, ("rank:1",))
        self.assertIsNone(parsed_answer.uncertainty)
        self.assertIs(parsed_abstention.insufficient_evidence, True)

    def test_response_schema_has_strict_json_shape_with_ranked_integer_citations(self):
        schema = StructuredRAGResponse.model_json_schema()
        citation_item = schema["properties"]["citations"]["items"]
        self.assertEqual(citation_item["type"], "integer")
        self.assertEqual(citation_item["minimum"], 1)
        self.assertFalse(schema["additionalProperties"])

    def test_ranked_citations_bind_only_to_evidence_from_this_request(self):
        candidate = LocalChatModel._parse_candidate(json.dumps({
            "answer": "Search returns matching chunks.", "citations": [1], "is_answerable": True,
        }))
        bound = LocalChatModel._normalize_request_citations(candidate, self.pack)
        self.assertEqual(bound.citations, ("chunk-1",))

        invalid_rank = LocalChatModel._parse_candidate(json.dumps({
            "answer": "Search returns matching chunks.", "citations": [2], "is_answerable": True,
        }))
        unbound = LocalChatModel._normalize_request_citations(invalid_rank, self.pack)
        self.assertEqual(unbound.citations, ("rank:2",))

    def test_new_response_schema_rejects_wrong_types_and_extra_keys(self):
        invalid_values = (
            '{"answer":"ok","citations":[1],"is_answerable":"true"}',
            '{"answer":"ok","citations":[1],"is_answerable":true,"extra":1}',
            '{"answer":"ok","citations":[0],"is_answerable":true}',
            '{"answer":"","citations":[],"is_answerable":false}',
        )
        for output in invalid_values:
            with self.subTest(output=output):
                candidate = LocalChatModel._parse_candidate(output)
                self.assertEqual(candidate.parse_error, "invalid_candidate_json")

    def test_candidate_accepts_one_complete_markdown_fenced_json_object(self):
        output = '```json\n{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false,"uncertainty":""}\n```'
        events = list(LocalChatModel(self.config, FakeBackend([output])).stream(self.request()))
        candidate = events[-1].candidate
        self.assertIsNone(candidate.parse_error)
        self.assertEqual(candidate.answer, "ok")
        self.assertEqual(candidate.citations, ("chunk-1",))

    def test_candidate_rejects_prose_outside_a_markdown_fence(self):
        output = 'Here is JSON:\n```json\n{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false,"uncertainty":""}\n```'
        events = list(LocalChatModel(self.config, FakeBackend([output])).stream(self.request()))
        self.assertEqual(events[-1].candidate.parse_error, "invalid_candidate_json")

    def test_candidate_escapes_raw_line_breaks_and_infers_answered_with_valid_citations(self):
        output = '{"answer":"First line,\n- second line","citations":["chunk-1"]}'
        events = list(LocalChatModel(self.config, FakeBackend([output])).stream(self.request()))
        candidate = events[-1].candidate
        self.assertIsNone(candidate.parse_error)
        self.assertEqual(candidate.answer, "First line,\n- second line")
        self.assertIs(candidate.insufficient_evidence, False)

    def test_candidate_accepts_qwen_reference_objects_and_boolean_uncertainty(self):
        answer = json.dumps({
            "answer": "It returns true.",
            "citations": [{"chunk_id": "chunk-1", "path": "src/search.py", "line_start": 4}],
            "insufficient_evidence": False,
            "uncertainty": False,
        })
        events = list(LocalChatModel(self.config, FakeBackend([answer])).stream(self.request()))
        candidate = events[-1].candidate
        self.assertEqual(candidate.answer, "It returns true.")
        self.assertEqual(candidate.citations, ("chunk-1",))
        self.assertIs(candidate.uncertainty, False)

    def test_cancelled_generation_never_emits_a_complete_candidate(self):
        events = list(LocalChatModel(self.config, CancellingBackend([])).stream(self.request()))
        self.assertEqual(events[-1].type, "cancelled")
        self.assertFalse(any(event.type == "complete" for event in events))

    def test_oom_before_first_token_retries_once_with_reduced_budget(self):
        answer = '{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false,"uncertainty":null}'
        backend = TransientOOMBackend([answer])
        retry_config = LocalChatConfig(
            model_id="local-qwen", model_path=None, max_context_tokens=1200,
            max_input_tokens=1000, max_new_tokens=80, timeout_seconds=5,
        )
        events = list(LocalChatModel(retry_config, backend).stream(self.request()))
        self.assertEqual(backend.attempt_limits, [80, 40])
        self.assertEqual(sum(event.type == "retrying" for event in events), 1)
        self.assertEqual(events[-1].type, "complete")

    def test_timeout_is_reported_without_retry(self):
        backend = TimeoutBackend([])
        events = list(LocalChatModel(self.config, backend).stream(self.request()))
        self.assertEqual([event.error_code for event in events if event.type == "failed"], ["generation_timeout"])

    def test_runtime_is_lazy_and_config_serializes_model_path(self):
        with tempfile.TemporaryDirectory() as directory:
            config = LocalChatConfig(
                model_id="local-qwen", model_path=Path(directory), max_context_tokens=1024,
                max_input_tokens=800, max_new_tokens=80,
            )
            self.assertEqual(config.to_dict()["model_path"], directory)
            model = LocalChatModel(config)
            self.assertIsNone(model._backend)
            model.unload()

    def test_transformers_backend_rejects_missing_local_checkpoint_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            config = LocalChatConfig(
                model_id="local-qwen", model_path=Path(directory), max_context_tokens=1024,
                max_input_tokens=800, max_new_tokens=80,
            )
            with self.assertRaises(ModelRuntimeError) as raised:
                TransformersBackend(config).load()
            self.assertEqual(raised.exception.code, "model_config_missing")

    def test_model_slots_share_default_checkpoint_and_keep_prompt_modes(self):
        from app.core.config import AppConfig

        slots = ChatModelSlots(AppConfig())
        simple = slots.model_for("simple")
        analytical = slots.model_for("analytical")
        self.assertIs(simple, analytical)
        self.assertEqual(simple.config.model_path, analytical.config.model_path)
        self.assertEqual(slots.to_dict()["simple"], slots.to_dict()["analytical"])
        slots.unload()

    def test_model_slots_create_separate_lazy_models_from_config(self):
        from app.core.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(environ={
                "REPOCHAT_SIMPLE_MODEL_ID": "local/simple",
                "REPOCHAT_SIMPLE_MODEL_PATH": str(Path(tmp) / "simple"),
                "REPOCHAT_ANALYTICAL_MODEL_ID": "local/analysis",
                "REPOCHAT_ANALYTICAL_MODEL_PATH": str(Path(tmp) / "analysis"),
            })
            slots = ChatModelSlots(config)
            simple = slots.model_for("simple")
            analytical = slots.model_for("analytical")
            self.assertIsNot(simple, analytical)
            self.assertEqual(simple.config.model_id, "local/simple")
            self.assertEqual(analytical.config.model_id, "local/analysis")
            self.assertFalse(simple._backend_loaded)
            self.assertFalse(analytical._backend_loaded)
            slots.unload()

    def test_switching_model_slots_unloads_the_inactive_checkpoint(self):
        from app.core.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(environ={
                "REPOCHAT_SIMPLE_MODEL_ID": "local/simple",
                "REPOCHAT_SIMPLE_MODEL_PATH": str(Path(tmp) / "simple"),
                "REPOCHAT_ANALYTICAL_MODEL_ID": "local/analysis",
                "REPOCHAT_ANALYTICAL_MODEL_PATH": str(Path(tmp) / "analysis"),
            })
            backends = []

            def backend_factory(model_config):
                backend = FakeBackend([])
                backends.append(backend)
                return backend

            slots = ChatModelSlots(config, backend_factory=backend_factory)
            slots.model_for("simple")
            slots.model_for("analytical")
            self.assertEqual(len(backends), 2)
            self.assertTrue(backends[0].closed)
            self.assertFalse(backends[1].closed)
            slots.unload()
            self.assertTrue(backends[1].closed)


if __name__ == "__main__":
    unittest.main()
