import hashlib
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from pathlib import Path

from app.models.chat import LocalChatConfig
from scripts.run_p12_assessment import (
    DEFAULT_ARCHIVE,
    DEFAULT_DATASET,
    _activate_existing_snapshot,
    _load_dataset,
    _limit_generation_budgets,
    _resolve_embedding_device,
    _resolve_answer_model,
    _retrieval_metrics,
)


class P12AssessmentDatasetTests(unittest.TestCase):
    def test_assessment_reuses_an_existing_pinned_index(self):
        snapshot_hash = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            snapshot = data_dir / "repositories" / "repo-1" / snapshot_hash
            snapshot.mkdir(parents=True)
            (snapshot / "manifest.json").write_text(
                '{"summary":{"accepted":3}}', encoding="utf-8",
            )

            class FakeRuntime:
                config = SimpleNamespace(data_dir=data_dir)

                def list_repositories(self):
                    return [{
                        "id": "repo-1", "snapshot_hash": snapshot_hash,
                        "index_hash": "index-1", "chunk_count": 17,
                        "artifact_path": "indexes/repo-1/index-1/index-v2",
                    }]

                def activate_repository(self, repository_id):
                    self.activated = repository_id
                    return object()

            runtime = FakeRuntime()
            result = _activate_existing_snapshot(runtime, snapshot_hash)

        self.assertEqual(runtime.activated, "repo-1")
        self.assertEqual(result["repository_id"], "repo-1")
        self.assertEqual(result["manifest_summary"], {"accepted": 3})
        self.assertEqual(result["chunk_count"], 17)
        self.assertTrue(result["index_reused"])

    def test_generation_budget_overrides_are_applied_to_lazy_slots(self):
        model = SimpleNamespace(config=LocalChatConfig(model_id="test", model_path=None))

        class FakeSlots:
            def model_for(self, slot):
                return model

        runtime = SimpleNamespace(model_slots=FakeSlots())
        _limit_generation_budgets(runtime, max_input_tokens=1536, max_new_tokens=192)
        limited = runtime.model_slots.model_for("analytical")
        self.assertEqual(limited.config.max_input_tokens, 1536)
        self.assertEqual(limited.config.max_new_tokens, 192)

    def test_embedding_device_choice_maps_auto_and_explicit_devices(self):
        self.assertIsNone(_resolve_embedding_device("auto"))
        self.assertEqual(_resolve_embedding_device("cpu"), "cpu")
        self.assertEqual(_resolve_embedding_device("cuda"), "cuda")
        with self.assertRaises(ValueError):
            _resolve_embedding_device("tpu")

    def test_model_selection_uses_checkpoint_metadata_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "Qwen3-8B-4bit"
            checkpoint.mkdir()
            (checkpoint / "MODEL_INFO.txt").write_text(
                "Model repository: unsloth/Qwen3-8B-unsloth-bnb-4bit\nRevision: abc123\n",
                encoding="utf-8",
            )
            path, model_id = _resolve_answer_model(checkpoint, None)
        self.assertEqual(path, checkpoint.resolve())
        self.assertEqual(model_id, "unsloth/Qwen3-8B-unsloth-bnb-4bit")

    def test_model_selection_allows_explicit_identity_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "local-checkpoint"
            checkpoint.mkdir()
            self.assertEqual(
                _resolve_answer_model(checkpoint, "custom/model-id"),
                (checkpoint.resolve(), "custom/model-id"),
            )
            self.assertEqual(
                _resolve_answer_model(checkpoint, None),
                (checkpoint.resolve(), "local-checkpoint"),
            )

    def test_gold_dataset_covers_each_required_category_in_both_splits(self):
        dataset = _load_dataset(DEFAULT_DATASET)
        self.assertEqual(dataset["dataset_version"], "persian-rag-0.5-assessment-v4")
        self.assertEqual(len(dataset["cases"]), 28)
        self.assertEqual(hashlib.sha256(DEFAULT_ARCHIVE.read_bytes()).hexdigest(), dataset["source_archive_sha256"])

        for split in ("p09_validation", "p12_heldout"):
            cases = [case for case in dataset["cases"] if case["split"] == split]
            self.assertEqual(len(cases), 14)
            self.assertEqual({case["category"] for case in cases}, {
                "simple", "medium", "complex", "cross_language", "code", "out_of_scope",
                "relevant_unanswerable",
            })

    def test_gold_evidence_paths_and_lines_exist_in_pinned_archive(self):
        dataset = _load_dataset(DEFAULT_DATASET)
        with zipfile.ZipFile(DEFAULT_ARCHIVE) as archive:
            for case in dataset["cases"]:
                self.assertIn(case["language"], {"fa", "en"}, case["id"])
                for reference in case["expected_evidence"]:
                    source = archive.read(reference["path"]).decode("utf-8").splitlines()
                    start = reference["line_start"]
                    end = reference["line_end"]
                    self.assertGreaterEqual(start, 1, case["id"])
                    self.assertGreaterEqual(end, start, case["id"])
                    self.assertLessEqual(end, len(source), case["id"])
                    self.assertTrue("".join(source[start - 1:end]).strip(), case["id"])
                if case["category"] == "out_of_scope":
                    self.assertTrue(case["out_of_scope"])
                    self.assertFalse(case["answerable"])
                    self.assertEqual(case["expected_evidence"], [])
                elif case["category"] == "relevant_unanswerable":
                    self.assertFalse(case["out_of_scope"])
                    self.assertFalse(case["answerable"])
                    self.assertTrue(case["expected_evidence"])

    def test_retrieval_metrics_require_path_and_line_overlap(self):
        evidence = [
            {"path": "docs/a.md", "line_start": 10, "line_end": 20},
            {"path": "src/b.py", "line_start": 40, "line_end": 45},
        ]
        expected = [
            {"path": "src/b.py", "line_start": 42, "line_end": 43},
            {"path": "docs/c.md", "line_start": 1, "line_end": 4},
        ]
        metrics = _retrieval_metrics(evidence, expected)
        self.assertEqual(metrics["matched_reference_count"], 1)
        self.assertEqual(metrics["recall_at_5"], 0.5)
        self.assertEqual(metrics["hit_at_1"], 0)
        self.assertEqual(metrics["hit_at_3"], 1)
        self.assertEqual(metrics["mrr_at_5"], 0.5)


if __name__ == "__main__":
    unittest.main()
