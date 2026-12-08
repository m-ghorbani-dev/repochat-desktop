import json
import unittest
from pathlib import Path

from scripts.run_p09_calibration import calibrate
from scripts.calibrate_p09_validation_threshold import calibrate as calibrate_validation

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "p09_calibration"


class P09CalibrationDatasetTests(unittest.TestCase):
    def test_dataset_labels_reference_existing_fixture_spans(self):
        dataset = json.loads((FIXTURE_ROOT / "dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(dataset["dataset_version"], "repochat-p09-fixture-v1")
        cases = dataset["cases"]
        self.assertGreaterEqual(len(cases), 6)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertTrue(any(case["language"] == "fa-en" for case in cases))
        self.assertTrue(any(case["answerable"] for case in cases))
        self.assertTrue(any(not case["answerable"] for case in cases))
        for case in cases:
            for evidence in case["expected_evidence"]:
                source = FIXTURE_ROOT / "repo" / evidence["path"]
                self.assertTrue(source.is_file(), case["id"])
                lines = source.read_text(encoding="utf-8").splitlines()
                start, end = evidence["line_start"], evidence["line_end"]
                self.assertGreaterEqual(start, 1)
                self.assertGreaterEqual(end, start)
                self.assertLessEqual(end, len(lines))
                self.assertTrue("".join(lines[start - 1:end]).strip())
            if not case["answerable"]:
                self.assertEqual(case["expected_evidence"], [])

    def test_calibration_uses_fused_scores_and_prioritizes_zero_false_accepts(self):
        result = {
            "dataset_version": "fixture-v1", "embedding_model_id": "local-e5",
            "index_hash": "index-1", "retrieval_config": {"rrf_constant": 60},
            "cases": [
                {"answerable": True, "expected_evidence_found": True, "evidence": [{"score": 0.05}]},
                {"answerable": True, "expected_evidence_found": True, "evidence": [{"score": 0.04}]},
                {"answerable": False, "expected_evidence_found": None, "evidence": [{"score": 0.03}]},
                {"answerable": False, "expected_evidence_found": None, "evidence": []},
            ],
        }
        artifact = calibrate(result)
        self.assertAlmostEqual(artifact["threshold"], 0.035)
        self.assertEqual(artifact["counts"], {"tp": 2, "fp": 0, "tn": 2, "fn": 0, "cases": 4})
        self.assertEqual(artifact["scope"], "synthetic_fixture_only_provisional")

    def test_validation_threshold_requires_a_separated_semantic_score_gap(self):
        dataset = {
            "dataset_version": "assessment-v4",
            "source_archive_sha256": "archive",
            "expected_snapshot_hash": "snapshot",
            "cases": [
                {"id": "positive", "split": "p09_validation", "out_of_scope": False,
                 "expected_evidence": [{"path": "docs/a.md", "line_start": 1, "line_end": 3}]},
                {"id": "negative", "split": "p09_validation", "out_of_scope": True,
                 "expected_evidence": []},
            ],
        }
        rows = [
            {"case_id": "positive", "split": "p09_validation", "retrieval_route": "semantic",
             "retrieval_only": False, "retrieved_evidence": [
                 {"path": "docs/a.md", "line_start": 1, "line_end": 3, "score": 0.05,
                  "score_metadata": {"dense": 0.86}},
             ]},
            {"case_id": "negative", "split": "p09_validation", "retrieval_route": "semantic",
             "retrieval_only": False, "retrieved_evidence": [
                 {"path": "docs/b.md", "line_start": 1, "line_end": 2, "score": 0.03,
                  "score_metadata": {"dense": 0.82}},
             ]},
        ]
        metadata = {
            "split": "p09_validation", "dataset_version": "assessment-v4",
            "embedder_id": "local-e5",
            "retrieval_config": {"rrf_constant": 60, "candidate_limit": 20, "result_limit": 5},
        }
        artifact = calibrate_validation(dataset, rows, metadata)
        self.assertAlmostEqual(artifact["threshold"], 0.84)
        self.assertEqual(artifact["score_kind"], "dense_similarity")
        self.assertEqual(artifact["route_scope"], "semantic")

        rows[1]["retrieved_evidence"][0]["score_metadata"]["dense"] = 0.87
        with self.assertRaises(ValueError):
            calibrate_validation(dataset, rows, metadata)


if __name__ == "__main__":
    unittest.main()
