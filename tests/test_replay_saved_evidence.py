import unittest

from scripts.replay_saved_evidence import _matches_reference, _strict_schema_valid


class SavedEvidenceReplayTests(unittest.TestCase):
    def test_format_metric_requires_exact_schema_and_valid_json(self):
        valid = '{"answer":"ok","citations":[1],"is_answerable":true}'
        self.assertTrue(_strict_schema_valid(valid, None))
        self.assertFalse(_strict_schema_valid(
            '{"answer":"ok","citations":["chunk-1"],"insufficient_evidence":false}', None,
        ))
        self.assertFalse(_strict_schema_valid(
            '{"answer":"ok","citations":[],"is_answerable":"false"}', None,
        ))
        self.assertFalse(_strict_schema_valid(
            '{"answer":"ok","citations":[],"is_answerable":false,"extra":1}', None,
        ))
        self.assertFalse(_strict_schema_valid(
            '{"answer":"ok","citations":["chunk-1"],"is_answerable":true}', None,
        ))
        self.assertFalse(_strict_schema_valid("not json", None))
        self.assertFalse(_strict_schema_valid(valid, "invalid_candidate_json"))

    def test_expected_citation_reference_requires_matching_path_and_overlapping_lines(self):
        citation = {"path": "src/search.py", "line_start": 5, "line_end": 8}
        self.assertTrue(_matches_reference(citation, {
            "path": "src/search.py", "line_start": 8, "line_end": 10,
        }))
        self.assertFalse(_matches_reference(citation, {
            "path": "src/search.py", "line_start": 9, "line_end": 12,
        }))
        self.assertFalse(_matches_reference(citation, {
            "path": "src/other.py", "line_start": 5, "line_end": 8,
        }))


if __name__ == "__main__":
    unittest.main()
