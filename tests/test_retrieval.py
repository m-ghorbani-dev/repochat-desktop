import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from app.core.config import AppConfig
from app.core.errors import RetrievalError
from app.indexing import ActiveIndexCache, build_index
from app.parsers import extract_snapshot
from app.repositories.ingest import ingest_directory
from app.retrieval import RetrievalConfig, RetrievalService, classify_query
from app.retrieval.service import _is_directory_listing_query


class FakeEmbedder:
    dimension = 16

    def _embed(self, text):
        vector = [0.0] * self.dimension
        for token in text.casefold().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            position = int.from_bytes(digest[:2], "little") % self.dimension
            vector[position] += 1.0 if digest[2] & 1 else -1.0
        if not any(vector):
            vector[0] = 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = AppConfig(data_dir=self.root / "data", memory_budget_bytes=128 * 1024 * 1024)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "search.py").write_text(
            "def search_repository(query):\n    return query\n\n"
            "def unrelated():\n    return 'other function'\n",
            encoding="utf-8",
        )
        (self.source / "guide.md").write_text(
            "# Repository search\n\nThe search repository function finds matching source chunks.\n\n"
            "The maximum file size is 1024 bytes.\n"
            "| search/ | Search implementation |\n| legacy/ | Removed implementation |\n",
            encoding="utf-8",
        )
        ingested = ingest_directory(self.source, self.config)
        extract_snapshot(ingested.snapshot_path, self.config)
        self.embedder = FakeEmbedder()
        built = build_index(ingested.snapshot_path, self.config, embedder=self.embedder)
        self.manager = ActiveIndexCache(self.config)
        self.index = self.manager.activate(built.index_path)
        self.service = RetrievalService(self.index, self.embedder)

    def tearDown(self):
        self.manager.close()
        self.temp.cleanup()

    def test_routes_persian_conceptual_query_to_semantic_search(self):
        self.assertEqual(classify_query("این مخزن چطور جست‌وجو می‌کند؟"), "semantic")
        result = self.service.retrieve("این مخزن چطور جست‌وجو می‌کند؟", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertEqual(result.route, "semantic")
        self.assertTrue(result.evidence)
        self.assertTrue(all(item.repo_hash == result.repo_hash for item in result.evidence))

    def test_routes_persian_question_naming_a_latin_technical_term_to_hybrid(self):
        self.assertEqual(
            classify_query("اگر حافظهٔ سیستم کم باشد (حالت mmap)، خواندن index چه تفاوتی دارد؟"),
            "hybrid",
        )
        self.assertEqual(classify_query("در حالت faiss چه اتفاقی می‌افتد؟"), "hybrid")
        self.assertEqual(classify_query("این مخزن چطور جست‌وجو می‌کند؟"), "semantic")

    def test_exact_symbol_lookup_returns_source_span_and_symbol(self):
        result = self.service.retrieve(
            "Where is search_repository defined?", repo_hash=self.index.manifest["snapshot_hash"]
        )
        self.assertEqual(result.route, "hybrid")
        symbol_evidence = [item for item in result.evidence if item.symbol == "search_repository"]
        self.assertTrue(symbol_evidence)
        self.assertEqual(symbol_evidence[0].path, "search.py")
        self.assertIsInstance(symbol_evidence[0].line_start, int)

    def test_exact_term_preserves_qualified_method_name(self):
        self.assertEqual(
            RetrievalService._exact_term("Explain `RAGPipeline.build_prompt`"),
            "RAGPipeline.build_prompt",
        )

    def test_substring_of_path_or_symbol_does_not_get_exact_symbol_rank(self):
        self.assertTrue(self.index.lookup_symbols("search_repo"))
        result = self.service.retrieve(
            "What does `search_repo` do?", repo_hash=self.index.manifest["snapshot_hash"]
        )
        self.assertTrue(result.evidence)
        self.assertTrue(all("symbol" not in item.score_metadata for item in result.evidence))

    def test_exact_path_lookup_returns_chunk_excerpt(self):
        result = self.service.retrieve("guide.md", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertEqual(result.route, "exact")
        self.assertTrue(any(item.path == "guide.md" for item in result.evidence))

    def test_path_and_symbol_query_keeps_lexical_content_signal(self):
        result = self.service.retrieve(
            "search.py search_repository", repo_hash=self.index.manifest["snapshot_hash"]
        )
        self.assertEqual(result.route, "hybrid")
        matching = [item for item in result.evidence if item.path == "search.py" and item.symbol == "search_repository"]
        self.assertTrue(matching)
        self.assertIn("bm25", matching[0].score_metadata)
        self.assertIn("symbol", matching[0].score_metadata)

    def test_explicit_path_with_repository_root_prefix_keeps_exact_symbol_match(self):
        result = self.service.retrieve(
            "source/search.py، search_repository", repo_hash=self.index.manifest["snapshot_hash"]
        )
        matching = [
            item for item in result.evidence
            if item.path == "search.py" and item.symbol == "search_repository"
        ]
        self.assertTrue(matching)
        self.assertIn("symbol", matching[0].score_metadata)
        self.assertEqual({item.path for item in result.evidence}, {"search.py"})

    def test_explicit_path_without_symbol_adds_path_scoped_lexical_signal(self):
        result = self.service.retrieve(
            "What does guide.md say about search?", repo_hash=self.index.manifest["snapshot_hash"]
        )
        self.assertTrue(any("path_bm25" in item.score_metadata for item in result.evidence))

    def test_mismatched_repository_hash_is_rejected(self):
        with self.assertRaises(RetrievalError):
            self.service.retrieve("search_repository", repo_hash="wrong-snapshot")

    def test_empty_query_is_rejected_and_no_hits_are_structured(self):
        with self.assertRaises(RetrievalError):
            self.service.retrieve("  ", repo_hash=self.index.manifest["snapshot_hash"])
        empty = RetrievalService(self.index, self.embedder).retrieve(
            "missing_source_file.md", repo_hash=self.index.manifest["snapshot_hash"]
        )
        self.assertTrue(empty.insufficient_evidence)
        self.assertEqual(empty.evidence, ())

    def test_evidence_count_and_excerpt_size_are_bounded(self):
        service = RetrievalService(
            self.index, self.embedder,
            config=RetrievalConfig(result_limit=1, candidate_limit=4, max_excerpt_chars=24),
        )
        result = service.retrieve("search repository", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertLessEqual(len(result.evidence), 1)
        self.assertLessEqual(len(result.evidence[0].excerpt), 24)

    def test_calibrated_evidence_threshold_marks_low_scores_insufficient(self):
        service = RetrievalService(
            self.index, self.embedder,
            config=RetrievalConfig(evidence_threshold=1.0, evidence_threshold_version="fixture-v1"),
        )
        result = service.retrieve("search repository", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertEqual(result.evidence, ())
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.evidence_threshold_version, "fixture-v1")

    def test_semantic_dense_threshold_gates_a_weak_pack_without_dropping_lower_ranked_chunks(self):
        normal = self.service.retrieve(
            "این مخزن چطور جست‌وجو می‌کند؟", repo_hash=self.index.manifest["snapshot_hash"]
        )
        gated = RetrievalService(
            self.index, self.embedder,
            config=RetrievalConfig(
                evidence_threshold=0.0,
                evidence_threshold_version="fixture-v2",
                evidence_threshold_score_kind="dense_similarity",
                evidence_threshold_scope="semantic",
            ),
        ).retrieve("این مخزن چطور جست‌وجو می‌کند؟", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertEqual(len(gated.evidence), len(normal.evidence))

        rejected = RetrievalService(
            self.index, self.embedder,
            config=RetrievalConfig(
                evidence_threshold=1.0,
                evidence_threshold_version="fixture-v2",
                evidence_threshold_score_kind="dense_similarity",
                evidence_threshold_scope="semantic",
            ),
        ).retrieve("این مخزن چطور جست‌وجو می‌کند؟", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertEqual(rejected.evidence, ())
        self.assertTrue(rejected.insufficient_evidence)

        exact = RetrievalService(
            self.index, self.embedder,
            config=RetrievalConfig(
                evidence_threshold=1.0,
                evidence_threshold_version="fixture-v2",
                evidence_threshold_score_kind="dense_similarity",
                evidence_threshold_scope="semantic",
            ),
        ).retrieve("guide.md", repo_hash=self.index.manifest["snapshot_hash"])
        self.assertTrue(exact.evidence)

    def test_active_index_fetches_only_requested_chunk_ids(self):
        hits = self.index.search_lexical("search repository", k=3)
        requested = [hits[-1]["chunk_id"], hits[0]["chunk_id"], hits[0]["chunk_id"]]
        fetched = self.index.fetch_chunks(requested)
        self.assertEqual([item["chunk_id"] for item in fetched], list(dict.fromkeys(requested)))

    def test_active_index_fetches_chunks_overlapping_symbol_span(self):
        hits = self.index.fetch_chunks_for_span("search.py", 1, 2)
        self.assertTrue(hits)
        self.assertTrue(all(item["metadata"]["path"] == "search.py" for item in hits))

    def test_directory_listing_uses_snapshot_layout_evidence(self):
        service = RetrievalService(
            self.index,
            self.embedder,
            repository_directories=(".github", "docs", "src"),
            repository_manifest_path="data/repositories/repository/manifest.json",
        )
        pack = service.retrieve(
            "اسم فولدرهایی که در اینجا قرار دارند را بگو",
            repo_hash=self.index.manifest["snapshot_hash"],
        )
        self.assertEqual(len(pack.evidence), 1)
        self.assertIn(".github, docs, src", pack.evidence[0].excerpt)
        self.assertEqual(pack.evidence[0].path, "data/repositories/repository/manifest.json")
        self.assertTrue(_is_directory_listing_query("Which folders are at the repository root?"))
        self.assertFalse(_is_directory_listing_query("What does the src folder contain?"))

    def test_directory_roles_get_documentation_alongside_the_snapshot_listing(self):
        service = RetrievalService(self.index, None, repository_directories=("search",))
        pack = service.retrieve(
            "پوشه‌های ریشه کدام‌اند و هرکدام چه نقشی دارند؟",
            repo_hash=self.index.manifest["snapshot_hash"],
        )
        self.assertEqual([item.path for item in pack.evidence], ["repository-structure", "guide.md"])
        self.assertIn("Search implementation", pack.evidence[1].excerpt)
        self.assertNotIn("legacy", pack.evidence[1].excerpt)

    def test_persian_technical_question_adds_a_separate_english_lexical_signal(self):
        pack = self.service.retrieve(
            "حداکثر اندازهٔ فایل چقدر است؟",
            repo_hash=self.index.manifest["snapshot_hash"],
        )
        self.assertEqual(pack.route, "semantic")
        self.assertTrue(any(
            item.path == "guide.md" and "code_bm25" in item.score_metadata and "1024 bytes" in item.excerpt
            for item in pack.evidence
        ))


if __name__ == "__main__":
    unittest.main()
