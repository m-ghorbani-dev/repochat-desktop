import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app.core.config import AppConfig
from app.core.errors import IndexingError
from app.indexing import ActiveIndexCache, build_index
from app.indexing.cache import EmbeddingCache
from app.parsers import extract_snapshot
from app.repositories.ingest import ingest_directory
from app.retrieval import RetrievalService


class FakeEmbedder:
    dimension = 8
    query_prefix = "query: "
    passage_prefix = "passage: "

    def __init__(self, model_name="fake-e5-v1"):
        self.model_name = model_name
        self.calls = 0

    def to_spec(self):
        return {
            "kind": "fake-test",
            "model": self.model_name,
            "dimension": self.dimension,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }

    def _embed(self, text):
        vector = [0.0] * self.dimension
        for token in text.casefold().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            position = int.from_bytes(digest[:2], "little") % self.dimension
            vector[position] += 1.0 if digest[2] & 1 else -1.0
        if not any(vector):
            vector[0] = 1.0
        norm = math.sqrt(sum(item * item for item in vector))
        return [item / norm for item in vector]

    def embed_documents(self, texts):
        self.calls += len(texts)
        if any(text.startswith("passage: ") for text in texts):
            raise AssertionError("The caller must not add the E5 passage prefix")
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        if text.startswith("query: "):
            raise AssertionError("The caller must not add the E5 query prefix")
        return self._embed(text)


class IndexingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = AppConfig(data_dir=self.root / "data", memory_budget_bytes=512 * 1024 * 1024)
        self.source = self.root / "source"
        self.source.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def _prepare_snapshot(self):
        ingested = ingest_directory(self.source, self.config)
        extract_snapshot(ingested.snapshot_path, self.config)
        return ingested.snapshot_path

    def test_builds_persistent_index_and_registers_schema_v2_row(self):
        (self.source / "guide.py").write_text(
            "# سلام Python و جست‌وجو\ndef search_repository():\n    return 'class method'\n",
            encoding="utf-8",
        )
        snapshot = self._prepare_snapshot()
        embedder = FakeEmbedder()
        result = build_index(snapshot, self.config, embedder=embedder)
        self.assertGreater(result.chunk_count, 0)
        self.assertTrue((result.index_path / "dense.faiss").is_file())
        self.assertTrue((result.index_path / "vectors.f32").is_file())
        self.assertTrue((result.index_path / "chunks.jsonl").is_file())
        facts = json.loads((result.index_path / "repo_facts.json").read_text(encoding="utf-8"))
        self.assertEqual(facts["repository_id"], result.repository_id)
        self.assertEqual(facts["snapshot_hash"], result.snapshot_hash)
        self.assertEqual(facts["files_total"], 1)
        self.assertGreaterEqual(facts["symbols_total"], 1)
        self.assertTrue(facts["question_templates"])
        manifest = json.loads((result.index_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["dimension"], 8)
        self.assertTrue(manifest["model_fingerprint"])
        self.assertIn("artifact_sha256", manifest)
        import sqlite3
        with sqlite3.connect(self.config.database_path) as connection:
            row = connection.execute(
                "SELECT snapshot_hash, index_hash, chunk_count, status FROM repo_indexes"
            ).fetchone()
        self.assertEqual(row, (result.snapshot_hash, result.index_hash, result.chunk_count, "ready"))

    def test_build_index_forwards_device_without_losing_local_model_fingerprint(self):
        (self.source / "guide.py").write_text("def search(): return True\n", encoding="utf-8")
        snapshot = self._prepare_snapshot()
        model_path = self.root / "local-e5"
        model_path.mkdir()
        (model_path / "config.json").write_text("{}", encoding="utf-8")
        config = replace(self.config, embedding_model_path=model_path)

        with patch("app.indexing.builder._make_local_embedder", return_value=FakeEmbedder()) as factory:
            result = build_index(snapshot, config, embedding_device="cpu")

        factory.assert_called_once_with(config, device="cpu")
        manifest = json.loads((result.index_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["embedder"]["model"], "fake-e5-v1")
        self.assertTrue(manifest["model_fingerprint"])

    def test_duplicate_content_is_indexed_once_and_preserves_named_sources(self):
        contents = "def search_repository():\n    return 'vector search'\n"
        (self.source / "a.py").write_text(contents, encoding="utf-8")
        (self.source / "b.py").write_text(contents, encoding="utf-8")
        snapshot = self._prepare_snapshot()
        embedder = FakeEmbedder()
        result = build_index(snapshot, self.config, embedder=embedder, batch_size=32)
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(embedder.calls, 1)
        manifest = json.loads((result.index_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["chunk_alias_count"], 1)
        for config in (self.config, replace(self.config, memory_budget_bytes=1)):
            with self.subTest(memory_budget_bytes=config.memory_budget_bytes), ActiveIndexCache(config) as manager:
                active = manager.activate(result.index_path)
                dense = active.search_dense(embedder.embed_query("vector search"), k=5)
                lexical = active.search_lexical("vector search", k=5)
                self.assertEqual(len(dense), 1)
                self.assertEqual(len(lexical), 1)
                alias = active.fetch_chunks_for_span("b.py", 1, 2)
                self.assertEqual(alias[0]["metadata"]["path"], "b.py")
                self.assertEqual(alias[0]["text"], dense[0]["text"])
                self.assertNotEqual(alias[0]["chunk_id"], dense[0]["chunk_id"])
                pack = RetrievalService(active, embedder).retrieve(
                    "What does b.py say about vector search?", repo_hash=result.snapshot_hash,
                )
                self.assertEqual(pack.evidence[0].path, "b.py")
                self.assertIn("path_bm25", pack.evidence[0].score_metadata)

    def test_unchanged_chunk_reuses_embedding_in_new_snapshot(self):
        (self.source / "stable.md").write_text("متن ثابت برای reuse.\n", encoding="utf-8")
        first_snapshot = self._prepare_snapshot()
        first_embedder = FakeEmbedder()
        first = build_index(first_snapshot, self.config, embedder=first_embedder)
        first_count = first.chunk_count
        self.assertEqual(first_embedder.calls, first_count)

        (self.source / "added.md").write_text("متن جدید در snapshot بعدی.\n", encoding="utf-8")
        second_snapshot = self._prepare_snapshot()
        second_embedder = FakeEmbedder()
        second = build_index(second_snapshot, self.config, embedder=second_embedder)
        self.assertGreaterEqual(second.cache_hits, first_count)
        self.assertEqual(second_embedder.calls, second.chunk_count - first_count)
        self.assertNotEqual(first.index_hash, second.index_hash)

    def test_model_or_chunker_change_invalidates_index_and_cache_namespace(self):
        (self.source / "one.txt").write_text("one two three four five six seven eight nine ten.\n", encoding="utf-8")
        snapshot = self._prepare_snapshot()
        first = build_index(snapshot, self.config, embedder=FakeEmbedder())
        model_changed = build_index(snapshot, self.config, embedder=FakeEmbedder("fake-e5-v2"))
        from persian_rag.chunk import ChunkingConfig
        chunker_changed = build_index(
            snapshot, self.config, embedder=FakeEmbedder(),
            chunking=ChunkingConfig(strategy="fixed", chunk_size=20, overlap=2),
        )
        self.assertNotEqual(first.index_hash, model_changed.index_hash)
        self.assertNotEqual(first.index_hash, chunker_changed.index_hash)
        self.assertGreater(model_changed.newly_embedded, 0)
        self.assertGreater(chunker_changed.newly_embedded, 0)

    def test_faiss_and_low_memory_search_return_same_dense_and_lexical_hits(self):
        (self.source / "alpha.py").write_text("def greeting():\n    return 'سلام world'\n", encoding="utf-8")
        (self.source / "beta.md").write_text("سلام world from repository search\n", encoding="utf-8")
        snapshot = self._prepare_snapshot()
        embedder = FakeEmbedder()
        result = build_index(snapshot, self.config, embedder=embedder)
        query_vector = embedder.embed_query("سلام world")

        high_manager = ActiveIndexCache(self.config)
        high = high_manager.activate(result.index_path)
        self.assertEqual(high.mode, "faiss")
        self.assertEqual(high.repository_facts["snapshot_hash"], result.snapshot_hash)
        dense_high = high.search_dense(query_vector, k=2)
        lexical_high = high.search_lexical("سلام world", k=2)
        self.assertTrue(dense_high)
        self.assertTrue(lexical_high)
        self.assertTrue(high.lookup_paths("alpha"))
        self.assertTrue(high.lookup_symbols("greeting"))
        self.assertIn("source_char_start", dense_high[0]["metadata"])
        self.assertIn("source_sha256", dense_high[0]["metadata"])

        low_manager = ActiveIndexCache(replace(self.config, memory_budget_bytes=1))
        low = low_manager.activate(result.index_path)
        self.assertEqual(low.mode, "mmap")
        dense_low = low.search_dense(query_vector, k=2)
        lexical_low = low.search_lexical("سلام world", k=2)
        self.assertEqual([hit["chunk_id"] for hit in dense_high], [hit["chunk_id"] for hit in dense_low])
        self.assertEqual([hit["chunk_id"] for hit in lexical_high], [hit["chunk_id"] for hit in lexical_low])
        self.assertEqual([hit["score"] for hit in lexical_high], [hit["score"] for hit in lexical_low])
        high_manager.close()
        low_manager.close()

    def test_switching_active_repository_unloads_previous_index(self):
        (self.source / "one.txt").write_text("one repository", encoding="utf-8")
        first_snapshot = self._prepare_snapshot()
        first = build_index(first_snapshot, self.config, embedder=FakeEmbedder())
        (self.source / "two.txt").write_text("second repository", encoding="utf-8")
        second_snapshot = self._prepare_snapshot()
        second = build_index(second_snapshot, self.config, embedder=FakeEmbedder())
        manager = ActiveIndexCache(self.config)
        old = manager.activate(first.index_path)
        current = manager.activate(second.index_path)
        self.assertTrue(old._closed)
        self.assertIs(manager.active, current)
        with self.assertRaises(Exception):
            old.search_lexical("one")
        manager.unload()
        self.assertIsNone(manager.active)

    def test_empty_index_is_valid_and_searchable(self):
        snapshot = self._prepare_snapshot()
        result = build_index(snapshot, self.config, embedder=FakeEmbedder())
        self.assertEqual(result.chunk_count, 0)
        manager = ActiveIndexCache(self.config)
        active = manager.activate(result.index_path)
        self.assertEqual(active.search_lexical("query"), [])
        self.assertEqual(active.search_dense([1.0] + [0.0] * 7), [])
        manager.close()

    def test_embedding_cache_enforces_lru_size_cap(self):
        path = self.root / "cache.sqlite3"
        with EmbeddingCache(path, max_bytes=8) as cache:
            cache.put_many([("old", [1.0, 0.0])])
            cache.put_many([("new", [0.0, 1.0])])
            self.assertIsNone(cache.get("old", dimension=2))
            self.assertEqual(cache.get("new", dimension=2), [0.0, 1.0])

    def test_embedding_cache_discards_nonfinite_and_zero_vectors(self):
        path = self.root / "cache.sqlite3"
        with EmbeddingCache(path) as cache:
            cache.put_many([("invalid", [1.0, 0.0])])
            cache.connection.execute(
                "UPDATE embedding_vectors SET vector = ? WHERE cache_key = ?",
                (bytes.fromhex("0000807f00000000"), "invalid"),
            )
            cache.connection.commit()
            self.assertIsNone(cache.get("invalid", dimension=2))
            cache.put_many([("zero", [1.0, 0.0])])
            cache.connection.execute(
                "UPDATE embedding_vectors SET vector = ? WHERE cache_key = ?",
                (bytes.fromhex("0000000000000000"), "zero"),
            )
            cache.connection.commit()
            self.assertNotIn("zero", cache.get_many(["zero"], dimension=2))

    def test_invalid_activation_keeps_existing_index_loaded(self):
        (self.source / "one.txt").write_text("existing index", encoding="utf-8")
        snapshot = self._prepare_snapshot()
        result = build_index(snapshot, self.config, embedder=FakeEmbedder())
        manager = ActiveIndexCache(self.config)
        active = manager.activate(result.index_path)
        with self.assertRaises(IndexingError):
            manager.activate(self.root / "missing-index")
        self.assertIs(manager.active, active)
        self.assertFalse(active._closed)
        manager.close()

    def test_corrupt_artifact_is_rejected_and_rebuilt(self):
        (self.source / "one.txt").write_text("durable index", encoding="utf-8")
        snapshot = self._prepare_snapshot()
        embedder = FakeEmbedder()
        first = build_index(snapshot, self.config, embedder=embedder)
        vector_file = first.index_path / "vectors.f32"
        vector_file.write_bytes(vector_file.read_bytes() + b"x")
        manager = ActiveIndexCache(self.config)
        with self.assertRaises(IndexingError):
            manager.activate(first.index_path)
        second = build_index(snapshot, self.config, embedder=FakeEmbedder())
        self.assertEqual(first.index_hash, second.index_hash)
        self.assertFalse(second.reused)
        with ActiveIndexCache(self.config) as rebuilt_manager:
            self.assertTrue(rebuilt_manager.activate(second.index_path).chunk_count)


if __name__ == "__main__":
    unittest.main()
