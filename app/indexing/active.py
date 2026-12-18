"""One-active-repository index loader with a memory-mapped fallback."""

from __future__ import annotations

import heapq
import json
import math
import sqlite3
import threading
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Iterable

from app.core.config import AppConfig
from app.core.errors import IndexingError
from app.indexing.builder import CHUNK_ALIASES, _iter_jsonl


class IndexArtifactError(IndexingError):
    """A registered index cannot be used because its artifacts are invalid."""


class ActiveIndex:
    """Read-only dense, lexical, symbol, and path search over one index."""

    def __init__(self, path: Path, manifest: dict[str, Any], *, mode: str) -> None:
        self.path = path
        self.manifest = manifest
        self.mode = mode
        self.repository_id = str(manifest["repository_id"])
        self.index_hash = str(manifest["index_hash"])
        self.chunk_count = int(manifest["chunk_count"])
        self.dimension = int(manifest["dimension"])
        self._closed = False
        self._chunks: list[dict[str, Any]] | None = None
        self._chunk_by_id: dict[str, dict[str, Any]] | None = None
        self._aliases: list[dict[str, Any]] | None = None
        self._bm25: Any | None = None
        self._symbols: list[dict[str, Any]] | None = None
        self._faiss: Any | None = None
        self._vectors: Any | None = None
        self._lexical_stats: dict[str, Any] = json.loads((path / "lexical_stats.json").read_text(encoding="utf-8"))
        self.repository_facts: dict[str, Any] = json.loads((path / "repo_facts.json").read_text(encoding="utf-8"))
        if not isinstance(self.repository_facts, dict):
            raise IndexingError("Repository facts artifact is invalid")
        if mode == "faiss":
            self._load_resident()
        else:
            import numpy as np

            vector_file = path / "vectors.f32"
            expected_size = self.chunk_count * self.dimension * 4
            if vector_file.stat().st_size != expected_size:
                raise IndexingError("Memory-mapped vector file has the wrong size")
            if self.chunk_count:
                self._vectors = np.memmap(
                    vector_file, dtype="<f4", mode="r", shape=(self.chunk_count, self.dimension)
                )

    def _ensure_open(self) -> None:
        if self._closed:
            raise IndexingError("Active repository index has been unloaded")

    def _load_resident(self) -> None:
        try:
            import faiss
            from persian_rag.bm25 import BM25Index

            self._faiss = faiss.read_index(str(self.path / "dense.faiss"))
            if self._faiss.d != self.dimension or self._faiss.ntotal != self.chunk_count:
                raise IndexingError("FAISS index metadata does not match the manifest")
            self._chunks = list(_iter_jsonl(self.path / "chunks.jsonl"))
            if len(self._chunks) != self.chunk_count:
                raise IndexingError("Chunk metadata count does not match the manifest")
            self._chunk_by_id = {str(row["chunk_id"]): row for row in self._chunks}
            if len(self._chunk_by_id) != len(self._chunks):
                raise IndexingError("Chunk IDs are duplicated")
            lexical_rows = list(_iter_jsonl(self.path / "lexical.jsonl"))
            if len(lexical_rows) != self.chunk_count:
                raise IndexingError("Lexical metadata count does not match the manifest")
            self._bm25 = BM25Index()
            self._bm25.add(
                [str(row["chunk_id"]) for row in lexical_rows],
                [list(row.get("tokens", [])) for row in lexical_rows],
            )
            self._symbols = list(_iter_jsonl(self.path / "symbols.jsonl"))
            self._aliases = list(self._iter_aliases())
        except IndexingError:
            raise
        except Exception as exc:
            raise IndexingError("Could not load the active repository index") from exc

    def _iter_aliases(self) -> Iterable[dict[str, Any]]:
        if self._aliases is not None:
            return self._aliases
        if self.manifest.get("content_deduplication") == "exact-v1":
            return _iter_jsonl(self.path / CHUNK_ALIASES)
        return ()

    def _fetch_canonical_chunks(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        wanted = set(ids)
        if not wanted:
            return {}
        if self._chunk_by_id is not None:
            return {key: self._chunk_by_id[key] for key in wanted if key in self._chunk_by_id}
        found: dict[str, dict[str, Any]] = {}
        for row in _iter_jsonl(self.path / "chunks.jsonl"):
            chunk_id = str(row.get("chunk_id", ""))
            if chunk_id in wanted:
                found[chunk_id] = row
                if len(found) == len(wanted):
                    break
        return found

    def fetch_chunks(self, ids: Iterable[str]) -> list[dict[str, Any]]:
        """Return indexed chunk hits for known IDs, preserving index order."""
        self._ensure_open()
        requested = list(dict.fromkeys(str(chunk_id) for chunk_id in ids))
        records = self._fetch_canonical_chunks(requested)
        missing = set(requested).difference(records)
        if missing:
            aliases = [row for row in self._iter_aliases() if row["chunk_id"] in missing]
            canonical = self._fetch_canonical_chunks(row["canonical_chunk_id"] for row in aliases)
            for row in aliases:
                records[row["chunk_id"]] = {**row, "text": canonical[row["canonical_chunk_id"]]["text"]}
        return [
            self._hit(chunk_id, 0.0, records[chunk_id])
            for chunk_id in requested
            if chunk_id in records
        ]

    def prefer_path_aliases(
        self, hits: list[dict[str, Any]], matches_path: Callable[[str], bool],
    ) -> list[dict[str, Any]]:
        """Use the requested file's provenance for a hit indexed under a duplicate."""
        self._ensure_open()
        candidates = {hit["chunk_id"] for hit in hits if not matches_path(hit["metadata"]["path"])}
        if not candidates:
            return hits
        aliases = {}
        for row in self._iter_aliases():
            canonical_id = row["canonical_chunk_id"]
            if canonical_id in candidates and matches_path(row["metadata"]["path"]):
                aliases.setdefault(canonical_id, row)
        return [
            self._hit(alias["chunk_id"], hit["score"], {**alias, "text": hit["text"]})
            if (alias := aliases.get(hit["chunk_id"])) else hit
            for hit in hits
        ]

    def fetch_chunks_for_span(self, path: str, line_start: int, line_end: int) -> list[dict[str, Any]]:
        """Return chunks in one source path that overlap an exact symbol span."""
        self._ensure_open()
        if not path or not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (line_start, line_end)
        ) or line_start < 1 or line_end < line_start:
            return []
        rows = self._chunks if self._chunks is not None else _iter_jsonl(self.path / "chunks.jsonl")
        hits: list[dict[str, Any]] = []
        alias_ids = []
        for row in chain(rows, self._iter_aliases()):
            metadata = row.get("metadata", {})
            if str(metadata.get("path", "")) != path:
                continue
            chunk_start = metadata.get("line_start")
            chunk_end = metadata.get("line_end")
            if not isinstance(chunk_start, int) or not isinstance(chunk_end, int):
                continue
            if chunk_start <= line_end and line_start <= chunk_end:
                if "canonical_chunk_id" in row:
                    alias_ids.append(row["chunk_id"])
                else:
                    hits.append(self._hit(str(row.get("chunk_id", "")), 0.0, row))
        if alias_ids:
            hits.extend(self.fetch_chunks(alias_ids))
            hits.sort(key=lambda hit: hit["metadata"]["chunk_index"])
        return hits

    @staticmethod
    def _hit(chunk_id: str, score: float, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "chunk_id": chunk_id,
            "score": float(score),
            "text": row.get("text", ""),
            "metadata": dict(row.get("metadata", {})),
        }

    def search_dense(self, query_vector: Iterable[float], *, k: int = 5) -> list[dict[str, Any]]:
        self._ensure_open()
        if k < 1:
            raise ValueError("k must be >= 1")
        import numpy as np

        query = np.asarray(list(query_vector), dtype="float32")
        if query.shape != (self.dimension,) or not np.isfinite(query).all():
            raise ValueError("query vector has invalid dimension or values")
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            raise ValueError("query vector must not be zero")
        query /= norm
        if not self.chunk_count:
            return []
        if self.mode == "faiss":
            scores, positions = self._faiss.search(query.reshape(1, -1), min(k, self.chunk_count))
            ranked = [
                (int(position), float(score))
                for position, score in zip(positions[0], scores[0], strict=True)
                if int(position) >= 0
            ]
            rows = [self._chunks[position] for position, _score in ranked]
            return [self._hit(str(row["chunk_id"]), score, row) for row, (_position, score) in zip(rows, ranked, strict=True)]

        best: list[tuple[float, int]] = []
        block_size = 4096
        for start in range(0, self.chunk_count, block_size):
            stop = min(start + block_size, self.chunk_count)
            scores = np.asarray(self._vectors[start:stop]) @ query
            local_count = min(k, len(scores))
            if local_count < len(scores):
                positions = np.argpartition(scores, -local_count)[-local_count:]
            else:
                positions = np.arange(len(scores))
            for local in positions:
                item = (float(scores[int(local)]), start + int(local))
                if len(best) < k:
                    heapq.heappush(best, item)
                elif item > best[0]:
                    heapq.heapreplace(best, item)
        ranked = sorted(best, key=lambda item: (-item[0], item[1]))
        records = self._records_at([position for _score, position in ranked])
        return [
            self._hit(str(records[position]["chunk_id"]), score, records[position])
            for score, position in ranked if position in records
        ]

    def _records_at(self, positions: list[int]) -> dict[int, dict[str, Any]]:
        wanted = set(positions)
        records: dict[int, dict[str, Any]] = {}
        for position, row in enumerate(_iter_jsonl(self.path / "chunks.jsonl")):
            if position in wanted:
                records[position] = row
                if len(records) == len(wanted):
                    break
        return records

    def search_lexical(self, query: str, *, k: int = 5) -> list[dict[str, Any]]:
        self._ensure_open()
        if k < 1:
            raise ValueError("k must be >= 1")
        from persian_rag.normalize import NormalizeConfig
        from persian_rag.tokenize import tokenize

        query_tokens = tokenize(query, normalize_text=True, config=NormalizeConfig())
        if not query_tokens or not self.chunk_count:
            return []
        if self.mode == "faiss":
            ranked = self._bm25.search(query_tokens, k)
            records = self._fetch_canonical_chunks(chunk_id for chunk_id, _score in ranked)
            return [self._hit(chunk_id, score, records[chunk_id]) for chunk_id, score in ranked if chunk_id in records]

        stats = self._lexical_stats
        total = int(stats.get("documents", 0))
        average = float(stats.get("average_length", 0.0)) or 1.0
        unique_query = list(dict.fromkeys(query_tokens))
        placeholders = ",".join("?" for _ in unique_query)
        with sqlite3.connect(f"file:{self.path / 'lexical_df.sqlite3'}?mode=ro", uri=True) as connection:
            df = dict(connection.execute(
                f"SELECT term, document_frequency FROM term_frequency WHERE term IN ({placeholders})",
                tuple(unique_query),
            ).fetchall()) if placeholders else {}
        best: list[tuple[float, tuple[int, ...], str]] = []
        for row in _iter_jsonl(self.path / "lexical.jsonl"):
            tokens = row.get("tokens", [])
            frequencies = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for token in unique_query:
                document_frequency = int(df.get(token, 0))
                frequency = frequencies.get(token, 0)
                if not frequency or not document_frequency:
                    continue
                idf = math.log(1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
                length_norm = 1.0 - 0.75 + 0.75 * length / average
                score += idf * (frequency * (1.5 + 1.0)) / (frequency + 1.5 * length_norm)
            chunk_id = str(row.get("chunk_id", ""))
            if score > 0.0:
                # Reverse the identifier's sort key so ties retain lexically smaller IDs,
                # matching BM25Index's deterministic ordering without storing all hits.
                reverse_id = tuple(-ord(char) for char in chunk_id)
                candidate = (score, reverse_id, chunk_id)
                if len(best) < k:
                    heapq.heappush(best, candidate)
                elif candidate > best[0]:
                    heapq.heapreplace(best, candidate)
        ranked = sorted(best, key=lambda item: (-item[0], item[2]))
        records = self._fetch_canonical_chunks(chunk_id for _score, _reverse, chunk_id in ranked)
        return [self._hit(chunk_id, score, records[chunk_id]) for score, _reverse, chunk_id in ranked if chunk_id in records]

    def lookup_symbols(self, query: str, *, limit: int = 20, exact: bool = False) -> list[dict[str, Any]]:
        self._ensure_open()
        if limit < 1:
            raise ValueError("limit must be >= 1")
        needle = query.casefold().strip()
        if not needle:
            return []
        rows = self._symbols if self._symbols is not None else _iter_jsonl(self.path / "symbols.jsonl")
        fields = ("name", "qualified_name") if exact else ("name", "qualified_name", "signature", "path")
        matches = []
        for row in rows:
            values = [str(row.get(key, "")).casefold() for key in fields]
            matched = needle in values if exact else needle in " ".join(values)
            if matched:
                matches.append(row)
                if len(matches) >= limit:
                    break
        return matches

    def lookup_paths(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        self._ensure_open()
        if limit < 1:
            raise ValueError("limit must be >= 1")
        needle = query.casefold().strip()
        if not needle:
            return []
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        rows = self._chunks if self._chunks is not None else _iter_jsonl(self.path / "chunks.jsonl")
        for row in chain(rows, self._iter_aliases()):
            metadata = row.get("metadata", {})
            path = str(metadata.get("path", ""))
            if needle in path.casefold() and path not in seen:
                seen.add(path)
                result.append({"path": path, "chunk_id": row["chunk_id"], "metadata": metadata})
                if len(result) >= limit:
                    break
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._vectors is not None:
            try:
                self._vectors._mmap.close()
            except (AttributeError, BufferError):
                pass
        self._vectors = None
        self._faiss = None
        self._bm25 = None
        self._chunks = None
        self._chunk_by_id = None
        self._aliases = None
        self._symbols = None


class ActiveIndexCache:
    """Switches a single local user's active repository index under a lock."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._active: ActiveIndex | None = None

    @property
    def active(self) -> ActiveIndex | None:
        return self._active

    def inspect(
        self, index_path: str | Path, *, checksums: bool = False,
        expected_identity: tuple[str, str, str] | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        requested_path = Path(index_path).expanduser()
        try:
            path = requested_path.resolve(strict=True)
            index_root = (self.config.data_dir / "indexes").resolve()
            if not path.is_relative_to(index_root) or requested_path.is_symlink():
                raise ValueError("Index path is outside the managed data directory")
            manifest_path = path / "manifest.json"
            if manifest_path.is_symlink():
                raise ValueError("Index manifest cannot be a symbolic link")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            identity = (manifest["repository_id"], manifest["snapshot_hash"], manifest["index_hash"])
            if expected_identity is not None and identity != expected_identity:
                raise ValueError("Index manifest does not match its registration")
            if int(manifest["dimension"]) < 1 or int(manifest["chunk_count"]) < 0:
                raise ValueError("Index dimensions or chunk count are invalid")
            if int(manifest["active_memory_estimate_bytes"]) < 0:
                raise ValueError("Index memory estimate is invalid")
            _verify_artifacts(path, manifest, checksums=checksums)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise IndexArtifactError("Index manifest or artifacts are invalid") from exc
        return path, manifest

    @staticmethod
    def _mode(manifest: dict[str, Any], config: AppConfig) -> str:
        return "faiss" if int(manifest["active_memory_estimate_bytes"]) <= config.memory_budget_bytes else "mmap"

    @staticmethod
    def _open(path: Path, manifest: dict[str, Any], mode: str) -> ActiveIndex:
        try:
            return ActiveIndex(path, manifest, mode=mode)
        except (IndexingError, OSError, ValueError, KeyError, TypeError) as exc:
            raise IndexArtifactError("Could not open the verified index artifacts") from exc

    def activate(
        self, index_path: str | Path, *, expected_identity: tuple[str, str, str] | None = None,
    ) -> ActiveIndex:
        with self._lock:
            path, manifest = self.inspect(index_path, checksums=True, expected_identity=expected_identity)
            previous = self._active
            mode = self._mode(manifest, self.config)
            if (previous is not None and previous.path == path and previous.mode == mode
                    and previous.manifest == manifest):
                return previous
            active = self._open(path, manifest, mode)
            try:
                with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                    if previous is not None and previous.repository_id != active.repository_id:
                        connection.execute(
                            "UPDATE repositories SET active_index_version = NULL WHERE id = ?",
                            (previous.repository_id,),
                        )
                    connection.execute(
                        "UPDATE repositories SET active_index_version = ? WHERE id = ?",
                        (active.index_hash, active.repository_id),
                    )
            except sqlite3.Error as exc:
                active.close()
                raise IndexingError("Could not mark the active repository index") from exc
            self._active = active
            if previous is not None:
                previous.close()
            return active

    def reconfigure(self, config: AppConfig, save: Callable[[], object]) -> None:
        """Save settings only once the index can run under the new budget."""
        with self._lock:
            previous = self._active
            replacement = None
            if previous is not None and previous.mode != self._mode(previous.manifest, config):
                path, manifest = self.inspect(previous.path, checksums=True, expected_identity=(
                    previous.repository_id, previous.manifest["snapshot_hash"], previous.index_hash,
                ))
                replacement = self._open(path, manifest, self._mode(manifest, config))
            try:
                save()
            except Exception:
                if replacement is not None:
                    replacement.close()
                raise
            self.config = config
            if replacement is not None:
                self._active = replacement
                previous.close()

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def invalidate(self, repository_id: str, index_hash: str) -> None:
        with self._lock:
            active = self._active
            if active is not None and (active.repository_id, active.index_hash) == (repository_id, index_hash):
                self._unload_locked()

    def _unload_locked(self) -> None:
        if self._active is None:
            return
        active = self._active
        active.close()
        self._active = None
        try:
            with sqlite3.connect(self.config.database_path, timeout=5.0) as connection:
                connection.execute(
                    "UPDATE repositories SET active_index_version = NULL WHERE id = ? AND active_index_version = ?",
                    (active.repository_id, active.index_hash),
                )
        except sqlite3.Error:
            # Releasing RAM/mmap resources takes precedence over the status hint.
            pass

    def close(self) -> None:
        self.unload()

    def __enter__(self) -> ActiveIndexCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _verify_artifacts(path: Path, manifest: dict[str, Any], *, checksums: bool) -> None:
    from app.indexing.builder import INDEX_VERSION, _sha256_file

    if manifest.get("index_version") != INDEX_VERSION:
        raise ValueError("Unsupported index version")
    required = (
        "chunks.jsonl", "symbols.jsonl", "repo_facts.json", "lexical.jsonl", "lexical_stats.json",
        "lexical_df.sqlite3", "vectors.f32", "dense.faiss",
    )
    if "content_deduplication" in manifest:
        if manifest["content_deduplication"] != "exact-v1":
            raise ValueError("Unsupported index deduplication format")
        required += (CHUNK_ALIASES,)
    hashes = manifest.get("artifact_sha256", {})
    sizes = manifest.get("artifact_bytes", {})
    for name in required:
        artifact = path / name
        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError("Index artifact is missing")
        expected = hashes.get(name)
        if name in sizes and artifact.stat().st_size != sizes[name]:
            raise ValueError("Index artifact size mismatch")
        if not isinstance(expected, str) or (checksums and _sha256_file(artifact) != expected):
            raise ValueError("Index artifact checksum mismatch")
