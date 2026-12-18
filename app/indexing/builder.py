"""Build immutable FAISS/BM25 indexes from P04 extraction artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from app.core.config import AppConfig
from app.core.errors import IndexingError, RepositoryIngestionError
from app.indexing.cache import EmbeddingCache
from app.parsers.extract import EXTRACTION_VERSION, extract_snapshot, read_verified_extraction


INDEX_VERSION = "index-v2"
CHUNK_ALIASES = "chunk_aliases.jsonl"
CHUNK_BATCH_SIZE = 32
VECTOR_WRITE_BATCH_SIZE = 4096


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    repository_id: str
    snapshot_hash: str
    index_hash: str
    index_path: Path
    chunk_count: int
    cache_hits: int
    newly_embedded: int
    active_memory_estimate_bytes: int
    reused: bool


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _model_fingerprint(path: Path) -> str:
    """Hash local model file contents so replaced weights invalidate embeddings."""
    if not path.is_dir() or path.is_symlink():
        raise IndexingError("Local embedding model directory is unavailable")
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file() and not item.is_symlink())
    if not files:
        raise IndexingError("Local embedding model directory is empty")
    for item in files:
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_sha256_file(item)))
    return digest.hexdigest()


def _make_local_embedder(config: AppConfig, *, device: str | None = None) -> Any:
    model_path = config.embedding_model_path
    if model_path is None or not model_path.is_dir():
        raise IndexingError("Configured local embedding model path does not exist")
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from persian_rag.embeddings import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(
            str(model_path), device=device, batch_size=CHUNK_BATCH_SIZE,
            normalize_embeddings=True, prefix="e5",
        )
    except Exception as exc:
        raise IndexingError("Could not load the local embedding model offline") from exc


def _embedder_spec(embedder: Any) -> dict[str, Any]:
    spec = embedder.to_spec() if callable(getattr(embedder, "to_spec", None)) else None
    if spec is None:
        return {
            "kind": "injected-test-embedder",
            "model": str(getattr(embedder, "model_name", type(embedder).__qualname__)),
            "dimension": int(embedder.dimension),
            "query_prefix": str(getattr(embedder, "query_prefix", "")),
            "passage_prefix": str(getattr(embedder, "passage_prefix", "")),
        }
    if hasattr(spec, "to_dict"):
        return spec.to_dict()
    if isinstance(spec, dict):
        return dict(spec)
    if hasattr(spec, "__dataclass_fields__"):
        return asdict(spec)
    raise IndexingError("Embedding adapter returned an unsupported model specification")


def _write_json_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _repository_facts(
    repo_map: dict[str, Any], symbols_path: Path, relations_path: Path, *,
    repository_id: str, snapshot_hash: str,
) -> dict[str, Any]:
    """Create small deterministic repository facts from P04 extraction metadata."""
    from collections import Counter

    files = [item for item in repo_map.get("files", []) if isinstance(item, dict)]
    language_counts = Counter(str(item.get("language", "unknown")) for item in files)
    parser_counts = Counter(str(item.get("parser", "unknown")) for item in files)
    status_counts = Counter(str(item.get("status", "unknown")) for item in files)
    symbol_count = sum(1 for _ in _iter_jsonl(symbols_path))
    relation_count = sum(1 for _ in _iter_jsonl(relations_path))
    return {
        "repository_id": repository_id,
        "snapshot_hash": snapshot_hash,
        "files_total": len(files),
        "symbols_total": symbol_count,
        "relations_total": relation_count,
        "language_counts": dict(sorted(language_counts.items())),
        "parser_counts": dict(sorted(parser_counts.items())),
        "status_counts": dict(sorted(status_counts.items())),
        "review_file_count": sum(count for status, count in status_counts.items() if status != "parsed"),
        "question_templates": [
            {"id": "entry_points", "template": "What are the main entry points of this repository?"},
            {"id": "symbol_definition", "template": "Where is {symbol} defined?"},
            {"id": "feature_implementation", "template": "How is {feature} implemented?"},
        ],
    }


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise IndexingError(f"Invalid JSONL record at line {line_number}")
            yield value


def _safe_index_root(config: AppConfig, repository_id: str) -> Path:
    data_root = config.data_dir.resolve()
    index_root = config.data_dir / "indexes"
    index_root.mkdir(parents=True, exist_ok=True)
    if index_root.is_symlink() or not index_root.resolve().is_relative_to(data_root):
        raise IndexingError("Index path is outside the managed data directory")
    repo_root = index_root / repository_id
    repo_root.mkdir(exist_ok=True)
    if repo_root.is_symlink() or not repo_root.resolve().is_relative_to(index_root.resolve()):
        raise IndexingError("Index path is outside the managed data directory")
    return repo_root


def _index_artifacts_complete(path: Path, expected_hash: str) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("index_hash") != expected_hash or manifest.get("index_version") != INDEX_VERSION:
            return False
        required = ("chunks.jsonl", CHUNK_ALIASES, "symbols.jsonl", "repo_facts.json", "lexical.jsonl", "lexical_stats.json", "lexical_df.sqlite3", "vectors.f32", "dense.faiss")
        hashes = manifest.get("artifact_sha256", {})
        return all(
            (path / name).is_file()
            and not (path / name).is_symlink()
            and isinstance(hashes.get(name), str)
            and _sha256_file(path / name) == hashes[name]
            for name in required
        )
    except (OSError, ValueError, AttributeError):
        return False


def _register_index(config: AppConfig, manifest: dict[str, Any], artifact_path: Path) -> None:
    from app.storage.database import initialize_database

    initialize_database(config.database_path)
    relative_path = artifact_path.resolve().relative_to(config.data_dir.resolve()).as_posix()
    row_id = hashlib.sha256(f"{manifest['repository_id']}:{manifest['index_hash']}".encode()).hexdigest()
    try:
        with sqlite3.connect(config.database_path, timeout=10.0) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(
                """INSERT INTO repo_indexes
                   (id, repository_id, snapshot_hash, index_hash, index_version,
                    embedding_model, embedding_fingerprint, embedding_dimension,
                    chunker_config_json, parser_version, artifact_path, chunk_count, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready')
                   ON CONFLICT(repository_id, index_hash) DO UPDATE SET
                    status='ready', artifact_path=excluded.artifact_path,
                    chunk_count=excluded.chunk_count""",
                (
                    row_id, manifest["repository_id"], manifest["snapshot_hash"], manifest["index_hash"],
                    manifest["index_version"], manifest["embedder"].get("model", ""),
                    manifest["model_fingerprint"], manifest["dimension"],
                    json.dumps(manifest["chunking"], sort_keys=True), manifest["parser_version"],
                    relative_path, manifest["chunk_count"],
                ),
            )
    except sqlite3.Error as exc:
        raise IndexingError("Could not register the repository index") from exc


def build_index(
    snapshot_path: str | Path,
    config: AppConfig,
    *,
    embedder: Any | None = None,
    embedding_device: str | None = None,
    local_embedder_factory: Callable[[str], Any] | None = None,
    chunking: Any | None = None,
    batch_size: int = CHUNK_BATCH_SIZE,
    embedding_cache_max_bytes: int = 1024 * 1024 * 1024,
) -> IndexBuildResult:
    """Build/reuse a versioned index from one immutable P03/P04 snapshot."""
    if batch_size < 1:
        raise IndexingError("Embedding batch size must be positive")
    try:
        from persian_rag.chunk import ChunkingConfig, chunk_text
        from persian_rag.normalize import NormalizeConfig, normalize
        from persian_rag.tokenize import tokenize
    except ImportError as exc:
        raise IndexingError("persian-rag chunking and tokenization APIs are unavailable") from exc

    snapshot = Path(snapshot_path).expanduser().resolve(strict=True)
    repository_root = (config.data_dir / "repositories").resolve()
    if not snapshot.is_relative_to(repository_root):
        raise IndexingError("Repository snapshot is outside the managed data directory")
    try:
        repository_id, snapshot_hash = snapshot.parent.name, snapshot.name
        p04_path = config.data_dir / "extractions" / repository_id / snapshot_hash / EXTRACTION_VERSION
        resolved_extractions = (config.data_dir / "extractions").resolve()
        if p04_path.is_symlink() or not p04_path.resolve(strict=True).is_relative_to(resolved_extractions):
            raise ValueError("P04 path is outside the managed data directory")
        try:
            coverage = read_verified_extraction(p04_path, repository_id, snapshot_hash)
        except (OSError, ValueError):
            extract_snapshot(snapshot, config)
            coverage = read_verified_extraction(p04_path, repository_id, snapshot_hash)
        documents_path = p04_path / "documents.jsonl"
        symbols_path = p04_path / "symbols.jsonl"
        relations_path = p04_path / "relations.jsonl"
        repo_map = json.loads((p04_path / "repo_map.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, RepositoryIngestionError) as exc:
        raise IndexingError("P04 extraction artifacts are missing or invalid") from exc

    if embedder is None:
        model_path = config.embedding_model_path
        if model_path is None:
            raise IndexingError("Local embedding model path is not configured")
        fingerprint = _model_fingerprint(model_path.resolve())
        model = (local_embedder_factory(fingerprint) if local_embedder_factory is not None
                 else _make_local_embedder(config, device=embedding_device))
    else:
        model = embedder
        fingerprint = _json_hash({"test_or_custom_embedder": _embedder_spec(model)})
    dimension = int(model.dimension)
    if dimension < 1:
        raise IndexingError("Embedding dimension is invalid")
    spec = _embedder_spec(model)
    normalization = NormalizeConfig()
    chunk_options = chunking or ChunkingConfig(strategy="recursive", chunk_size=800, overlap=120)
    chunk_spec = chunk_options.to_dict()
    try:
        pr_version = importlib.metadata.version("persian-rag")
    except importlib.metadata.PackageNotFoundError:
        pr_version = "unknown"
    key_parts = {
        "index_version": INDEX_VERSION,
        "repository_id": repository_id,
        "snapshot_hash": snapshot_hash,
        "parser_version": coverage.get("extraction_version", "unknown"),
        "extraction_artifacts": {name: coverage["artifact_sha256"][name] for name in (
            "documents.jsonl", "symbols.jsonl", "relations.jsonl", "repo_map.json",
        )},
        "embedder": spec,
        "model_fingerprint": fingerprint,
        "normalization": normalization.to_dict(),
        "chunking": chunk_spec,
        "persian_rag_version": pr_version,
        "content_deduplication": "exact-v1",
    }
    index_hash = _json_hash(key_parts)
    repo_index_root = _safe_index_root(config, repository_id)
    version_root = repo_index_root / index_hash
    version_root.mkdir(exist_ok=True)
    if version_root.is_symlink() or not version_root.resolve().is_relative_to(repo_index_root.resolve()):
        raise IndexingError("Index version path is outside the managed data directory")
    destination = version_root / INDEX_VERSION
    if _index_artifacts_complete(destination, index_hash):
        old_manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        _register_index(config, old_manifest, destination)
        return IndexBuildResult(
            repository_id, snapshot_hash, index_hash, destination,
            int(old_manifest["chunk_count"]), int(old_manifest.get("cache_hits", 0)), 0,
            int(old_manifest.get("active_memory_estimate_bytes", 0)), True,
        )

    if destination.exists():
        if destination.is_symlink():
            raise IndexingError("Existing index destination is a symbolic link")
        shutil.rmtree(destination)
    stage = Path(tempfile.mkdtemp(prefix=".index-staging-", dir=version_root))
    cache_path = config.data_dir / "index-cache" / "embeddings.sqlite3"
    cache_hits = 0
    newly_embedded = 0
    chunk_count = 0
    lexical_length_sum = 0
    lexical_df: dict[str, int] = {}
    canonical_ids: dict[bytes, str] = {}
    alias_count = 0
    language_by_path = {
        item.get("path"): item.get("language", "unknown")
        for item in repo_map.get("files", []) if isinstance(item, dict)
    }
    cache = None
    try:
        import faiss
        import numpy as np

        from persian_rag.version import INDEX_VERSION as PERSIAN_RAG_INDEX_VERSION

        cache = EmbeddingCache(cache_path, max_bytes=embedding_cache_max_bytes)
        with (
            (stage / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as chunks_file,
            (stage / CHUNK_ALIASES).open("w", encoding="utf-8", newline="\n") as aliases_file,
            (stage / "lexical.jsonl").open("w", encoding="utf-8", newline="\n") as lexical_file,
            (stage / "vectors.f32").open("wb") as vectors_file,
        ):
            for document in _iter_jsonl(documents_path):
                source_text = document.get("search_text")
                if not isinstance(source_text, str) or not source_text.strip():
                    continue
                raw_text = document.get("raw_text")
                if not isinstance(raw_text, str):
                    raw_text = source_text
                offset_space = "raw_text" if source_text == raw_text else "search_text"
                source_path = str(document.get("path", ""))
                source_language = language_by_path.get(source_path, "document")
                doc_id = str(document.get("document_id", source_path))
                doc_chunks = chunk_text(source_text, chunk_options, document_id=doc_id)
                for offset in range(0, len(doc_chunks), batch_size):
                    batch = doc_chunks[offset:offset + batch_size]
                    normalized_batch = [normalize(chunk.text, normalization) for chunk in batch]
                    cache_keys = [
                        _json_hash({
                            "normalized_text": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                            "model_fingerprint": fingerprint,
                            "dimension": dimension,
                            "passage_prefix": spec.get("passage_prefix", "passage: "),
                            "normalization": normalization.to_dict(),
                            "chunking": chunk_spec,
                            "parser_version": key_parts["parser_version"],
                        })
                        for normalized in normalized_batch
                    ]
                    cached_batch = cache.get_many(cache_keys, dimension=dimension)
                    pending: list[dict[str, Any]] = []
                    vectors_by_key: dict[str, list[float]] = {}
                    missing_text_by_key: dict[str, str] = {}
                    for chunk, normalized, cache_key in zip(batch, normalized_batch, cache_keys, strict=True):
                        line_start = document.get("line_start")
                        line_end = document.get("line_end")
                        exact_offsets = offset_space == "raw_text"
                        if exact_offsets and isinstance(line_start, int):
                            start_line = line_start + source_text.count("\n", 0, chunk.start)
                            end_position = max(chunk.start, chunk.end - 1)
                            end_line = line_start + source_text.count("\n", 0, end_position)
                        elif exact_offsets:
                            start_line = end_line = None
                        else:
                            start_line = end_line = None
                        text_hash = hashlib.sha256(chunk.text.encode("utf-8"))
                        material = f"{doc_id}\0{chunk.index}\0{text_hash.hexdigest()}"
                        chunk_id = hashlib.sha256(material.encode("utf-8")).hexdigest()
                        metadata = {
                            "repository_id": repository_id,
                            "snapshot_hash": snapshot_hash,
                            "document_id": doc_id,
                            "path": source_path,
                            "source_sha256": document.get("source_sha256"),
                            "language": source_language,
                            "parser": document.get("parser"),
                            "page_start": document.get("page_start"),
                            "page_end": document.get("page_end"),
                            "line_start": start_line,
                            "line_end": end_line,
                            "source_char_start": chunk.start,
                            "source_char_end": chunk.end,
                            "offset_space": offset_space,
                            "source_offsets_exact": exact_offsets,
                            "chunk_index": chunk.index,
                            "extraction_status": document.get("status", "parsed"),
                            "parser_version": key_parts["parser_version"],
                        }
                        canonical_id = canonical_ids.setdefault(text_hash.digest(), chunk_id)
                        if canonical_id != chunk_id:
                            _write_json_line(aliases_file, {
                                "chunk_id": chunk_id,
                                "canonical_chunk_id": canonical_id,
                                "metadata": metadata,
                            })
                            alias_count += 1
                            continue
                        cached = cached_batch.get(cache_key)
                        if cached is not None:
                            vectors_by_key[cache_key] = cached
                            cache_hits += 1
                        else:
                            missing_text_by_key.setdefault(cache_key, normalized)
                        tokens = tokenize(normalized, normalize_text=False, config=normalization)
                        pending.append({
                            "chunk_id": chunk_id,
                            "text": chunk.text,
                            "normalized_text": normalized,
                            "metadata": metadata,
                            "tokens": tokens,
                            "cache_key": cache_key,
                        })
                    missing_keys = list(missing_text_by_key)
                    if missing_keys:
                        embedded_rows = model.embed_documents([missing_text_by_key[key] for key in missing_keys])
                        if len(embedded_rows) != len(missing_keys):
                            raise IndexingError("Embedding adapter returned an unexpected vector count")
                        cache_rows = []
                        for key, row in zip(missing_keys, embedded_rows, strict=True):
                            vector = np.asarray(row, dtype="float32")
                            if vector.shape != (dimension,) or not np.isfinite(vector).all():
                                raise IndexingError("Embedding adapter returned an invalid vector")
                            norm = float(np.linalg.norm(vector))
                            if norm == 0.0:
                                raise IndexingError("Embedding adapter returned a zero vector")
                            vector /= norm
                            values = vector.tolist()
                            vectors_by_key[key] = values
                            cache_rows.append((key, values))
                        cache.put_many(cache_rows)
                        newly_embedded += len(cache_rows)
                    for item in pending:
                        vector = np.asarray(vectors_by_key[item["cache_key"]], dtype="<f4")
                        np.asarray(vector, dtype="<f4").tofile(vectors_file)
                        _write_json_line(chunks_file, {
                            "chunk_id": item["chunk_id"],
                            "text": item["text"],
                            "metadata": item["metadata"],
                        })
                        _write_json_line(lexical_file, {"chunk_id": item["chunk_id"], "tokens": item["tokens"]})
                        chunk_count += 1
                        lexical_length_sum += len(item["tokens"])
                        for token in set(item["tokens"]):
                            lexical_df[token] = lexical_df.get(token, 0) + 1

        dimension = int(model.dimension)
        dense_index = faiss.IndexFlatIP(dimension)
        if chunk_count:
            vectors = np.memmap(stage / "vectors.f32", dtype="<f4", mode="r", shape=(chunk_count, dimension))
            for offset in range(0, chunk_count, VECTOR_WRITE_BATCH_SIZE):
                dense_index.add(np.asarray(vectors[offset:offset + VECTOR_WRITE_BATCH_SIZE], dtype="float32"))
            vectors._mmap.close()
        faiss.write_index(dense_index, str(stage / "dense.faiss"))
        shutil.copyfile(symbols_path, stage / "symbols.jsonl")
        facts = _repository_facts(
            repo_map, symbols_path, relations_path,
            repository_id=repository_id, snapshot_hash=snapshot_hash,
        )
        (stage / "repo_facts.json").write_text(
            json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (stage / "lexical_stats.json").write_text(
            json.dumps({
                "documents": chunk_count,
                "average_length": lexical_length_sum / chunk_count if chunk_count else 0.0,
            }, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with sqlite3.connect(stage / "lexical_df.sqlite3") as lexical_db:
            lexical_db.execute("CREATE TABLE term_frequency (term TEXT PRIMARY KEY, document_frequency INTEGER NOT NULL)")
            lexical_db.executemany(
                "INSERT INTO term_frequency(term, document_frequency) VALUES (?, ?)",
                sorted(lexical_df.items()),
            )
        artifact_names = (
            "chunks.jsonl", CHUNK_ALIASES, "symbols.jsonl", "repo_facts.json", "lexical.jsonl", "lexical_stats.json",
            "lexical_df.sqlite3", "vectors.f32", "dense.faiss",
        )
        artifact_bytes = {name: (stage / name).stat().st_size for name in artifact_names}
        artifact_sha256 = {name: _sha256_file(stage / name) for name in artifact_names}
        active_estimate = (
            artifact_bytes["vectors.f32"] * 2
            + artifact_bytes["chunks.jsonl"] * 3
            + artifact_bytes[CHUNK_ALIASES] * 3
            + artifact_bytes["lexical.jsonl"] * 4
            + artifact_bytes["symbols.jsonl"] * 2
            + artifact_bytes["repo_facts.json"]
            + artifact_bytes["dense.faiss"]
        )
        manifest = {
            **key_parts,
            "index_hash": index_hash,
            "index_version": INDEX_VERSION,
            "repository_id": repository_id,
            "snapshot_hash": snapshot_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dimension": dimension,
            "chunk_count": chunk_count,
            "chunk_alias_count": alias_count,
            "cache_hits": cache_hits,
            "newly_embedded": newly_embedded,
            "embedding_cache_max_bytes": embedding_cache_max_bytes,
            "active_memory_estimate_bytes": active_estimate,
            "artifact_bytes": artifact_bytes,
            "artifact_sha256": artifact_sha256,
            "persian_rag_index_version": PERSIAN_RAG_INDEX_VERSION,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(stage, destination)
        _register_index(config, manifest, destination)
        return IndexBuildResult(
            repository_id, snapshot_hash, index_hash, destination, chunk_count,
            cache_hits, newly_embedded, active_estimate, False,
        )
    except IndexingError:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise IndexingError("Could not build the repository index") from exc
    finally:
        if cache is not None:
            cache.close()
