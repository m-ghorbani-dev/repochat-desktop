"""Lightweight query routing and evidence assembly over an active P05 index."""

from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Literal

from app.core.errors import RetrievalError
from app.indexing.active import ActiveIndex


QueryRoute = Literal["semantic", "exact", "hybrid"]
_PATH_PATTERN = re.compile(
    r"(?:^|[\s`'\"])([\w./-]+\.[A-Za-z0-9]{1,12})(?:$|[\s`'\"),:;،؛؟.!])"
)
_IDENTIFIER_PATTERN = re.compile(r"\b(?:[A-Za-z_]\w*(?:\.\w+)+|[A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*[A-Z][A-Za-z0-9_]*)\b")
_CODE_HINTS = ("function", "class", "symbol", "method", "تابع", "کلاس", "نماد", "متد")
_LATIN_TECH_TERM = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[_.:-][A-Za-z0-9]+)*\b")
_DIRECTORY_TERM = re.compile(r"\b(?:folders?|directories?|repository tree)\b|پوشه|فولدر|دایرکتوری", re.IGNORECASE)
_LIST_INTENT = re.compile(
    r"\b(?:list|names?|show)\b|\bwhich\s+(?:folders?|directories?)\b|"
    r"\bwhat\s+(?:(?:are|is)\s+)?(?:the\s+)?(?:top[- ]level\s+)?(?:folders?|directories?)\b|"
    r"اسم|نام|فهرست|کدام|چه\s+(?:پوشه|فولدر|دایرکتوری)|بگو|قرار\s+دارند|وجود\s+دارند",
    re.IGNORECASE,
)
_DIRECTORY_ROLE = re.compile(r"\b(?:roles?|purposes?|used for|what (?:each|they) do)\b|نقش|کاربرد|کارکرد|وظیفه", re.IGNORECASE)
_DOCUMENT_PATH = re.compile(r"\.(?:md|rst|adoc|txt)$", re.IGNORECASE)
_PATH_DESCRIPTION = re.compile(
    r"^\s*(?:[-*+]\s+|\|\s*)?`?([\w./-]+)`?"
    r"(?:[ \t]*\|[ \t]*|[ \t]*[:–—][ \t]+|[ \t]+-[ \t]+|[ \t]{2,}|\t+)\S"
)
_CONFIG_PATH = re.compile(r"\.(?:toml|ya?ml|ini|cfg)$", re.IGNORECASE)
_DEFAULT_VALUE = re.compile(r"پیش[‌\s-]*فرض|\bdefault\b", re.IGNORECASE)

# Code and configuration often use English even in a repository with Persian
# documentation. These terms form a separate lexical query so they do not
# replace the user's question or change the input to semantic search.
_PERSIAN_CODE_TERMS = (
    (re.compile(r"حافظه"), "memory budget"),
    (re.compile(r"ایندکس|نمایه"), "index"),
    (re.compile(r"خودداری|امتناع|پاسخ\s+ندادن"), "insufficient_evidence evidence_pack repair validate_or_repair"),
    (re.compile(r"سقف|حداکثر|بیشینه"), "max limit"),
    (re.compile(r"حجم|اندازه"), "size bytes"),
)
_PERSIAN_CODE_QUALIFIERS = (
    (re.compile(r"فایل|پرونده"), "file"),
    (re.compile(r"مخزن|ریپازیتوری"), "repo repository"),
)
_PERSIAN_STORAGE_LOCATION = re.compile(r"کجا|مسیر|محل", re.IGNORECASE)
_PERSIAN_PERSISTENCE = re.compile(r"ذخیره|نگه\s*داری|پایگاه\s*داده")
_PERSIAN_CHAT_DATA = re.compile(r"نشست|پیام|گفت[‌\s-]?وگو")


def _code_search_terms(query: str) -> str:
    if (_PERSIAN_STORAGE_LOCATION.search(query) and _PERSIAN_PERSISTENCE.search(query)
            and _PERSIAN_CHAT_DATA.search(query)):
        return "database_path data_dir sqlite3"
    terms = [words for pattern, words in _PERSIAN_CODE_TERMS if pattern.search(query)]
    # Common nouns alone are too broad to justify an extra lexical search.
    if not terms:
        return ""
    terms.extend(words for pattern, words in _PERSIAN_CODE_QUALIFIERS if pattern.search(query))
    terms.extend(_LATIN_TECH_TERM.findall(query))
    if re.search(r"چه\s+زمانی|در\s+چه\s+شرایطی", query):
        terms.append("select mode")
        if re.search(r"\b(?:mmap|faiss)\b", query, re.IGNORECASE):
            terms.append("memory_budget_bytes")
    return " ".join(dict.fromkeys(" ".join(terms).casefold().split()))


def _is_directory_listing_query(query: str) -> bool:
    return bool(_DIRECTORY_TERM.search(query) and _LIST_INTENT.search(query))


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Bounded retrieval settings and optional calibrated fused-score gate."""

    result_limit: int = 5
    candidate_limit: int = 20
    max_excerpt_chars: int = 1600
    rrf_constant: int = 60
    evidence_threshold: float | None = None
    evidence_threshold_version: str | None = None
    evidence_threshold_score_kind: str = "reciprocal_rank_fusion_fused_score"
    evidence_threshold_scope: str = "all"

    def __post_init__(self) -> None:
        if min(self.result_limit, self.candidate_limit, self.max_excerpt_chars, self.rrf_constant) < 1:
            raise ValueError("retrieval limits must be positive")
        if self.result_limit > self.candidate_limit:
            raise ValueError("result_limit cannot exceed candidate_limit")
        if self.evidence_threshold is not None and not 0.0 <= self.evidence_threshold <= 1.0:
            raise ValueError("evidence_threshold must be between 0 and 1")
        if self.evidence_threshold is not None and not self.evidence_threshold_version:
            raise ValueError("a calibrated evidence threshold requires a version")
        if self.evidence_threshold_score_kind not in {
            "reciprocal_rank_fusion_fused_score", "dense_similarity"
        }:
            raise ValueError("unsupported evidence threshold score kind")
        if self.evidence_threshold_scope not in {"all", "non_exact", "semantic"}:
            raise ValueError("unsupported evidence threshold scope")


@dataclass(frozen=True, slots=True)
class Evidence:
    """A short source excerpt with a validated P05 chunk provenance record."""

    source_id: str
    chunk_id: str
    repo_hash: str
    path: str
    symbol: str | None
    line_start: int | None
    line_end: int | None
    page_start: int | None
    page_end: int | None
    excerpt: str
    score: float
    score_metadata: dict[str, float]


@dataclass(frozen=True, slots=True)
class EvidencePack:
    query: str
    route: QueryRoute
    repo_hash: str
    evidence: tuple[Evidence, ...]
    insufficient_evidence: bool
    evidence_threshold_version: str | None = None


def classify_query(query: str) -> QueryRoute:
    """Choose exact lookup for explicit code/path references, otherwise E5."""
    stripped = query.strip()
    if not stripped:
        return "semantic"
    has_path = bool(_PATH_PATTERN.search(stripped)) or "/" in stripped or "\\" in stripped
    has_identifier = bool(_IDENTIFIER_PATTERN.search(stripped)) or "`" in stripped
    has_code_hint = any(hint in stripped.casefold() for hint in _CODE_HINTS)
    if has_path:
        return "hybrid" if len(stripped.split()) > 1 else "exact"
    if has_identifier:
        return "hybrid" if len(stripped.split()) > 1 and not has_code_hint else "exact"
    if has_code_hint:
        return "exact"
    if _LATIN_TECH_TERM.search(stripped):
        # A Persian question naming a Latin technical term (mmap, faiss, sqlite)
        # needs lexical matching too: the term is what the evidence spells.
        return "hybrid"
    return "semantic"


def _rrf(lists: dict[str, list[dict[str, Any]]], constant: int) -> dict[str, dict[str, Any]]:
    """Fuse independently ranked lists without comparing their raw score scales."""
    # Explicit source path and symbol matches are stronger constraints than a
    # repository-wide lexical or dense similarity match.
    # The dedicated configuration signal only applies to default-value queries.
    # Put a matching settings excerpt before other code that uses those defaults.
    source_weights = {"path_bm25": 3.0, "symbol": 3.0, "code_bm25": 2.0, "config_bm25": 5.0}
    fused: dict[str, dict[str, Any]] = {}
    for source, hits in lists.items():
        weight = source_weights.get(source, 1.0)
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit.get("chunk_id", ""))
            if not chunk_id:
                continue
            entry = fused.setdefault(chunk_id, {"hit": hit, "score": 0.0, "score_metadata": {}})
            entry["score"] += weight / (constant + rank)
            entry["score_metadata"][source] = float(hit.get("score", 0.0))
            # Keep richer exact metadata if the same chunk also appears in search.
            metadata = dict(hit.get("metadata", {}))
            previous = dict(entry["hit"].get("metadata", {}))
            previous.update({key: value for key, value in metadata.items() if value is not None})
            entry["hit"] = {**entry["hit"], **hit, "metadata": previous}
    return fused


class RetrievalService:
    """Retrieve a bounded evidence pack from exactly one active repository."""

    def __init__(
        self,
        index: ActiveIndex,
        embedder: Any | None,
        *,
        config: RetrievalConfig | None = None,
        repository_directories: tuple[str, ...] = (),
        repository_manifest_path: str = "repository-structure",
        validate_embedder: Callable[[], None] | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.config = config or RetrievalConfig()
        self.repository_directories = tuple(dict.fromkeys(
            name for name in repository_directories
            if isinstance(name, str) and name and "/" not in name and "\\" not in name and name not in {".", ".."}
        ))
        self.repository_manifest_path = repository_manifest_path
        self._validate_embedder = validate_embedder

    def _directory_role_hits(self, *, k: int) -> list[dict[str, Any]]:
        """Keep path descriptions for active folders, including tables from broader checkouts."""
        hits = self.index.search_lexical(" ".join(self.repository_directories), k=k)
        results: list[tuple[int, dict[str, Any]]] = []
        for hit in hits:
            if not _DOCUMENT_PATH.search(str(hit.get("metadata", {}).get("path", ""))):
                continue
            lines = []
            covered = set()
            for line in str(hit.get("text", "")).splitlines():
                match = _PATH_DESCRIPTION.match(line)
                if match and (folder := match[1].removeprefix("./").partition("/")[0]) in self.repository_directories:
                    lines.append(line.strip())
                    covered.add(folder)
            if lines:
                results.append((len(covered), {**hit, "text": "\n".join(lines)}))
        return [hit for _count, hit in sorted(results, key=lambda item: -item[0])[:2]]

    def retrieve(self, query: str, *, repo_hash: str) -> EvidencePack:
        normalized_query = query.strip()
        actual_hash = str(self.index.manifest.get("snapshot_hash", ""))
        if not normalized_query:
            raise RetrievalError("Query must not be empty")
        if not repo_hash or repo_hash != actual_hash:
            raise RetrievalError("Requested repository snapshot does not match the active index")

        route = classify_query(normalized_query)
        layout_evidence = None
        asks_directory_layout = self.repository_directories and _is_directory_listing_query(normalized_query)
        if asks_directory_layout:
            folder_list = ", ".join(self.repository_directories)
            chunk_id = "repository-layout-" + hashlib.sha256(
                (actual_hash + "\0" + folder_list).encode("utf-8")
            ).hexdigest()[:20]
            layout_evidence = Evidence(
                source_id=f"snapshot-manifest:{actual_hash}",
                chunk_id=chunk_id,
                repo_hash=actual_hash,
                path=self.repository_manifest_path,
                symbol="top_level_directories",
                line_start=None,
                line_end=None,
                page_start=None,
                page_end=None,
                excerpt=(
                    "Top-level folders containing accepted files in the selected repository snapshot: "
                    + folder_list
                ),
                score=1.0,
                score_metadata={"snapshot_manifest": 1.0},
            )
            if not _DIRECTORY_ROLE.search(normalized_query) or self.config.result_limit == 1:
                return EvidencePack(
                    query=normalized_query,
                    route=route,
                    repo_hash=actual_hash,
                    evidence=(layout_evidence,),
                    insufficient_evidence=False,
                    evidence_threshold_version=self.config.evidence_threshold_version,
                )
        candidate_k = self.config.candidate_limit
        lists: dict[str, list[dict[str, Any]]] = {}
        symbol_hits: list[dict[str, Any]] = []
        path_hits: list[dict[str, Any]] = []
        path_term = ""
        try:
            if layout_evidence is not None:
                lists["layout_docs"] = self._directory_role_hits(k=candidate_k)
            elif route in {"semantic", "hybrid"}:
                if self.embedder is None or not callable(getattr(self.embedder, "embed_query", None)):
                    raise RetrievalError("A local query embedder is required for semantic retrieval")
                if self._validate_embedder is not None:
                    self._validate_embedder()
                vector = self.embedder.embed_query(normalized_query)
                lists["dense"] = self.index.search_dense(vector, k=candidate_k)
            if layout_evidence is None and route in {"exact", "hybrid"}:
                path_match = _PATH_PATTERN.search(normalized_query)
                path_term = path_match.group(1).strip("`'\".,:;()[]{}") if path_match else ""
                lexical_query = normalized_query
                if path_match:
                    start, end = path_match.span(1)
                    lexical_query = f"{normalized_query[:start]} {normalized_query[end:]}".strip()
                    lexical_query = re.sub(r"`\s*`", " ", lexical_query).strip()
                symbol_term = self._exact_term(lexical_query) if path_term else self._exact_term(normalized_query)
                lookup_term = path_term or symbol_term
                if lookup_term:
                    if symbol_term:
                        symbol_hits = self.index.lookup_symbols(symbol_term, limit=candidate_k, exact=True)
                    if path_term:
                        path_hits = self.index.lookup_paths(path_term, limit=candidate_k)
                    if path_term and symbol_hits:
                        symbol_hits = [
                            hit for hit in symbol_hits
                            if self._matches_path(path_term, str(hit.get("path", "")))
                        ]
                    if symbol_hits:
                        # Use the symbol table's exact source span to materialize code
                        # chunks; lexical search alone may miss a method body that never
                        # repeats its class-qualified name.
                        exact_symbol_chunks = {
                            chunk["chunk_id"]: chunk
                            for symbol in symbol_hits
                            for chunk in self.index.fetch_chunks_for_span(
                                str(symbol.get("path", "")),
                                symbol.get("start_line"),
                                symbol.get("end_line"),
                            )
                        }
                        if exact_symbol_chunks:
                            lists["symbol"] = list(exact_symbol_chunks.values())[:candidate_k]
                        else:
                            lists["symbol"] = self.index.search_lexical(symbol_term, k=candidate_k)
                    if path_hits:
                        path_chunk_ids = [str(hit["chunk_id"]) for hit in path_hits if hit.get("chunk_id")]
                        lists["path"] = self.index.fetch_chunks(path_chunk_ids)
                if lexical_query:
                    # A path query can also name a function or describe the needed content.
                    # Keep global matches for cross-file questions. When no exact symbol
                    # was found, add a bounded path-scoped list for a named source file.
                    lexical_k = min(self.index.chunk_count, candidate_k * 5) if path_term else candidate_k
                    lexical_hits = self.index.search_lexical(lexical_query, k=max(1, lexical_k))
                    if path_term:
                        matches_path = partial(self._matches_path, path_term)
                        lexical_hits = self.index.prefer_path_aliases(lexical_hits, matches_path)
                        if "dense" in lists:
                            lists["dense"] = self.index.prefer_path_aliases(lists["dense"], matches_path)
                    lists["bm25"] = lexical_hits[:candidate_k]
                    if path_term and not symbol_hits:
                        quoted_term = self._quoted_term(lexical_query)
                        path_hits_for_content = lexical_hits
                        if quoted_term:
                            latin_terms = re.findall(r"[A-Za-z][A-Za-z0-9_.-]*", lexical_query)
                            focused_query = " ".join(latin_terms) if latin_terms else quoted_term
                            focused_hits = self.index.search_lexical(
                                focused_query,
                                k=max(1, min(self.index.chunk_count, candidate_k * 5)),
                            )
                            focused_hits = self.index.prefer_path_aliases(focused_hits, matches_path)
                            focused_ids = {str(hit.get("chunk_id", "")) for hit in focused_hits}
                            path_hits_for_content = focused_hits + [
                                hit for hit in lexical_hits
                                if str(hit.get("chunk_id", "")) not in focused_ids
                            ]
                        scoped_hits = [
                            hit for hit in path_hits_for_content
                            if self._matches_path(path_term, str(hit.get("metadata", {}).get("path", "")))
                        ]
                        if scoped_hits:
                            lists["path_bm25"] = scoped_hits
                        if path_hits:
                            # A question about a named file can need both the
                            # file itself and documentation referring to it.
                            lists["reference_bm25"] = self.index.search_lexical(path_term, k=min(5, candidate_k))
            elif layout_evidence is None and route == "semantic":
                # BM25 is a secondary signal for ordinary text; RRF avoids mixing score units.
                lists["bm25"] = self.index.search_lexical(normalized_query, k=candidate_k)
            if layout_evidence is None and route != "exact" and not path_hits:
                code_terms = _code_search_terms(normalized_query)
                if code_terms:
                    wants_defaults = bool(_DEFAULT_VALUE.search(normalized_query))
                    code_hits = self.index.search_lexical(
                        code_terms, k=candidate_k * 2 if wants_defaults else min(3, candidate_k),
                    )
                    lists["code_bm25"] = code_hits[:min(3, candidate_k)]
                    if wants_defaults:
                        lists["config_bm25"] = [
                            hit for hit in code_hits
                            if _CONFIG_PATH.search(str(hit.get("metadata", {}).get("path", "")))
                        ][:1]
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError("Could not retrieve evidence from the active index") from exc

        # A query that names both a source path and an exact symbol is an
        # explicit code lookup. Keep only the matching symbol-span excerpts;
        # unrelated semantic/BM25 hits can otherwise distract the generator.
        if route == "hybrid" and path_term and symbol_hits and lists.get("symbol") and not path_hits:
            lists = {"symbol": lists["symbol"]}

        fused = _rrf(lists, self.config.rrf_constant)
        symbol_by_path: dict[str, list[dict[str, Any]]] = {}
        for symbol in symbol_hits:
            path = str(symbol.get("path", ""))
            if path:
                symbol_by_path.setdefault(path, []).append(symbol)

        ranked = sorted(fused.values(), key=lambda item: (
            bool(path_term) and not self._matches_path(path_term, item["hit"]["metadata"]["path"]),
            -item["score"],
            str(item["hit"]["chunk_id"]),
        ))
        evidence: list[Evidence] = [layout_evidence] if layout_evidence is not None else []
        for item in ranked:
            hit = item["hit"]
            metadata = hit.get("metadata", {})
            if metadata.get("repository_id") != self.index.repository_id or metadata.get("snapshot_hash") != actual_hash:
                continue
            path = str(metadata.get("path", ""))
            if not path or path.startswith("/") or ".." in path.split("/") or "\\" in path:
                continue
            matching_symbols = [
                symbol for symbol in symbol_by_path.get(path, [])
                if self._overlaps(metadata, symbol)
            ]
            symbol_name = None
            if matching_symbols:
                symbol_name = str(matching_symbols[0].get("qualified_name") or matching_symbols[0].get("name") or "") or None
            text = str(hit.get("text", ""))
            excerpt = text[:self.config.max_excerpt_chars].strip()
            if not excerpt:
                continue
            evidence.append(Evidence(
                source_id=str(metadata.get("document_id") or path),
                chunk_id=str(hit["chunk_id"]),
                repo_hash=actual_hash,
                path=path,
                symbol=symbol_name,
                line_start=self._int_or_none(metadata.get("line_start")),
                line_end=self._int_or_none(metadata.get("line_end")),
                page_start=self._int_or_none(metadata.get("page_start")),
                page_end=self._int_or_none(metadata.get("page_end")),
                excerpt=excerpt,
                score=float(item["score"]),
                score_metadata=dict(item["score_metadata"]),
            ))
            if len(evidence) >= self.config.result_limit:
                break
        if self.config.evidence_threshold is not None and layout_evidence is None:
            applies_to_route = (
                self.config.evidence_threshold_scope == "all"
                or (self.config.evidence_threshold_scope == "non_exact" and route != "exact")
                or (self.config.evidence_threshold_scope == "semantic" and route == "semantic")
            )
            if applies_to_route:
                if self.config.evidence_threshold_score_kind == "dense_similarity":
                    best_score = max(
                        (item.score_metadata.get("dense", float("-inf")) for item in evidence),
                        default=float("-inf"),
                    )
                else:
                    best_score = max((item.score for item in evidence), default=float("-inf"))
                # The threshold decides whether the pack is relevant enough to
                # send to generation; it must not strip individually useful
                # lower-ranked passages after the pack passes.
                if best_score < self.config.evidence_threshold:
                    evidence = []
        return EvidencePack(
            query=normalized_query,
            route=route,
            repo_hash=actual_hash,
            evidence=tuple(evidence),
            insufficient_evidence=not evidence,
            evidence_threshold_version=self.config.evidence_threshold_version,
        )

    @staticmethod
    def _exact_term(query: str) -> str:
        path_match = _PATH_PATTERN.search(query)
        if path_match:
            return path_match.group(1).strip("`'\".,:;()[]{}")
        identifier = _IDENTIFIER_PATTERN.search(query)
        if identifier:
            return identifier.group(0)
        quoted = re.search(r"[`'\"]([^`'\"]+)[`'\"]", query)
        return quoted.group(1).strip() if quoted else ""

    @staticmethod
    def _quoted_term(query: str) -> str:
        match = re.search(r"[`'\"]([^`'\"]+)[`'\"]", query)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _int_or_none(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @staticmethod
    def _overlaps(metadata: dict[str, Any], symbol: dict[str, Any]) -> bool:
        chunk_start, chunk_end = metadata.get("line_start"), metadata.get("line_end")
        symbol_start, symbol_end = symbol.get("start_line"), symbol.get("end_line")
        if not all(isinstance(value, int) for value in (chunk_start, chunk_end, symbol_start, symbol_end)):
            return False
        return chunk_start <= symbol_end and symbol_start <= chunk_end

    @staticmethod
    def _matches_path(requested: str, actual: str) -> bool:
        requested_path = requested.casefold().replace("\\", "/").strip("/")
        actual_path = actual.casefold().replace("\\", "/").strip("/")
        # Ingest removes a repository's single top-level folder. Accept a
        # user path that still includes that folder while keeping the indexed
        # relative path as the exact suffix anchor.
        return bool(
            requested_path
            and (
                actual_path == requested_path
                or actual_path.endswith("/" + requested_path)
                or requested_path.endswith("/" + actual_path)
            )
        )
