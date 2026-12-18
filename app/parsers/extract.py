"""Provenance-preserving extraction for P03 content-addressed snapshots."""

from __future__ import annotations

import ast
import hashlib
import html.parser
import io
import json
import os
import shutil
import stat
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from app.core.config import AppConfig
from app.core.errors import RepositoryIngestionError
from app.parsers.registry import GrammarSpec, grammar_for_path, grammar_inventory, parser_for_path


EXTRACTION_VERSION = "extract-v2"
EXTRACTION_ARTIFACTS = ("documents.jsonl", "symbols.jsonl", "relations.jsonl", "repo_map.json", "review.json")
PLAIN_DOCUMENT_SUFFIXES = {".txt", ".text", ".md", ".markdown", ".rst", ".csv", ".tsv", ".tex"}
DOCX_MAX_MEMBERS = 4096
DOCX_MAX_UNCOMPRESSED = 100 * 1024 * 1024
DOCX_MAX_XML = 10 * 1024 * 1024
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    repository_id: str
    snapshot_hash: str
    output_path: Path
    summary: dict[str, int]
    reused: bool


class _VisibleHTML(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "template", "noscript", "svg"}:
            self.hidden_depth += 1
        elif tag.casefold() in {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "template", "noscript", "svg"}:
            self.hidden_depth = max(0, self.hidden_depth - 1)
        elif tag.casefold() in {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)

    def text(self) -> str:
        return "\n".join(line.strip() for line in "".join(self.parts).splitlines() if line.strip())


def _read_snapshot_file(path: Path, source_root: Path, *, max_bytes: int) -> bytes:
    relative = path.relative_to(source_root)
    if any(part in {".", ".."} for part in relative.parts):
        raise ValueError("unsafe_snapshot_path")
    parent = path
    while parent != source_root:
        if parent.is_symlink():
            raise ValueError("symlink_in_snapshot")
        parent = parent.parent
    resolved_root = source_root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError("unsafe_snapshot_path")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not_regular_file")
    if info.st_size > max_bytes:
        raise ValueError("file_size_limit")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        with os.fdopen(descriptor, "rb") as handle:
            return handle.read(max_bytes + 1)
    except Exception:
        raise


def _docx_text(data: bytes, *, max_ratio: int) -> tuple[str, int]:
    with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
        infos = archive.infolist()
        if len(infos) > DOCX_MAX_MEMBERS:
            raise ValueError("docx_member_limit")
        total = 0
        for info in infos:
            total += info.file_size
            if total > DOCX_MAX_UNCOMPRESSED:
                raise ValueError("docx_uncompressed_size_limit")
            if info.file_size and info.file_size / max(info.compress_size, 1) > max_ratio:
                raise ValueError("docx_compression_ratio_limit")
        try:
            info = archive.getinfo("word/document.xml")
        except KeyError as exc:
            raise ValueError("docx_document_missing") from exc
        if info.file_size > DOCX_MAX_XML:
            raise ValueError("docx_xml_size_limit")
        xml_bytes = archive.read(info)
    if b"<!DOCTYPE" in xml_bytes.upper() or b"<!ENTITY" in xml_bytes.upper():
        raise ValueError("docx_xml_unsafe_entities")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    body = root.find(f"{_WORD_NS}body")
    if body is None:
        raise ValueError("docx_body_missing")
    for paragraph in body.iter(f"{_WORD_NS}p"):
        chunks: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD_NS}t" and node.text:
                chunks.append(node.text)
            elif node.tag == f"{_WORD_NS}tab":
                chunks.append("\t")
            elif node.tag == f"{_WORD_NS}br":
                chunks.append("\n")
        text = "".join(chunks).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs), len(paragraphs)


def _pdf_pages(data: bytes) -> list[str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("pdf_dependency_missing") from exc
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted:
        raise ValueError("encrypted_pdf")
    return [page.extract_text() or "" for page in reader.pages]


def _python_symbols(path: str, text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    tree = ast.parse(text, filename=path, type_comments=True)
    symbols: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []

    def visit(
        node: ast.AST,
        scope: tuple[str, ...],
        current_symbol: str | None = None,
        in_class_body: bool = False,
    ) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = (
                "class" if isinstance(node, ast.ClassDef)
                else "method" if in_class_body
                else "async_function" if isinstance(node, ast.AsyncFunctionDef)
                else "function"
            )
            qualified = ".".join((*scope, node.name))
            start, end = getattr(node, "lineno", 1), getattr(node, "end_lineno", getattr(node, "lineno", 1))
            signature = None
            docstring = ast.get_docstring(node, clean=False)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    signature = f"{node.name}{ast.unparse(node.args)}"
                except Exception:
                    signature = node.name
            symbols.append({
                "path": path, "language": "python", "qualified_name": qualified,
                "name": node.name, "kind": kind, "signature": signature,
                "docstring": docstring, "start_line": start, "end_line": end,
                "confidence": "native_ast",
            })
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    label = ast.unparse(base) if hasattr(ast, "unparse") else type(base).__name__
                    relations.append({"path": path, "source": qualified, "target": label, "kind": "inherits", "confidence": "static_approximation"})
            child_scope = (*scope, node.name)
            children_in_class = isinstance(node, ast.ClassDef)
            for child in ast.iter_child_nodes(node):
                visit(
                    child,
                    child_scope,
                    current_symbol if kind == "class" else qualified,
                    children_in_class,
                )
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module or ''}.{name}".strip(".") for name in names]
            symbols.append({
                "path": path, "language": "python", "qualified_name": ".".join(scope),
                "name": ", ".join(names), "kind": "import", "signature": None,
                "docstring": None, "start_line": node.lineno, "end_line": node.lineno,
                "confidence": "native_ast",
            })
        if isinstance(node, ast.Call):
            try:
                target = ast.unparse(node.func)
            except Exception:
                target = type(node.func).__name__
            if current_symbol:
                relations.append({"path": path, "source": current_symbol, "target": target, "kind": "calls", "confidence": "static_approximation"})
        for child in ast.iter_child_nodes(node):
            visit(child, scope, current_symbol, in_class_body)

    visit(tree, ())
    module_doc = ast.get_docstring(tree, clean=False)
    symbols.insert(0, {
        "path": path, "language": "python", "qualified_name": path,
        "name": Path(path).stem, "kind": "module", "signature": None,
        "docstring": module_doc, "start_line": 1, "end_line": max(1, len(text.splitlines())),
        "confidence": "native_ast",
    })
    return symbols, relations, "parsed"


def _tree_sitter_symbols(path: str, text: str, spec: GrammarSpec, parser: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    source = text.encode("utf-8")
    tree = parser.parse(source)
    if tree is None:
        raise ValueError("parser_returned_no_tree")
    symbols: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    syntax_error = tree.root_node.has_error

    def visit(node: Any, scope: tuple[str, ...] = ()) -> None:
        start = node.start_point.row + 1
        end = max(start, node.end_point.row + (1 if node.end_point.column else 0))
        snippet = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        child_scope = scope
        if node.type in spec.symbol_nodes:
            named = node.child_by_field_name("name")
            name = source[named.start_byte:named.end_byte].decode("utf-8", errors="replace") if named else None
            if not name:
                for child in node.named_children:
                    if child.type in {"identifier", "type_identifier", "constant", "operator"}:
                        name = source[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
                        break
            if name:
                qualified_name = ".".join((*scope, name))
                body = node.child_by_field_name("body")
                signature_end = body.start_byte if body else node.start_byte + len(snippet.splitlines()[0].encode("utf-8"))
                signature = source[node.start_byte:signature_end].decode("utf-8", errors="replace").strip()
                signature = " ".join(signature.split())[:1000]
                leading_comment = None
                parent = node.parent
                if parent is not None:
                    prior = [child for child in parent.named_children if child.end_byte <= node.start_byte]
                    if prior:
                        previous = prior[-1]
                        if previous.type in {"comment", "line_comment", "block_comment", "doc_comment"} and node.start_point.row - previous.end_point.row <= 1:
                            leading_comment = source[previous.start_byte:previous.end_byte].decode("utf-8", errors="replace")[:4000]
                symbols.append({
                    "path": path, "language": spec.language, "qualified_name": qualified_name,
                    "name": name, "kind": node.type, "signature": signature or name,
                    "docstring": leading_comment, "start_line": start, "end_line": end,
                    "confidence": "tree_sitter_syntax",
                })
                child_scope = (*scope, name)
        elif node.type in spec.import_nodes:
            symbols.append({
                "path": path, "language": spec.language, "qualified_name": f"{'.'.join(scope) + '.' if scope else ''}import:{start}",
                "name": snippet[:1000], "kind": "import", "signature": None,
                "docstring": None, "start_line": start, "end_line": end,
                "confidence": "tree_sitter_syntax",
            })
        elif node.type in spec.call_nodes:
            target_node = node.child_by_field_name("function")
            if target_node is None:
                target_node = node.child_by_field_name("name")
            if target_node:
                target = source[target_node.start_byte:target_node.end_byte].decode("utf-8", errors="replace")[:500]
                relations.append({"path": path, "source": ".".join(scope) or f"{path}:{start}", "target": target, "kind": "calls", "confidence": "static_approximation"})
        for child in node.named_children:
            visit(child, child_scope)

    visit(tree.root_node)
    return symbols, relations, "syntax_error" if syntax_error else "parsed"


class _JsonlSink:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("w", encoding="utf-8", newline="\n")
        self.count = 0

    def append(self, record: dict[str, Any]) -> None:
        self.handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self.count += 1

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.close()


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _artifact_digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Extraction artifact is missing or invalid")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_verified_extraction(path: Path, repository_id: str, snapshot_hash: str) -> dict[str, Any]:
    coverage_path = path / "coverage.json"
    if path.is_symlink() or coverage_path.is_symlink() or not coverage_path.is_file():
        raise ValueError("Extraction manifest is missing or invalid")
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    if (not isinstance(coverage, dict) or coverage.get("repository_id") != repository_id
            or coverage.get("snapshot_hash") != snapshot_hash
            or coverage.get("extraction_version") != EXTRACTION_VERSION):
        raise ValueError("Extraction identity does not match the snapshot")
    hashes = coverage.get("artifact_sha256")
    if not isinstance(hashes, dict) or any(_artifact_digest(path / name) != hashes.get(name) for name in EXTRACTION_ARTIFACTS):
        raise ValueError("Extraction artifact checksum mismatch")
    if not isinstance(coverage.get("summary"), dict):
        raise ValueError("Extraction summary is invalid")
    return coverage


def extract_snapshot(snapshot_path: str | Path, config: AppConfig) -> ExtractionResult:
    """Extract documents/symbols from one P03 snapshot without executing its content."""
    supplied = Path(snapshot_path).expanduser()
    repository_root = (config.data_dir / "repositories").resolve()
    try:
        resolved_snapshot = supplied.resolve(strict=True)
    except OSError as exc:
        raise RepositoryIngestionError("Repository snapshot is unavailable") from exc
    if not resolved_snapshot.is_relative_to(repository_root) or resolved_snapshot.is_symlink():
        raise RepositoryIngestionError("Snapshot path is outside the managed repository store")
    manifest_path = resolved_snapshot / "manifest.json"
    source_root = resolved_snapshot / "source"
    if manifest_path.is_symlink() or source_root.is_symlink() or not source_root.is_dir():
        raise RepositoryIngestionError("Repository snapshot structure is invalid")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RepositoryIngestionError("Repository snapshot manifest is invalid") from exc
    repository_id = manifest.get("repository_id")
    snapshot_hash = manifest.get("snapshot_hash")
    if not isinstance(repository_id, str) or not isinstance(snapshot_hash, str):
        raise RepositoryIngestionError("Repository snapshot identity is missing")
    if resolved_snapshot.name != snapshot_hash or resolved_snapshot.parent.name != repository_id:
        raise RepositoryIngestionError("Repository snapshot identity does not match its path")

    data_root = config.data_dir.resolve()
    output_root = config.data_dir / "extractions"
    output_root.mkdir(parents=True, exist_ok=True)
    if output_root.is_symlink() or not output_root.resolve().is_relative_to(data_root):
        raise RepositoryIngestionError("Extraction output path is outside the managed data directory")
    repository_output = output_root / repository_id
    repository_output.mkdir(exist_ok=True)
    if repository_output.is_symlink() or not repository_output.resolve().is_relative_to(output_root.resolve()):
        raise RepositoryIngestionError("Extraction output path is outside the managed data directory")
    output_parent = repository_output / snapshot_hash
    output_parent.mkdir(exist_ok=True)
    if output_parent.is_symlink() or not output_parent.resolve().is_relative_to(repository_output.resolve()):
        raise RepositoryIngestionError("Extraction output path is outside the managed data directory")
    destination = output_parent / EXTRACTION_VERSION
    if destination.exists():
        try:
            old = read_verified_extraction(destination, repository_id, snapshot_hash)
            return ExtractionResult(repository_id, snapshot_hash, destination, old["summary"], True)
        except (OSError, ValueError):
            pass

    output_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".extract-staging-", dir=output_parent))
    sinks: list[_JsonlSink] = []
    documents: _JsonlSink | None = None
    symbols: _JsonlSink | None = None
    relations: _JsonlSink | None = None
    review: list[dict[str, Any]] = []
    files_map: list[dict[str, Any]] = []
    language_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    parser_counts: Counter[str] = Counter()
    accepted_entries = [entry for entry in manifest.get("files", []) if entry.get("status") == "accepted"]
    try:
        documents = _JsonlSink(stage / "documents.jsonl")
        sinks.append(documents)
        symbols = _JsonlSink(stage / "symbols.jsonl")
        sinks.append(symbols)
        relations = _JsonlSink(stage / "relations.jsonl")
        sinks.append(relations)
        for entry in manifest.get("files", []):
            relative = entry.get("path")
            if not isinstance(relative, str) or entry.get("status") != "accepted":
                review.append({"path": relative, "status": "not_ingested", "reason": entry.get("reason", entry.get("status", "invalid_manifest_entry"))})
                status_counts["not_ingested"] += 1
                continue
            pure = PurePosixPath(relative)
            if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts) or "\\" in relative:
                review.append({"path": relative, "status": "error", "reason": "unsafe_manifest_path"})
                status_counts["error"] += 1
                continue
            path = source_root.joinpath(*pure.parts)
            try:
                data = _read_snapshot_file(path, source_root, max_bytes=config.max_file_bytes)
                if len(data) > config.max_file_bytes:
                    raise ValueError("file_size_limit")
                expected_hash = entry.get("sha256")
                if not isinstance(expected_hash, str) or hashlib.sha256(data).hexdigest() != expected_hash:
                    raise ValueError("snapshot_hash_mismatch")
            except (OSError, ValueError) as exc:
                reason = str(exc) or "read_error"
                review.append({"path": relative, "status": "error", "reason": reason})
                status_counts["error"] += 1
                continue

            suffix = pure.suffix.casefold()
            parser_name = "raw_text"
            language = "unknown"
            file_documents: list[dict[str, Any]] = []
            file_symbols: list[dict[str, Any]] = []
            file_relations: list[dict[str, Any]] = []
            file_status = "parsed"
            reason: str | None = None
            line_count = 0

            if suffix == ".pdf":
                parser_name = "pypdf"
                language = "document"
                try:
                    pages = _pdf_pages(data)
                    nonempty = [(index, page) for index, page in enumerate(pages, start=1) if page.strip()]
                    if not nonempty:
                        file_status, reason = "review", "empty_or_scanned_pdf"
                    for page_number, page_text in nonempty:
                        file_documents.append({
                            "document_id": f"{relative}#page={page_number}", "path": relative,
                            "format": "pdf", "raw_text": page_text, "search_text": page_text,
                            "page_start": page_number, "page_end": page_number,
                            "line_start": None, "line_end": None,
                            "source_sha256": entry.get("sha256"), "parser": parser_name,
                        })
                except ValueError as exc:
                    known_pdf_errors = {"pdf_dependency_missing", "encrypted_pdf"}
                    value = str(exc)
                    file_status, reason = "review", value if value in known_pdf_errors else "pdf_parse_error"
                except Exception:
                    file_status, reason = "review", "pdf_parse_error"
            elif suffix == ".docx":
                parser_name = "docx_xml"
                language = "document"
                try:
                    text, paragraphs = _docx_text(data, max_ratio=config.max_archive_ratio)
                    if not text.strip():
                        file_status, reason = "review", "empty_docx"
                    else:
                        line_count = len(text.splitlines())
                        file_documents.append({
                            "document_id": relative, "path": relative, "format": "docx",
                            "raw_text": text, "search_text": text, "page_start": None, "page_end": None,
                            "line_start": 1, "line_end": max(1, line_count), "paragraph_count": paragraphs,
                            "source_sha256": entry.get("sha256"), "parser": parser_name,
                        })
                except ValueError as exc:
                    value = str(exc)
                    allowed_docx_errors = {
                        "docx_member_limit", "docx_uncompressed_size_limit", "docx_compression_ratio_limit",
                        "docx_document_missing", "docx_xml_size_limit", "docx_xml_unsafe_entities", "docx_body_missing",
                    }
                    file_status, reason = "review", value if value in allowed_docx_errors else "docx_parse_error"
                except Exception:
                    file_status, reason = "review", "docx_parse_error"
            else:
                try:
                    text = data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    file_status, reason = "review", "unsupported_text_encoding"
                    text = ""
                line_count = len(text.splitlines())
                if suffix in {".html", ".htm"} and text:
                    parser_name, language = "html.parser", "document"
                    html_parser = _VisibleHTML()
                    try:
                        html_parser.feed(text)
                        html_parser.close()
                        search_text = html_parser.text()
                        if not search_text:
                            file_status, reason = "review", "html_has_no_visible_text"
                    except Exception:
                        search_text = text
                        file_status, reason = "review", "html_parse_error"
                else:
                    search_text = text
                spec = grammar_for_path(relative)
                if spec:
                    language = spec.language
                    if suffix in {".json", ".jsonl"}:
                        language = "json"
                    elif spec.language == "python":
                        parser_name = "python_ast"
                        try:
                            file_symbols, file_relations, parse_state = _python_symbols(relative, text)
                            if parse_state != "parsed":
                                file_status = parse_state
                        except SyntaxError:
                            file_status, reason = "syntax_error", "python_syntax_error"
                        except Exception:
                            file_status, reason = "parse_error", "python_parser_error"
                    else:
                        candidate, ts_parser, grammar_error = parser_for_path(relative)
                        if ts_parser is None:
                            parser_name = "raw_text"
                            file_status = "fallback_text"
                            reason = grammar_error or "grammar_unavailable"
                        else:
                            parser_name = f"tree_sitter:{spec.language}"
                            try:
                                file_symbols, file_relations, parse_state = _tree_sitter_symbols(relative, text, candidate or spec, ts_parser)
                                if parse_state == "syntax_error":
                                    file_status, reason = "syntax_error", "tree_sitter_syntax_error"
                            except Exception:
                                file_status, reason = "parse_error", "tree_sitter_parse_error"
                elif suffix not in PLAIN_DOCUMENT_SUFFIXES | {".html", ".htm"}:
                    file_status, reason = "fallback_text", "grammar_not_configured"
                if text:
                    file_documents.append({
                        "document_id": relative, "path": relative,
                        "format": suffix.lstrip(".") or "text", "raw_text": text,
                        "search_text": search_text, "page_start": None, "page_end": None,
                        "line_start": 1 if line_count else None, "line_end": line_count or None,
                        "source_sha256": entry.get("sha256"), "parser": parser_name,
                    })

            for document in file_documents:
                document["status"] = file_status
                documents.append(document)
            for symbol in file_symbols:
                symbols.append(symbol)
            for relation in file_relations:
                relations.append(relation)
            status_counts[file_status] += 1
            parser_counts[parser_name] += 1
            language_counts[language] += 1
            files_map.append({
                "path": relative, "language": language, "parser": parser_name,
                "status": file_status, "line_count": line_count or None,
                "symbols": [symbol["qualified_name"] for symbol in file_symbols],
            })
            if file_status in {"review", "syntax_error", "parse_error", "fallback_text"}:
                review.append({"path": relative, "status": file_status, "reason": reason or file_status, "parser": parser_name})

        summary = {
            "files_total": len(manifest.get("files", [])),
            "files_accepted": len(accepted_entries),
            "documents": documents.count, "symbols": symbols.count, "relations": relations.count,
            "review_items": len(review),
        }
        extraction_manifest = {
            "extraction_version": EXTRACTION_VERSION,
            "repository_id": repository_id,
            "snapshot_hash": snapshot_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "status_counts": dict(sorted(status_counts.items())),
            "language_counts": dict(sorted(language_counts.items())),
            "parser_counts": dict(sorted(parser_counts.items())),
            "grammars": grammar_inventory(),
        }
        for sink in sinks:
            sink.close()
        _atomic_json(stage / "repo_map.json", {"files": files_map, "relations_file": "relations.jsonl"})
        _atomic_json(stage / "review.json", {"items": review})
        extraction_manifest["artifact_sha256"] = {name: _artifact_digest(stage / name) for name in EXTRACTION_ARTIFACTS}
        _atomic_json(stage / "coverage.json", extraction_manifest)
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(stage, destination)
        return ExtractionResult(repository_id, snapshot_hash, destination, summary, False)
    except Exception as exc:
        for sink in sinks:
            sink.close()
        shutil.rmtree(stage, ignore_errors=True)
        if isinstance(exc, RepositoryIngestionError):
            raise
        raise RepositoryIngestionError("Repository content extraction failed") from exc
