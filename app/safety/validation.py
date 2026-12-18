"""Deterministic validation of answer structure and request-local citations."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Literal

from app.models.chat import AnswerCandidate
from app.retrieval.service import Evidence, EvidencePack


AnswerStatus = Literal["answered", "abstained"]
_SAFE_RELATIVE_PATH = re.compile(r"^[^\\\x00]+$")
_NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?:[.,٫٬]\d+)*")
_LIST_NUMBER = re.compile(r"(?m)(?<!\w)\d+[.)](?=\s)")
_NUMBER_UNIT = re.compile(
    r"^\s*(%|percent(?:age)?|seconds?|secs?|s|milliseconds?|ms|minutes?|mins?|hours?|h|"
    r"bytes?|[KMG]i?B|بایت|ثانیه|میلی\s?ثانیه|دقیقه|ساعت|کیلوبایت|مگابایت|گیگابایت|درصد)(?!\w)",
    re.IGNORECASE,
)
_BYTE_ASSIGNMENT_KEY = re.compile(r"\b(?:bytes|[A-Za-z_]\w*_bytes)[ \t]*=[ \t]*$")
_ASSIGNMENT_VALUE_END = re.compile(r"^[ \t]*(?:$|[\r\n#,;)\]}])")
_INLINE_LITERAL = re.compile(r"`([^`]+)`")
_ANSWER_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|[\u0600-\u06ff]{2,}")
_GENERIC_WORDS = {
    "the", "and", "or", "is", "are", "was", "were", "do", "does", "did", "what", "which",
    "how", "when", "where", "why", "for", "with", "from", "this", "that", "these", "those",
    "در", "به", "از", "که", "و", "یا", "این", "آن", "برای", "چه", "کدام", "چگونه", "چطور",
    "است", "هست", "هستند", "می", "شود", "شده", "را", "یک", "هم", "هر", "های", "ها",
}
_NUMERIC_QUESTION = re.compile(
    r"\b(?:number|numeric|score|metric|latency|p\d{2}|rate|percentage|percent|how many|how much|weight|weighted|what value|which value)\b"
    r"|چند|چقدر|مقدار|امتیاز|معیار|تأخیر|تاخیر|درصد|وزن|چه عدد",
    re.IGNORECASE,
)
_COMMAND_QUESTION = re.compile(r"\b(?:command|invocation)\b|\bcommands?\b|دستور|فرمان", re.IGNORECASE)
_COMMAND_WORD = re.compile(r"--[A-Za-z][A-Za-z0-9_-]*|[A-Za-z][A-Za-z0-9_.-]*")
_PYTHON_CALL = re.compile(r"(?:return\s+)?[A-Za-z_][\w.]*\([^\n]*\)")


def localized_abstention(question: str) -> str:
    """Return a fixed abstention in the dominant language of the question."""
    if _is_persian_question(question):
        return "در منابع مخزن شواهد کافی برای پاسخ به این پرسش پیدا نشد."
    return "The repository does not provide enough evidence to answer this question."


def localized_validation_failure(question: str) -> str:
    """Distinguish a rejected model response from retrieval finding no evidence."""
    if _is_persian_question(question):
        return "پاسخ مدل پس از بررسی ساختار و استناد تأیید نشد. پرسش را کوتاه‌تر یا به چند بخش تقسیم کنید."
    return "The model response did not pass structure and citation checks. Try a shorter question or split it into parts."


def _is_persian_question(question: str) -> bool:
    language_text = re.sub(r"`[^`]*`", " ", question)
    language_text = re.sub(r"\b[A-Za-z0-9_./-]+\b", " ", language_text)
    persian_count = len(re.findall(r"[\u0600-\u06ff]", language_text))
    latin_count = len(re.findall(r"[A-Za-z]", language_text))
    return persian_count > latin_count


def _canonical_number(value: str) -> str:
    normalized_digits = "".join(
        str(unicodedata.digit(char)) if char.isdigit() else char
        for char in value
    ).replace("٫", ".").replace("٬", "")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", normalized_digits):
        normalized_digits = normalized_digits.replace(",", "")
    else:
        normalized_digits = normalized_digits.replace(",", ".")
    try:
        return format(float(normalized_digits), ".12g")
    except ValueError:
        return normalized_digits


def _unsupported_answer_numbers(answer: str, cited_text: str) -> bool:
    answer_without_list_markers = _LIST_NUMBER.sub(" ", answer)

    def claims(text: str, *, source: bool = False) -> list[tuple[str, str | None]]:
        found = []
        for match in _NUMBER_PATTERN.finditer(text):
            suffix = text[match.end():]
            unit_match = _NUMBER_UNIT.match(suffix)
            unit = unit_match.group(1).casefold().replace(" ", "") if unit_match else None
            if unit is None and re.match(r"\w", suffix):
                continue  # A numeric prefix in an identifier is not a quantity.
            if unit in {"byte", "bytes", "بایت"} or (
                unit is None and source and _ASSIGNMENT_VALUE_END.match(suffix)
                and _BYTE_ASSIGNMENT_KEY.search(text[:match.start()])
            ):
                unit = "bytes"
            found.append((_canonical_number(match.group(0)), unit))
        return found

    cited_claims = claims(cited_text, source=True)
    cited_numbers = {number for number, _unit in cited_claims}
    cited_number_units = set(cited_claims)
    for number, unit in claims(answer_without_list_markers):
        if unit is not None and (number, unit) not in cited_number_units:
            return True
        if unit is None and number not in cited_numbers:
            return True
    return False


def _unsupported_inline_literals(answer: str, cited_text: str, question: str = "") -> bool:
    def normalize(value: str) -> str:
        return re.sub(r"[`'\"]", "", value).casefold()

    source = normalize(cited_text)
    question_literals: set[str] = set()
    for literal in _INLINE_LITERAL.findall(question):
        question_literals.add(normalize(literal))
        # A question may name a file by its repository-relative path while a
        # concise answer refers to that same file by its basename.
        normalized_path = literal.replace("\\", "/")
        if "/" in normalized_path:
            question_literals.add(normalize(normalized_path.rsplit("/", 1)[-1]))
    return any(
        normalize(literal) not in source and normalize(literal) not in question_literals
        for literal in _INLINE_LITERAL.findall(answer)
    )


def _is_nonresponsive(answer: str, question: str) -> bool:
    def normalized_words(text: str) -> set[str]:
        # Persian question and answer can differ only by a zero-width joiner.
        # Remove formatting marks before the exact-repeat check to catch that
        # case without rejecting answers that merely share topic vocabulary.
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
        return {
            word.casefold() for word in _ANSWER_WORD.findall(normalized)
            if len(word) > 2 and word.casefold() not in _GENERIC_WORDS
        }

    answer_words = normalized_words(answer)
    if len(answer_words) < 2:
        return False
    question_words = normalized_words(question)
    return answer_words <= question_words


def _normalized_turn(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", normalized).strip().casefold()

def _echoes_prior_turn(answer: str, prior_user_messages: tuple[str, ...]) -> bool:
    """Detect an answer that copies a previous user turn instead of answering."""
    answer_key = _normalized_turn(answer)
    if len(answer_key) < 12:
        return False
    for message in prior_user_messages:
        if not isinstance(message, str):
            continue
        message_key = _normalized_turn(message)
        if len(message_key) < 12:
            continue
        if answer_key == message_key or answer_key in message_key or message_key in answer_key:
            return True
    return False


def bind_exact_command_citation(candidate: AnswerCandidate, evidence_pack: EvidencePack) -> AnswerCandidate:
    """Bind a bare exact command to its request evidence when the text matches verbatim."""
    if (
        not isinstance(candidate, AnswerCandidate)
        or not isinstance(evidence_pack, EvidencePack)
        or candidate.insufficient_evidence is True
        or not isinstance(candidate.answer, str)
        or not _COMMAND_QUESTION.search(evidence_pack.query)
    ):
        return candidate
    command = candidate.answer.strip().strip("`'\" .,;:")
    command = command.replace("`", "").replace("'", "").replace('"', "")
    if not re.fullmatch(r"[A-Za-z0-9_./:+@=-]+(?:\s+[A-Za-z0-9_./:+@=-]+){1,8}", command):
        return candidate
    normalized_command = " ".join(command.casefold().split())
    for item in evidence_pack.evidence:
        source = " ".join(item.excerpt.casefold().split())
        if normalized_command in source:
            if candidate.citations == (item.chunk_id,) and candidate.insufficient_evidence is False:
                return candidate
            return replace(candidate, citations=(item.chunk_id,), insufficient_evidence=False)
    return candidate


def _item_support_text(item: Evidence) -> str:
    """Text a citation can support: excerpt plus the exact path and symbol it names."""
    text = item.excerpt + "\n" + item.path
    if item.symbol:
        text += "\n" + item.symbol
    return text


def bind_inline_literal_citations(candidate: AnswerCandidate, evidence_pack: EvidencePack) -> AnswerCandidate:
    """Add request evidence containing exact inline code literals in an answer."""
    if (
        not isinstance(candidate, AnswerCandidate)
        or not isinstance(evidence_pack, EvidencePack)
        or candidate.insufficient_evidence is True
        or not isinstance(candidate.answer, str)
        or not isinstance(candidate.citations, tuple)
        or not candidate.citations
    ):
        return candidate
    known = {item.chunk_id: item for item in evidence_pack.evidence}
    if any(citation not in known for citation in candidate.citations):
        return candidate

    def normalize(value: str) -> str:
        return re.sub(r"[`'\"]", "", value).casefold()

    def item_text(item: Evidence) -> str:
        return _item_support_text(item)

    cited_text = "\n".join(item_text(known[citation]) for citation in candidate.citations)
    citation_ids = list(candidate.citations)
    for literal in _INLINE_LITERAL.findall(candidate.answer):
        if normalize(literal) in normalize(cited_text):
            continue
        match = next(
            (item for item in evidence_pack.evidence if normalize(literal) in normalize(item_text(item))),
            None,
        )
        if match is not None:
            citation_ids.append(match.chunk_id)
            cited_text += "\n" + item_text(match)
    if tuple(dict.fromkeys(citation_ids)) == candidate.citations:
        return candidate
    return replace(candidate, citations=tuple(dict.fromkeys(citation_ids)))


def _command_claim_supported(answer: str, cited_text: str) -> bool:
    statement = answer.strip().strip("`'\" .")
    literals = _INLINE_LITERAL.findall(answer)
    if _PYTHON_CALL.fullmatch(statement):
        return False
    if literals and all(_PYTHON_CALL.fullmatch(literal.strip()) for literal in literals):
        return False
    answer = _INLINE_LITERAL.sub(
        lambda match: " " if _PYTHON_CALL.fullmatch(match[1].strip()) else match[0], answer
    )
    words = _COMMAND_WORD.findall(answer)
    if not words:
        return False
    normalized_source = " ".join(cited_text.casefold().split())
    return any(
        " ".join(words[start:end]).casefold() in normalized_source
        for start in range(len(words))
        for end in range(start + 2, len(words) + 1)
    )


@dataclass(frozen=True, slots=True)
class CitationReference:
    """Trusted citation metadata copied from one request's retrieved evidence."""

    source_id: str
    chunk_id: str
    repo_hash: str
    path: str
    symbol: str | None
    line_start: int | None
    line_end: int | None
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class ValidatedAnswer:
    """Public answer contract; never carries raw model text or hidden reasoning."""

    answer: str
    status: AnswerStatus
    citations: tuple[CitationReference, ...]
    uncertainty: str | bool | None
    clarification: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationResult:
    accepted: bool
    response: ValidatedAnswer | None
    errors: tuple[str, ...]


def _valid_span(start: int | None, end: int | None) -> bool:
    if start is None and end is None:
        return True
    return (
        isinstance(start, int) and not isinstance(start, bool) and start >= 1
        and isinstance(end, int) and not isinstance(end, bool) and end >= start
    )


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_evidence_path(path: str) -> bool:
    if not path or not _SAFE_RELATIVE_PATH.fullmatch(path):
        return False
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


def validate_candidate(
    candidate: AnswerCandidate,
    evidence_pack: EvidencePack,
    *,
    prior_user_messages: tuple[str, ...] = (),
) -> ValidationResult:
    """Validate schema and provenance against exactly one EvidencePack.

    Citation checks establish request-local provenance and span consistency, not
    semantic entailment. Whether cited text truly supports every claim needs
    separate evaluation or human review.
    """
    errors: list[str] = []
    if not isinstance(candidate, AnswerCandidate):
        return ValidationResult(False, None, ("invalid_candidate_type",))
    if candidate.parse_error:
        errors.append("invalid_candidate_schema")
    if not isinstance(candidate.answer, str) or not candidate.answer.strip():
        errors.append("empty_answer")
    citations_input = candidate.citations
    if not isinstance(citations_input, tuple) or any(
        not isinstance(item, str) or not item.strip() for item in citations_input
    ):
        errors.append("invalid_citations_schema")
        citations_input = ()
    if (
        isinstance(citations_input, tuple)
        and len(set(citations_input)) != len(citations_input)
    ):
        errors.append("duplicate_citation")
    if not isinstance(candidate.insufficient_evidence, bool):
        errors.append("invalid_status_schema")
    if candidate.uncertainty is not None and not isinstance(candidate.uncertainty, (str, bool)):
        errors.append("invalid_uncertainty_schema")
    if not isinstance(evidence_pack, EvidencePack) or not evidence_pack.repo_hash:
        return ValidationResult(False, None, tuple(errors + ["invalid_evidence_pack"]))

    evidence_by_id = {}
    for item in evidence_pack.evidence:
        if (
            not isinstance(item, Evidence)
            or not isinstance(item.chunk_id, str) or not item.chunk_id
            or not isinstance(item.source_id, str) or not item.source_id
            or item.repo_hash != evidence_pack.repo_hash
            or not isinstance(item.path, str) or not _valid_evidence_path(item.path)
            or not _valid_span(item.line_start, item.line_end)
            or not _valid_span(item.page_start, item.page_end)
            or not isinstance(item.excerpt, str) or not item.excerpt.strip()
            or not _finite_number(item.score)
            or not isinstance(item.score_metadata, dict)
            or any(not isinstance(key, str) or not _finite_number(value) for key, value in item.score_metadata.items())
        ):
            errors.append("invalid_evidence_provenance")
            continue
        if item.chunk_id in evidence_by_id:
            errors.append("duplicate_evidence_id")
            continue
        evidence_by_id[item.chunk_id] = item

    abstained = candidate.insufficient_evidence is True
    if not abstained and not citations_input:
        errors.append("missing_citation")
    if abstained and citations_input:
        errors.append("abstention_has_citations")

    citations: list[CitationReference] = []
    cited_evidence: list[Evidence] = []
    for citation_id in citations_input:
        item = evidence_by_id.get(citation_id)
        if item is None:
            errors.append("citation_not_in_request_evidence")
            continue
        cited_evidence.append(item)
        citations.append(CitationReference(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            repo_hash=item.repo_hash,
            path=item.path,
            symbol=item.symbol,
            line_start=item.line_start,
            line_end=item.line_end,
            page_start=item.page_start,
            page_end=item.page_end,
        ))

    if not errors and not abstained:
        cited_text = "\n".join(_item_support_text(item) for item in cited_evidence)
        if _NUMERIC_QUESTION.search(evidence_pack.query) and _unsupported_answer_numbers(candidate.answer, cited_text):
            errors.append("unsupported_numeric_claim")
        if _COMMAND_QUESTION.search(evidence_pack.query) and not _command_claim_supported(candidate.answer, cited_text):
            errors.append("unsupported_command_claim")
        if _unsupported_inline_literals(candidate.answer, cited_text, evidence_pack.query):
            errors.append("unsupported_literal_claim")
        if not _COMMAND_QUESTION.search(evidence_pack.query) and _is_nonresponsive(candidate.answer, evidence_pack.query):
            errors.append("nonresponsive_answer")
        if _echoes_prior_turn(candidate.answer, prior_user_messages):
            errors.append("echoes_prior_turn")

    if errors:
        return ValidationResult(False, None, tuple(dict.fromkeys(errors)))
    return ValidationResult(True, ValidatedAnswer(
        answer=localized_abstention(evidence_pack.query) if abstained else candidate.answer.strip(),
        status="abstained" if abstained else "answered",
        citations=tuple(citations),
        uncertainty=candidate.uncertainty,
    ), ())
