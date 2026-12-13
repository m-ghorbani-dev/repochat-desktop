"""Evidence gate, bounded repair and fail-closed public answer handoff."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable

from app.models.chat import (
    AnswerCandidate,
    GenerationEvent,
    GenerationRequest,
    collapse_repetitions,
    strip_question_echo,
)
from app.retrieval.service import EvidencePack
from app.safety.validation import (
    ValidationResult,
    ValidatedAnswer,
    bind_exact_command_citation,
    bind_inline_literal_citations,
    localized_abstention,
    localized_validation_failure,
    validate_candidate,
)


@dataclass(frozen=True, slots=True)
class SafetyOutcome:
    response: ValidatedAnswer
    attempts: int
    validation_errors: tuple[str, ...] = ()
    reason_code: str | None = None


RepairCallback = Callable[[AnswerCandidate, tuple[str, ...], EvidencePack], AnswerCandidate]


def _without_repetition_loops(candidate: AnswerCandidate, question: str | None = None) -> AnswerCandidate:
    if candidate.parse_error or not candidate.answer:
        return candidate
    cleaned = collapse_repetitions(candidate.answer)
    if question:
        cleaned = strip_question_echo(cleaned, question)
    if cleaned == candidate.answer:
        return candidate
    return replace(candidate, answer=cleaned)


def validate_or_repair(
    candidate: AnswerCandidate,
    evidence_pack: EvidencePack,
    *,
    repair: RepairCallback | None = None,
    prior_user_messages: tuple[str, ...] = (),
) -> SafetyOutcome:
    """Gate a candidate; attempt at most one repair, then return a safe abstention."""
    if evidence_pack.insufficient_evidence or not evidence_pack.evidence:
        return SafetyOutcome(_abstention(localized_abstention(evidence_pack.query)), attempts=0)

    candidate = _without_repetition_loops(candidate, evidence_pack.query)
    candidate = bind_exact_command_citation(candidate, evidence_pack)
    candidate = bind_inline_literal_citations(candidate, evidence_pack)
    result = validate_candidate(candidate, evidence_pack, prior_user_messages=prior_user_messages)
    if result.accepted:
        return SafetyOutcome(result.response, attempts=1)

    errors = result.errors
    if repair is not None:
        try:
            repaired = _without_repetition_loops(repair(candidate, errors, evidence_pack), evidence_pack.query)
            repaired = bind_exact_command_citation(repaired, evidence_pack)
            repaired = bind_inline_literal_citations(repaired, evidence_pack)
            repaired_result = validate_candidate(
                repaired, evidence_pack, prior_user_messages=prior_user_messages,
            )
        except Exception:
            repaired_result = ValidationResult(False, None, ("repair_failed",))
        if repaired_result.accepted:
            return SafetyOutcome(repaired_result.response, attempts=2)
        errors = repaired_result.errors

    return SafetyOutcome(
        _abstention(localized_validation_failure(evidence_pack.query)),
        attempts=2 if repair is not None else 1,
        validation_errors=errors,
        reason_code="validation_failed",
    )


def generate_validated(
    generate: Callable[[GenerationRequest], Iterable[GenerationEvent]],
    request: GenerationRequest,
    *,
    repair: RepairCallback | None = None,
) -> SafetyOutcome:
    """Consume raw model events internally and return only a gated public answer."""
    candidate = None
    failure_code = "generation_failed"
    try:
        for event in generate(request):
            if event.type == "complete" and event.candidate is not None:
                candidate = event.candidate
                break
            if event.type in {"failed", "cancelled"}:
                failure_code = event.error_code or event.type
                break
    except Exception:
        candidate = None
    if candidate is None:
        return SafetyOutcome(
            _abstention(localized_abstention(request.question)), attempts=0,
            reason_code=failure_code,
        )
    prior_user_messages = tuple(
        item.get("content") for item in request.selected_history
        if item.get("role") == "user" and isinstance(item.get("content"), str)
    )
    return validate_or_repair(
        candidate, request.evidence_pack, repair=repair, prior_user_messages=prior_user_messages,
    )


def _abstention(message: str) -> ValidatedAnswer:
    return ValidatedAnswer(answer=message, status="abstained", citations=(), uncertainty=None)
