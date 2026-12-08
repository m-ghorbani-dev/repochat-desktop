"""Replay saved assessment evidence through the current local answer workflow.

This runner deliberately skips repository ingestion and indexing. It reuses the
retrieved excerpts stored in an earlier assessment JSONL file so prompt and
generation changes can be compared without rerunning P05 or retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict) or not isinstance(value.get("question"), str):
            raise ValueError(f"Invalid assessment row at line {number}")
        if not isinstance(value.get("retrieved_evidence"), list):
            raise ValueError(f"Missing saved evidence at line {number}")
        if not isinstance(value.get("expected_evidence"), list):
            raise ValueError(f"Missing answer rubric at line {number}")
        rows.append(value)
    if not rows:
        raise ValueError("Input JSONL contains no assessment rows")
    hashes = {
        item.get("repo_hash")
        for row in rows
        for item in row["retrieved_evidence"]
        if isinstance(item.get("repo_hash"), str)
    }
    if len(hashes) != 1:
        raise ValueError("Saved evidence must identify exactly one repository snapshot")
    return rows


def _matches_reference(citation: dict[str, Any], reference: dict[str, Any]) -> bool:
    if citation.get("path") != reference.get("path"):
        return False
    expected_start = reference.get("line_start")
    expected_end = reference.get("line_end")
    actual_start = citation.get("line_start")
    actual_end = citation.get("line_end")
    if expected_start is None or actual_start is None:
        return True
    expected_end = expected_start if expected_end is None else expected_end
    actual_end = actual_start if actual_end is None else actual_end
    return actual_start <= expected_end and expected_start <= actual_end


def _strict_schema_valid(raw_text: str, parse_error: str | None) -> bool:
    if parse_error is not None:
        return False
    try:
        value = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return False
    return (
        isinstance(value, dict)
        and set(value) == {"answer", "citations", "is_answerable"}
        and isinstance(value.get("answer"), str)
        and bool(value["answer"].strip())
        and len(value["answer"]) <= 1400
        and isinstance(value.get("citations"), list)
        and all(type(item) is int and item >= 1 for item in value["citations"])
        and isinstance(value.get("is_answerable"), bool)
    )


class _NoopLogitsProcessor:
    """Assessment-only control that leaves model token scores unchanged."""

    def reset(self) -> None:
        return None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Prior assessment JSONL with retrieved_evidence")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL output path; existing files are not overwritten")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models" / "Qwen3-1.7B-4bit")
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--unconstrained-baseline", action="store_true",
        help="Assessment control only: use the same prompt without Outlines token constraints.",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()
    if not input_path.is_file() or not model_path.is_dir():
        parser.error("The saved assessment JSONL and local model directory must exist")
    if output_path.exists():
        parser.error("Output file already exists; choose a new path")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Token budgets must be positive")

    try:
        rows = _load_rows(input_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(f"Saved assessment JSONL is invalid: {exc}")
    repo_hash = next(
        item["repo_hash"] for row in rows for item in row["retrieved_evidence"]
        if isinstance(item.get("repo_hash"), str)
    )

    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from app.core.config import load_config
    from app.models.chat import TransformersBackend
    from app.retrieval.service import Evidence, EvidencePack
    from app.ui.repoc_dashboard.runtime import RepoChatRuntime
    from app.workflows.engine import WorkflowEngine, WorkflowRequest

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    evaluated: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="repochat-evidence-replay-") as temporary_data:
        environment = {
            **os.environ,
            "REPOCHAT_DATA_DIR": temporary_data,
            "REPOCHAT_ANSWER_MODEL_PATH": str(model_path),
        }
        config = load_config(environ=environment)
        runtime = RepoChatRuntime(config, embedding_device="cpu")
        if args.unconstrained_baseline:
            def make_unconstrained_backend(model_config):
                backend = TransformersBackend(model_config)
                backend._get_structured_logits_processor = lambda: _NoopLogitsProcessor()
                return backend

            runtime.model_slots.backend_factory = make_unconstrained_backend
        original_model_for = runtime.model_slots.model_for

        def model_for(slot: str) -> Any:
            model = original_model_for(slot)
            model.config = replace(
                model.config,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
            )
            return model

        runtime.model_slots.model_for = model_for
        original_stream = runtime.model_slots.stream

        try:
            with output_path.open("x", encoding="utf-8") as output_handle:
                for number, source_row in enumerate(rows, start=1):
                    evidence: list[Evidence] = []
                    for item in source_row["retrieved_evidence"]:
                        score_metadata = item.get("score_metadata") or {}
                        evidence.append(Evidence(
                            source_id=str(item.get("source_id") or item["path"]),
                            chunk_id=str(item["chunk_id"]),
                            repo_hash=str(item["repo_hash"]),
                            path=str(item["path"]),
                            symbol=item.get("symbol"),
                            line_start=item.get("line_start"),
                            line_end=item.get("line_end"),
                            page_start=item.get("page_start"),
                            page_end=item.get("page_end"),
                            excerpt=str(item.get("excerpt", "")),
                            score=float(item.get("score", 0.0)),
                            score_metadata={key: float(value) for key, value in score_metadata.items()},
                        ))
                    pack = EvidencePack(
                        query=source_row["question"],
                        route=source_row.get("retrieval_route", "semantic"),
                        repo_hash=repo_hash,
                        evidence=tuple(evidence),
                        insufficient_evidence=bool(source_row.get("retrieval_insufficient_evidence", False)),
                    )
                    current_candidates: list[dict[str, Any]] = []

                    def capture_stream(request, *stream_args, **stream_kwargs):
                        for event in original_stream(request, *stream_args, **stream_kwargs):
                            candidate = event.candidate
                            if event.type == "complete" and candidate is not None:
                                current_candidates.append({
                                    "repair_errors": list(request.repair_errors),
                                    "answer": candidate.answer,
                                    "citations": list(candidate.citations),
                                    "insufficient_evidence": candidate.insufficient_evidence,
                                    "parse_error": candidate.parse_error,
                                    "strict_schema_valid": _strict_schema_valid(candidate.raw_text, candidate.parse_error),
                                })
                            yield event

                    runtime.model_slots.stream = capture_stream
                    session = runtime.create_session(repo_hash=repo_hash, title=str(source_row.get("case_id", "replay")))
                    request = WorkflowRequest(
                        session_id=session.session_id,
                        repo_hash=repo_hash,
                        question=source_row["question"],
                        prompt_mode="auto",
                        prefetch=pack,
                        prefetch_query_hash=WorkflowEngine._query_hash(source_row["question"]),
                    )
                    case_started = time.perf_counter()
                    response = None
                    try:
                        job_id = runtime.engine.submit(request)
                        result = runtime.engine.result(job_id, timeout=args.timeout)
                        response = result.response
                        citations = [asdict(item) for item in response.citations] if response else []
                        response_status = response.status if response else None
                        answer = response.answer if response else None
                        job_status = result.status
                        error_code = result.error_code
                    except Exception as exc:
                        citations = []
                        response_status = None
                        answer = None
                        job_status = "failed"
                        error_code = type(exc).__name__
                    runtime.model_slots.stream = original_stream

                    matched_expected_refs = [
                        reference for reference in source_row["expected_evidence"]
                        if any(_matches_reference(citation, reference) for citation in citations)
                    ]
                    output_row = {
                        "case_id": source_row.get("case_id"),
                        "split": source_row.get("split"),
                        "category": source_row.get("category"),
                        "language": source_row.get("language"),
                        "question": source_row["question"],
                        "answerable": source_row.get("answerable"),
                        "out_of_scope": source_row.get("out_of_scope"),
                        "expected_answer_facts": source_row.get("expected_answer_facts", []),
                        "expected_evidence": source_row["expected_evidence"],
                        "retrieval_metrics": source_row.get("retrieval_metrics"),
                        "retrieved_evidence": source_row["retrieved_evidence"],
                        "retrieval_insufficient_evidence": pack.insufficient_evidence,
                        "prompt_version": WorkflowEngine.PROMPT_VERSION,
                        "structured_generation_enabled": not args.unconstrained_baseline,
                        "job_status": job_status,
                        "error_code": error_code,
                        "response_status": response_status,
                        "answer": answer,
                        "citations": citations,
                        "citation_binding_valid": response is not None and all(
                            citation.get("chunk_id") in {item.chunk_id for item in pack.evidence}
                            for citation in citations
                        ),
                        "expected_references_cited": len(matched_expected_refs),
                        "model_candidates": current_candidates,
                        "first_attempt_schema_valid": (
                            current_candidates[0]["strict_schema_valid"] if current_candidates else None
                        ),
                        "final_attempt_schema_valid": (
                            current_candidates[-1]["strict_schema_valid"] if current_candidates else None
                        ),
                        "case_latency_ms": round((time.perf_counter() - case_started) * 1000, 2),
                    }
                    evaluated.append(output_row)
                    output_handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                    output_handle.flush()
                    print(
                        f"[{number}/{len(rows)}] {output_row['case_id']}: "
                        f"{response_status or job_status}; candidates={len(current_candidates)}",
                        flush=True,
                    )
        finally:
            runtime.model_slots.stream = original_stream
            runtime.close()

    candidates = [candidate for row in evaluated for candidate in row["model_candidates"]]
    final_candidates = [row["model_candidates"][-1] for row in evaluated if row["model_candidates"]]
    answerable_rows = [row for row in evaluated if row.get("answerable") is True]
    expected_ref_total = sum(len(row.get("expected_evidence", [])) for row in answerable_rows)
    expected_ref_cited = sum(row["expected_references_cited"] for row in answerable_rows)
    summary = {
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_jsonl": str(input_path),
        "source_sha256": _sha256(input_path),
        "model_path": str(model_path),
        "model_id": config.answer_model_id,
        "repo_hash": repo_hash,
        "prompt_version": WorkflowEngine.PROMPT_VERSION,
        "structured_generation_enabled": not args.unconstrained_baseline,
        "token_budget": {"max_input_tokens": args.max_input_tokens, "max_new_tokens": args.max_new_tokens},
        "cases": len(evaluated),
        "generated_candidates": len(candidates),
        "strict_json_schema_valid": sum(bool(item["strict_schema_valid"]) for item in candidates),
        "strict_json_schema_valid_rate": (
            round(sum(bool(item["strict_schema_valid"]) for item in candidates) / len(candidates), 4)
            if candidates else None
        ),
        "final_attempt_schema_valid_count": sum(bool(item["strict_schema_valid"]) for item in final_candidates),
        "final_attempt_schema_valid_rate": (
            round(sum(bool(item["strict_schema_valid"]) for item in final_candidates) / len(final_candidates), 4)
            if final_candidates else None
        ),
        "answerable_cases": len(answerable_rows),
        "answerable_cases_with_answer": sum(row.get("response_status") == "answered" for row in answerable_rows),
        "answerable_case_expected_evidence_refs": expected_ref_total,
        "expected_evidence_refs_cited": expected_ref_cited,
        "expected_evidence_citation_recall": (
            round(expected_ref_cited / expected_ref_total, 4) if expected_ref_total else None
        ),
        "answer_quality": "manual review required against expected_answer_facts and retrieved_evidence",
        "verifier_false_rejection": "manual adjudication required; an abstention alone does not prove a verifier false rejection",
        "notes": [
            "P05 and retrieval were not rerun; the exact saved retrieved_evidence was supplied through WorkflowRequest.prefetch.",
            "Expected-evidence citation recall is a source-reference proxy, not claim-level citation recall.",
            "The script does not claim answer-accuracy or false-rejection targets without manual review.",
        ],
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
