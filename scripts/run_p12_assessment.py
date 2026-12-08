"""Run the Persian-RAG assignment cases through RepoChat's local workflow.

This runner is intentionally offline. It places the imported repository, its
index, and workflow database under a caller-selected temporary data directory;
it never uses the owner's normal ``data/`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import sys
import time
from dataclasses import replace
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_DATASET = PROJECT_ROOT / "docs" / "evaluation" / "persian_rag_assessment_v4.json"
DEFAULT_ARCHIVE = PROJECT_ROOT / "persian-rag-main.zip"
DEFAULT_DATA_DIR = Path("/tmp/repochat-p12-assessment-data")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "docs" / "evaluation" / "results"
DEFAULT_ANSWER_MODEL_ID = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
DEFAULT_ANSWER_MODEL_PATH = PROJECT_ROOT / "models" / "Qwen3-1.7B-4bit"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_answer_model(model_path: Path | None, model_id: str | None) -> tuple[Path, str]:
    """Resolve a local checkpoint and truthful cache/metadata identity."""
    selected_path = (model_path or DEFAULT_ANSWER_MODEL_PATH).expanduser().resolve()
    selected_id = model_id.strip() if model_id else ""
    if not selected_id:
        info_path = selected_path / "MODEL_INFO.txt"
        try:
            info_lines = info_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            info_lines = []
        for line in info_lines:
            key, separator, value = line.partition(":")
            if separator and key.strip().casefold() == "model repository":
                selected_id = value.strip()
                break
    if not selected_id:
        selected_id = (
            DEFAULT_ANSWER_MODEL_ID
            if selected_path == DEFAULT_ANSWER_MODEL_PATH.resolve()
            else selected_path.name
        )
    if not selected_id:
        raise ValueError("Answer model identity must not be empty")
    return selected_path, selected_id


def _resolve_embedding_device(selection: str) -> str | None:
    """Map the runner's explicit device choice to SentenceTransformer's API."""
    if selection == "auto":
        return None
    if selection in {"cpu", "cuda"}:
        return selection
    raise ValueError("Embedding device must be one of: auto, cpu, cuda")


def _limit_generation_budgets(runtime: Any, *, max_input_tokens: int, max_new_tokens: int) -> None:
    """Apply assessment-only token budgets to lazily created local slot models."""
    original_model_for = runtime.model_slots.model_for

    def model_for(slot: str) -> Any:
        model = original_model_for(slot)
        model.config = replace(
            model.config,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
        return model

    runtime.model_slots.model_for = model_for


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rss_snapshot() -> dict[str, float | None]:
    current: float | None = None
    high_water: float | None = None
    status = Path("/proc/self/status")
    try:
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                current = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("VmHWM:"):
                high_water = round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    if high_water is None:
        # Linux reports ru_maxrss in KiB; macOS reports bytes.
        factor = 1024 if sys.platform.startswith("linux") else 1024 * 1024
        high_water = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / factor, 1)
    return {"rss_mb": current, "process_peak_rss_mb": high_water}


def _matches_reference(item: dict[str, Any], reference: dict[str, Any]) -> bool:
    if item.get("path") != reference.get("path"):
        return False
    expected_start = reference.get("line_start")
    expected_end = reference.get("line_end")
    actual_start = item.get("line_start")
    actual_end = item.get("line_end")
    if expected_start is None or actual_start is None:
        return True
    if expected_end is None:
        expected_end = expected_start
    if actual_end is None:
        actual_end = actual_start
    return actual_start <= expected_end and expected_start <= actual_end


def _retrieval_metrics(
    evidence: list[dict[str, Any]], references: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not references:
        return None
    ranks: list[int | None] = []
    for reference in references:
        rank = next((index for index, item in enumerate(evidence, start=1) if _matches_reference(item, reference)), None)
        ranks.append(rank)
    found = sum(rank is not None for rank in ranks)
    first = min((rank for rank in ranks if rank is not None), default=None)
    return {
        "expected_reference_count": len(references),
        "matched_reference_count": found,
        "recall_at_5": round(found / len(references), 4),
        "hit_at_1": int(first == 1),
        "hit_at_3": int(first is not None and first <= 3),
        "hit_at_5": int(first is not None and first <= 5),
        "mrr_at_5": round(1.0 / first, 4) if first is not None and first <= 5 else 0.0,
        "reference_ranks": ranks,
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)

    def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
        scored = [item["retrieval_metrics"] for item in items if item.get("retrieval_metrics") is not None]
        answered = [item for item in items if item.get("response_status") is not None]
        expected_abstentions = [item for item in answered if not item["answerable"]]
        predicted_abstentions = [item for item in answered if item["response_status"] == "abstained"]
        correct_abstentions = [item for item in expected_abstentions if item["response_status"] == "abstained"]
        structurally_checked = [item for item in answered if item.get("citation_binding_valid") is not None]
        valid_binding = sum(bool(item["citation_binding_valid"]) for item in structurally_checked)
        citation_answerable = [item for item in answered if item["answerable"] and item["response_status"] == "answered"]
        return {
            "cases": len(items),
            "case_errors": sum("case_error" in item or item.get("job_status") == "failed" for item in items),
            "retrieval_scored_cases": len(scored),
            "retrieval_hit_at_5": round(sum(item["hit_at_5"] for item in scored) / len(scored), 4) if scored else None,
            "retrieval_mrr_at_5": round(sum(item["mrr_at_5"] for item in scored) / len(scored), 4) if scored else None,
            "retrieval_recall_at_5": round(sum(item["recall_at_5"] for item in scored) / len(scored), 4) if scored else None,
            "expected_abstentions": len(expected_abstentions),
            "correct_abstentions": len(correct_abstentions),
            "abstention_recall": round(len(correct_abstentions) / len(expected_abstentions), 4) if expected_abstentions else None,
            "abstention_precision": round(len(correct_abstentions) / len(predicted_abstentions), 4) if predicted_abstentions else (1.0 if not expected_abstentions else 0.0),
            "answered_supported_cases_with_citations": sum(bool(item.get("citation_count")) for item in citation_answerable),
            "answered_supported_cases": len(citation_answerable),
            "citation_binding_valid_rate": round(valid_binding / len(structurally_checked), 4) if structurally_checked else None,
            "manual_semantic_answer_review": "required; the runner does not claim automated entailment or answer correctness",
        }

    return {
        "overall": aggregate(rows),
        "by_category": {name: aggregate(items) for name, items in sorted(groups.items())},
        "metric_notes": {
            "retrieval_relevance": "A reference is relevant only when retrieved path matches and line spans overlap; ranks are limited to the five evidence chunks passed to the model.",
            "abstention": "Expected abstention means answerable=false, including both out_of_scope and relevant_unanswerable cases.",
            "citation_binding": "Checks returned trusted citation metadata against this request's retrieved EvidencePack; it does not prove semantic support.",
            "answer_quality": "Requires manual review against expected_answer_facts and the evidence excerpts.",
        },
    }


def _activate_existing_snapshot(runtime: Any, expected_snapshot_hash: str) -> dict[str, Any] | None:
    """Reuse a pinned ready index without rebuilding it or loading E5 on CUDA."""
    repository = next(
        (
            item for item in runtime.list_repositories()
            if item.get("snapshot_hash") == expected_snapshot_hash
            and item.get("index_hash")
            and item.get("artifact_path")
        ),
        None,
    )
    if repository is None:
        return None
    active = runtime.activate_repository(repository["id"])
    snapshot_root = (runtime.config.data_dir / "repositories").resolve()
    snapshot_path = (
        snapshot_root / repository["id"] / expected_snapshot_hash
    ).resolve(strict=True)
    if not snapshot_path.is_relative_to(snapshot_root):
        raise RuntimeError("Pinned repository snapshot is outside the evaluation data directory")
    manifest_path = snapshot_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "repository_id": repository["id"],
        "snapshot_hash": expected_snapshot_hash,
        "manifest_summary": manifest.get("summary"),
        "index_hash": repository["index_hash"],
        "chunk_count": int(repository["chunk_count"]),
        "index_reused": True,
        "active_index": active,
    }


def _load_dataset(path: Path) -> dict[str, Any]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if dataset.get("schema_version") != "repochat-assessment-gold-v1":
        raise ValueError("Unsupported assessment dataset schema")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Assessment dataset has no cases")
    ids: set[str] = set()
    allowed_splits = {"p09_validation", "p12_heldout"}
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or case["id"] in ids:
            raise ValueError("Assessment cases must have unique string IDs")
        ids.add(case["id"])
        if case.get("split") not in allowed_splits:
            raise ValueError(f"Invalid split for case {case['id']}")
        if not isinstance(case.get("answerable"), bool) or not isinstance(case.get("out_of_scope"), bool):
            raise ValueError(f"Invalid answerability labels for case {case['id']}")
        if not isinstance(case.get("expected_evidence"), list) or not isinstance(case.get("expected_answer_facts"), list):
            raise ValueError(f"Missing rubric/evidence for case {case['id']}")
        for reference in case["expected_evidence"]:
            if not isinstance(reference.get("path"), str):
                raise ValueError(f"Invalid expected evidence path for case {case['id']}")
    for split in allowed_splits:
        split_cases = [case for case in cases if case["split"] == split]
        if not split_cases:
            raise ValueError(f"Dataset has no {split} cases")
        categories = {case["category"] for case in split_cases}
        required = {"simple", "medium", "complex", "cross_language", "code", "out_of_scope", "relevant_unanswerable"}
        if categories != required:
            raise ValueError(f"{split} must cover every assessment category")
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("p09_validation", "p12_heldout"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-label", required=True, help="Short immutable label such as validation-baseline or heldout-final")
    parser.add_argument(
        "--answer-model-path",
        type=Path,
        default=DEFAULT_ANSWER_MODEL_PATH,
        help="Existing local answer checkpoint directory; default is the project's Qwen3-1.7B checkpoint",
    )
    parser.add_argument(
        "--answer-model-id",
        help="Model identity for cache and run metadata; defaults to MODEL_INFO.txt or the directory name",
    )
    parser.add_argument(
        "--embedding-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device for local E5 indexing and query embeddings; use cpu to reserve VRAM for a larger answer model",
    )
    parser.add_argument(
        "--max-input-tokens", type=int, default=3072,
        help="Maximum prompt tokens passed to the answer model (default: 3072)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=512,
        help="Maximum generated tokens per answer (default: 512)",
    )
    parser.add_argument("--retrieval-only", action="store_true", help="Measure retrieval without loading or calling Qwen")
    parser.add_argument(
        "--omit-raw-model-output",
        action="store_true",
        help="Do not persist raw model text; useful when the model may emit private reasoning tokens.",
    )
    parser.add_argument("--job-timeout", type=float, default=300.0)
    args = parser.parse_args()

    try:
        answer_model_path, answer_model_id = _resolve_answer_model(args.answer_model_path, args.answer_model_id)
        embedding_device = _resolve_embedding_device(args.embedding_device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_input_tokens < 1 or args.max_new_tokens < 1 or args.max_input_tokens + args.max_new_tokens > 4096:
        parser.error("Token budgets must be positive and their sum must not exceed the model context limit (4096)")

    dataset_path = args.dataset.resolve()
    archive_path = args.archive.resolve()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.resolve()
    if not archive_path.is_file() or not dataset_path.is_file():
        parser.error("The dataset and source ZIP must exist")
    try:
        dataset = _load_dataset(dataset_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(f"Assessment dataset is invalid: {exc}")
    if data_dir == (PROJECT_ROOT / "data").resolve() or data_dir.is_relative_to((PROJECT_ROOT / "data").resolve()):
        parser.error("Use a temporary evaluation data directory; the owner's data/ is protected")
    if _sha256(archive_path) != dataset.get("source_archive_sha256"):
        parser.error("Source archive SHA-256 differs from the one pinned by the gold dataset")

    # All model APIs are local-only; missing local weights must fail instead of downloading.
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from app.core.config import load_config
    from app.ui.repoc_dashboard.runtime import RepoChatRuntime
    from app.workflows.engine import WorkflowEngine, WorkflowRequest

    cases = [case for case in dataset["cases"] if case["split"] == args.split]
    counts = defaultdict(int)
    for case in cases:
        counts[case["category"]] += 1
    if any(counts[name] < 1 for name in ("simple", "medium", "complex", "cross_language", "code", "out_of_scope", "relevant_unanswerable")):
        parser.error("Selected split does not cover all required categories")

    config = load_config(environ={
        "REPOCHAT_DATA_DIR": str(data_dir),
        "REPOCHAT_ANSWER_MODEL_PATH": str(answer_model_path),
        "REPOCHAT_ANSWER_MODEL_ID": answer_model_id,
        "REPOCHAT_EMBEDDING_MODEL_PATH": str(PROJECT_ROOT / "models" / "multilingual-e5-small"),
    })
    if not config.answer_model_path or not config.answer_model_path.is_dir():
        parser.error("Configured local answer checkpoint is missing; online download is disabled")
    if not config.embedding_model_path or not config.embedding_model_path.is_dir():
        parser.error("Configured local E5 checkpoint is missing; online download is disabled")

    import torch

    started_at = datetime.now(timezone.utc).isoformat()
    rss_start = _rss_snapshot()
    runtime = RepoChatRuntime(config, embedding_device=embedding_device)
    _limit_generation_budgets(
        runtime,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    model_candidates: list[dict[str, Any]] = []
    original_stream = runtime.model_slots.stream

    def capture_model_stream(request, *stream_args, **stream_kwargs):
        for event in original_stream(request, *stream_args, **stream_kwargs):
            if event.type == "complete" and event.candidate is not None:
                candidate = event.candidate
                candidate_record = {
                    "repair_errors": list(request.repair_errors),
                    "answer": candidate.answer,
                    "citations": list(candidate.citations),
                    "insufficient_evidence": candidate.insufficient_evidence,
                    "uncertainty": candidate.uncertainty,
                    "parse_error": candidate.parse_error,
                }
                if args.omit_raw_model_output:
                    candidate_record["raw_model_output_omitted"] = True
                else:
                    candidate_record["visible_raw_text"] = candidate.raw_text[:4000]
                model_candidates.append(candidate_record)
            yield event

    runtime.model_slots.stream = capture_model_stream
    rows: list[dict[str, Any]] = []
    try:
        reused = _activate_existing_snapshot(runtime, dataset["expected_snapshot_hash"])
        if reused is None:
            imported = runtime.import_repository(archive_path)
            snapshot_hash = imported.ingest.snapshot_hash
            repository_id = imported.ingest.repository_id
            manifest_summary = imported.ingest.manifest.get("summary")
            index_hash = imported.index.index_hash
            chunk_count = imported.index.chunk_count
            index_reused = imported.index.reused
        else:
            snapshot_hash = reused["snapshot_hash"]
            repository_id = reused["repository_id"]
            manifest_summary = reused["manifest_summary"]
            index_hash = reused["index_hash"]
            chunk_count = reused["chunk_count"]
            index_reused = reused["index_reused"]
        if snapshot_hash != dataset.get("expected_snapshot_hash"):
            raise RuntimeError(f"Snapshot hash changed: expected {dataset.get('expected_snapshot_hash')}, got {snapshot_hash}")
        retrieval = runtime._retrieval_for_snapshot(snapshot_hash)
        retrieval_config = {
            key: getattr(retrieval.config, key)
            for key in (
                "result_limit", "candidate_limit", "max_excerpt_chars", "rrf_constant",
                "evidence_threshold", "evidence_threshold_version",
                "evidence_threshold_score_kind", "evidence_threshold_scope",
            )
        }

        for number, case in enumerate(cases, start=1):
            candidate_offset = len(model_candidates)
            case_started = time.perf_counter()
            gpu_before = None
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                gpu_before = torch.cuda.memory_allocated()
            rss_before = _rss_snapshot()
            retrieval_started = time.perf_counter()
            row: dict[str, Any] = {
                "case_id": case["id"], "split": case["split"], "category": case["category"],
                "language": case["language"], "question": case["question"],
                "answerable": case["answerable"], "out_of_scope": case["out_of_scope"],
                "expected_answer_facts": case["expected_answer_facts"],
                "expected_evidence": case["expected_evidence"],
                "prompt_version": WorkflowEngine.PROMPT_VERSION,
                "retrieval_only": args.retrieval_only,
            }
            try:
                pack = retrieval.retrieve(case["question"], repo_hash=snapshot_hash)
            except Exception as exc:
                row.update({
                    "case_error": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    "retrieved_evidence": [],
                    "retrieval_metrics": _retrieval_metrics([], case["expected_evidence"]),
                    "answer": None,
                    "response_status": None,
                    "citations": [],
                    "citation_count": 0,
                    "citation_binding_valid": None,
                    "case_latency_ms": round((time.perf_counter() - case_started) * 1000, 2),
                })
                rows.append(row)
                print(f"[{number}/{len(cases)}] {case['id']}: retrieval-error", flush=True)
                continue
            row["retrieval_latency_ms"] = round((time.perf_counter() - retrieval_started) * 1000, 2)
            evidence_rows = [
                {
                    "rank": rank, "chunk_id": item.chunk_id, "source_id": item.source_id,
                    "repo_hash": item.repo_hash, "path": item.path, "symbol": item.symbol,
                    "line_start": item.line_start, "line_end": item.line_end,
                    "page_start": item.page_start, "page_end": item.page_end,
                    "score": item.score, "score_metadata": item.score_metadata,
                    "excerpt": item.excerpt,
                }
                for rank, item in enumerate(pack.evidence, start=1)
            ]
            row["retrieved_evidence"] = evidence_rows
            row["retrieval_route"] = pack.route
            row["retrieval_insufficient_evidence"] = pack.insufficient_evidence
            row["retrieval_metrics"] = _retrieval_metrics(evidence_rows, case["expected_evidence"])

            if not args.retrieval_only:
                try:
                    session = runtime.create_session(repo_hash=snapshot_hash, title=case["id"])
                    request = WorkflowRequest(
                        session_id=session.session_id,
                        repo_hash=snapshot_hash,
                        question=case["question"],
                        prompt_mode="auto",
                        prefetch=pack,
                        prefetch_query_hash=runtime.engine._query_hash(case["question"]),
                    )
                    job_id = runtime.engine.submit(request)
                    row["job_id"] = job_id
                    result = runtime.engine.result(job_id, timeout=args.job_timeout)
                except Exception as exc:
                    row.update({
                        "case_error": {"type": type(exc).__name__, "message": str(exc)[:500]},
                        "answer": None,
                        "response_status": None,
                        "citations": [],
                        "citation_count": 0,
                        "citation_binding_valid": None,
                    })
                    result = None
                if result is not None:
                    if result.status == "failed" and result.error_code == "workflow_failed":
                        row["workflow_event_errors"] = [
                            event.error_code for event in runtime.engine.events(job_id) if event.error_code
                        ]
                    outcome = runtime.engine._run_context.get(job_id, {}).get("outcome")
                    if outcome is not None:
                        row["generation_attempts"] = outcome.attempts
                        row["validation_errors"] = list(outcome.validation_errors)
                    row["job_status"] = result.status
                    row["error_code"] = result.error_code
                    if result.response is not None:
                        response = result.response
                        row["answer"] = response.answer
                        row["response_status"] = response.status
                        row["uncertainty"] = response.uncertainty
                        citations = [
                            {
                                "source_id": item.source_id, "chunk_id": item.chunk_id,
                                "repo_hash": item.repo_hash, "path": item.path,
                                "symbol": item.symbol, "line_start": item.line_start,
                                "line_end": item.line_end, "page_start": item.page_start,
                                "page_end": item.page_end,
                            }
                            for item in response.citations
                        ]
                        row["citations"] = citations
                        row["citation_count"] = len(citations)
                        evidence_by_id = {item.chunk_id: item for item in pack.evidence}
                        binding_valid = all(
                            citation["chunk_id"] in evidence_by_id
                            and citation["repo_hash"] == snapshot_hash
                            and citation["path"] == evidence_by_id[citation["chunk_id"]].path
                            and citation["line_start"] == evidence_by_id[citation["chunk_id"]].line_start
                            and citation["line_end"] == evidence_by_id[citation["chunk_id"]].line_end
                            and citation["page_start"] == evidence_by_id[citation["chunk_id"]].page_start
                            and citation["page_end"] == evidence_by_id[citation["chunk_id"]].page_end
                            for citation in citations
                        )
                        row["citation_binding_valid"] = binding_valid if citations else None
                        if case["expected_evidence"] and citations:
                            row["citation_expected_source_matches"] = sum(
                                any(_matches_reference(citation, reference) for reference in case["expected_evidence"])
                                for citation in citations
                            )
                    else:
                        row.update({
                            "answer": None, "response_status": None, "citations": [],
                            "citation_count": 0, "citation_binding_valid": None,
                        })
                    row["model_candidates"] = model_candidates[candidate_offset:]

            row["case_latency_ms"] = round((time.perf_counter() - case_started) * 1000, 2)
            row["rss_before_mb"] = rss_before["rss_mb"]
            row["rss_after_mb"] = _rss_snapshot()["rss_mb"]
            row["process_peak_rss_mb"] = _rss_snapshot()["process_peak_rss_mb"]
            if torch.cuda.is_available():
                row["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
                row["gpu_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
                row["gpu_allocated_before_mb"] = round((gpu_before or 0) / 1024**2, 1)
            else:
                row["gpu_peak_allocated_mb"] = None
                row["gpu_peak_reserved_mb"] = None
                row["gpu_allocated_before_mb"] = None
            rows.append(row)
            status = row.get("response_status", "retrieval-only")
            print(f"[{number}/{len(cases)}] {case['id']}: {status} | {row['case_latency_ms']} ms", flush=True)
    finally:
        runtime.close(wait=True)

    if torch.cuda.is_available():
        gpu = {
            "available": True, "name": torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count(),
        }
    else:
        gpu = {"available": False, "name": None, "device_count": 0}
    run_id = f"{args.run_label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"{run_id}.jsonl"
    metadata_path = output_dir / f"{run_id}.run.json"
    with results_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    metadata = {
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "dataset_version": dataset["dataset_version"],
        "dataset_sha256": _sha256(dataset_path),
        "archive_path_basename": archive_path.name,
        "archive_sha256": _sha256(archive_path),
        "repository_snapshot_hash": snapshot_hash,
        "repository_id": repository_id,
        "manifest_summary": manifest_summary,
        "index_hash": index_hash,
        "chunk_count": chunk_count,
        "index_reused": index_reused,
        "embedder_id": config.embedding_model_id,
        "embedding_device": args.embedding_device,
        "generation_limits": {
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
        },
        "answer_model_id": config.answer_model_id,
        "answer_model_path_basename": config.answer_model_path.name if config.answer_model_path else None,
        "prompt_version": WorkflowEngine.PROMPT_VERSION,
        "prompt_mode": "auto",
        "retrieval_config": retrieval_config,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: _version(distribution) for name, distribution in (
                ("torch", "torch"), ("transformers", "transformers"),
                ("sentence_transformers", "sentence-transformers"), ("faiss", "faiss-cpu"),
                ("langgraph", "langgraph"), ("persian_rag", "persian-rag"),
            )
        },
        "gpu": gpu,
        "cuda_version": getattr(torch.version, "cuda", None),
        "memory_start": rss_start,
        "memory_end": _rss_snapshot(),
        "temporary_data_dir": str(data_dir),
        "retrieval_only": args.retrieval_only,
        "metrics": _summary(rows),
        "result_jsonl": results_path.name,
        "case_count": len(rows),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Results: {results_path}")
    print(f"Run metadata and aggregate metrics: {metadata_path}")
    print(json.dumps(metadata["metrics"]["overall"], ensure_ascii=False, sort_keys=True))
    return 0 if len(rows) == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
