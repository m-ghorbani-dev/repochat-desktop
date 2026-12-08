"""Calibrate a conservative E5 semantic-relevance threshold from P09 validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "docs/evaluation/persian_rag_assessment_v4.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "config/p09_validation_e5_threshold.json"


def _matches_reference(evidence: dict[str, Any], reference: dict[str, Any]) -> bool:
    if evidence.get("path") != reference.get("path"):
        return False
    start, end = reference.get("line_start"), reference.get("line_end")
    actual_start, actual_end = evidence.get("line_start"), evidence.get("line_end")
    if start is None or actual_start is None:
        return True
    end = start if end is None else end
    actual_end = actual_start if actual_end is None else actual_end
    return actual_start <= end and start <= actual_end


def calibrate(
    dataset: dict[str, Any], rows: list[dict[str, Any]], run_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Find the midpoint between weakest supported semantic and strongest OOS cases.

    Exact and hybrid routes are intentionally excluded: explicit source paths and
    symbols have different score distributions and should not inherit this gate.
    The result remains provisional because the validation sample is small.
    """
    cases = {case["id"]: case for case in dataset["cases"] if case["split"] == "p09_validation"}
    if run_metadata.get("split") != "p09_validation" or run_metadata.get("dataset_version") != dataset["dataset_version"]:
        raise ValueError("run metadata does not match the P09 validation dataset")
    if len(rows) != len(cases) or {row.get("case_id") for row in rows} != set(cases):
        raise ValueError("result rows must contain each P09 validation case exactly once")

    positives: list[tuple[str, float]] = []
    negatives: list[tuple[str, float]] = []
    for row in rows:
        case = cases[row["case_id"]]
        if row.get("split") != "p09_validation":
            raise ValueError("result rows must all belong to p09_validation")
        if row.get("retrieval_only") is True:
            raise ValueError("calibration must use model-run rows with normal retrieval metadata")
        if row.get("retrieval_route") != "semantic":
            continue
        evidence = row.get("retrieved_evidence") or []
        dense_scores = [
            float(item["score_metadata"]["dense"])
            for item in evidence
            if item.get("score_metadata", {}).get("dense") is not None
            and math.isfinite(float(item["score_metadata"]["dense"]))
        ]
        if case["out_of_scope"]:
            negatives.append((case["id"], max(dense_scores, default=0.0)))
            continue
        if not case["expected_evidence"]:
            continue
        expected_found = any(
            _matches_reference(item, reference)
            for item in evidence for reference in case["expected_evidence"]
        )
        if not expected_found:
            raise ValueError(f"supported semantic validation case missed expected evidence: {case['id']}")
        matched_scores = [
            float(item["score_metadata"]["dense"])
            for item in evidence
            if item.get("score_metadata", {}).get("dense") is not None
            and any(_matches_reference(item, reference) for reference in case["expected_evidence"])
        ]
        if not matched_scores:
            raise ValueError(f"expected semantic evidence has no dense score: {case['id']}")
        positives.append((case["id"], max(matched_scores)))

    if not positives or not negatives:
        raise ValueError("P09 calibration needs supported and out-of-scope semantic cases")
    weakest_positive = min(score for _case_id, score in positives)
    strongest_negative = max(score for _case_id, score in negatives)
    if strongest_negative >= weakest_positive:
        raise ValueError("P09 validation scores overlap; refusing to invent a separating threshold")
    threshold = (strongest_negative + weakest_positive) / 2

    return {
        "calibration_version": "repochat-p09-validation-e5-v1",
        "threshold": threshold,
        "score_kind": "dense_similarity",
        "route_scope": "semantic",
        "dataset_version": dataset["dataset_version"],
        "scope": "persian-rag-p09-validation-only-provisional",
        "threshold_calibrated": True,
        "embedding_model_id": run_metadata["embedder_id"],
        "source_archive_sha256": dataset["source_archive_sha256"],
        "snapshot_hash": dataset["expected_snapshot_hash"],
        "retrieval_config": {
            key: run_metadata["retrieval_config"][key]
            for key in ("rrf_constant", "candidate_limit", "result_limit")
        },
        "validation_counts": {
            "supported_semantic_cases": len(positives),
            "out_of_scope_semantic_cases": len(negatives),
            "weakest_supported_dense_score": weakest_positive,
            "strongest_out_of_scope_dense_score": strongest_negative,
            "supported_case_ids": [case_id for case_id, _score in positives],
            "out_of_scope_case_ids": [case_id for case_id, _score in negatives],
        },
        "limitations": [
            "Only three supported and two out-of-scope semantic validation questions were available.",
            "This threshold is provisional and tied to the recorded E5 model and retrieval configuration.",
            "It gates low-similarity semantic retrieval only; high similarity does not prove answer entailment.",
            "Hybrid and exact queries require source-path or identifier verification and do not use this cutoff.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="P09 model-run JSONL from the assessment runner")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-metadata", type=Path, help="Run metadata JSON; defaults to the sibling .run.json")
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata_path = args.run_metadata or args.results.with_suffix(".run.json")
    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    artifact = calibrate(dataset, rows, run_metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "threshold": artifact["threshold"],
        "validation_counts": artifact["validation_counts"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
