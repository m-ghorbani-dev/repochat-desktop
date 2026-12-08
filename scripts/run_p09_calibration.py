"""Run the small labeled P09 fixture through the configured offline embedder."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.core.config import load_config
from app.indexing import ActiveIndexCache, build_index
from app.parsers import extract_snapshot
from app.repositories.ingest import ingest_directory
from app.retrieval import RetrievalService
from persian_rag.embeddings import SentenceTransformerEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "tests/fixtures/p09_calibration/dataset.json"
DEFAULT_REPOSITORY = PROJECT_ROOT / "tests/fixtures/p09_calibration/repo"


def _expected_match(case: dict[str, Any], evidence: list[Any]) -> bool | None:
    expected = case["expected_evidence"]
    if not case["answerable"]:
        return None
    for target in expected:
        for item in evidence:
            if item.path != target["path"]:
                continue
            start, end = target.get("line_start"), target.get("line_end")
            if start is None or end is None:
                return True
            if item.line_start is not None and item.line_end is not None:
                if item.line_start <= end and item.line_end >= start:
                    return True
    return False


def run(dataset_path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset.get("cases"), list) or not dataset["cases"]:
        raise ValueError("calibration dataset must contain a non-empty cases list")

    with tempfile.TemporaryDirectory(prefix="repochat-p09-") as temporary:
        temporary_path = Path(temporary)
        repository = temporary_path / "fixture-repo"
        shutil.copytree(DEFAULT_REPOSITORY, repository)
        config = load_config(environ={"REPOCHAT_DATA_DIR": str(temporary_path / "data")})
        if config.embedding_model_path is None or not config.embedding_model_path.is_dir():
            raise RuntimeError("Configured local embedding model is unavailable; refusing to download it")
        embedder = SentenceTransformerEmbedder(
            str(config.embedding_model_path), normalize_embeddings=True, prefix="e5",
        )
        ingested = ingest_directory(repository, config)
        extract_snapshot(ingested.snapshot_path, config)
        built = build_index(ingested.snapshot_path, config, embedder=embedder)
        manager = ActiveIndexCache(config)
        try:
            active = manager.activate(built.index_path)
            service = RetrievalService(active, embedder)
            results = []
            for case in dataset["cases"]:
                pack = service.retrieve(case["question"], repo_hash=ingested.snapshot_hash)
                evidence = list(pack.evidence)
                results.append({
                    "id": case["id"],
                    "answerable": case["answerable"],
                    "route": pack.route,
                    "expected_evidence_found": _expected_match(case, evidence),
                    "retrieved_candidates_present": bool(evidence),
                    "evidence": [{
                        "rank": rank,
                        "source_id": item.source_id,
                        "chunk_id": item.chunk_id,
                        "repo_hash": item.repo_hash,
                        "path": item.path,
                        "line_start": item.line_start,
                        "line_end": item.line_end,
                        "score": item.score,
                        "score_metadata": item.score_metadata,
                    } for rank, item in enumerate(evidence, start=1)],
                })
            return {
                "dataset_version": dataset["dataset_version"],
                "dataset_description": dataset["description"],
                "snapshot_hash": ingested.snapshot_hash,
                "embedding_model_id": config.embedding_model_id,
                "embedding_model_path": str(config.embedding_model_path),
                "index_hash": built.index_hash,
                "retrieval_config": {"rrf_constant": 60, "candidate_limit": 20, "result_limit": 5},
                "threshold_calibrated": False,
                "cases": results,
            }
        finally:
            manager.close()


def calibrate(result: dict[str, Any]) -> dict[str, Any]:
    """Choose a provisional fused-score threshold prioritizing zero false accepts."""
    labeled = []
    for case in result["cases"]:
        score = max((item["score"] for item in case["evidence"]), default=0.0)
        positive = bool(case["answerable"] and case["expected_evidence_found"])
        labeled.append((score, positive))
    if not any(label for _, label in labeled) or not any(not label for _, label in labeled):
        raise ValueError("calibration needs both positive and negative labeled cases")
    scores = sorted({score for score, _ in labeled})
    candidates = [0.0]
    candidates.extend((left + right) / 2 for left, right in zip(scores, scores[1:]))
    candidates.append(scores[-1] + 1e-12)
    evaluations = []
    for threshold in candidates:
        tp = sum(label and score >= threshold for score, label in labeled)
        fp = sum(not label and score >= threshold for score, label in labeled)
        tn = sum(not label and score < threshold for score, label in labeled)
        fn = sum(label and score < threshold for score, label in labeled)
        evaluations.append((fp, -tp, threshold, tp, tn, fn))
    fp, neg_tp, threshold, tp, tn, fn = min(evaluations)
    return {
        "calibration_version": "repochat-p09-threshold-v1",
        "threshold": threshold,
        "score_kind": "reciprocal_rank_fusion_fused_score",
        "dataset_version": result["dataset_version"],
        "scope": "synthetic_fixture_only_provisional",
        "threshold_calibrated": True,
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model_id": result["embedding_model_id"],
        "fixture_index_hash": result["index_hash"],
        "calibration_status": "provisional",
        "retrieval_config": result["retrieval_config"],
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "cases": len(labeled)},
        "selection_objective": "minimize false accepts, then maximize true accepts",
        "limitations": [
            "Only six hand-labeled synthetic fixture questions were used.",
            "This provisional threshold is not a general quality guarantee.",
            "The value is tied to the recorded embedder and retrieval configuration.",
        ],
    }
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--write-calibration", type=Path)
    args = parser.parse_args()
    result = run(args.dataset)
    if args.write_calibration:
        artifact = calibrate(result)
        args.write_calibration.parent.mkdir(parents=True, exist_ok=True)
        args.write_calibration.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["calibration_artifact"] = artifact
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
