"""Loading of versioned, explicitly scoped evidence-threshold artifacts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from app.retrieval.service import RetrievalConfig


@dataclass(frozen=True, slots=True)
class EvidenceThreshold:
    value: float
    version: str
    dataset_version: str
    scope: str
    score_kind: str = "reciprocal_rank_fusion_fused_score"
    route_scope: str = "all"

    def apply(self, config: RetrievalConfig) -> RetrievalConfig:
        """Return a retrieval config carrying this threshold and its version."""
        return replace(
            config, evidence_threshold=self.value,
            evidence_threshold_version=self.version,
            evidence_threshold_score_kind=self.score_kind,
            evidence_threshold_scope=self.route_scope,
        )


def load_evidence_threshold(
    path: str | Path, *, embedding_model_id: str,
    rrf_constant: int, candidate_limit: int, result_limit: int,
) -> EvidenceThreshold:
    """Load only a threshold calibrated for the caller's model and RRF settings."""
    try:
        artifact = json.loads(Path(path).read_text(encoding="utf-8"))
        threshold = artifact["threshold"]
        settings = artifact["retrieval_config"]
        if (
            artifact.get("score_kind") not in {
                "reciprocal_rank_fusion_fused_score", "dense_similarity",
            }
            or artifact.get("route_scope", "all") not in {"all", "non_exact", "semantic"}
            or artifact.get("threshold_calibrated") is not True
            or not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
            or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0
            or artifact.get("embedding_model_id") != embedding_model_id
            or settings != {
                "rrf_constant": rrf_constant,
                "candidate_limit": candidate_limit,
                "result_limit": result_limit,
            }
            or not artifact.get("calibration_version")
            or not artifact.get("dataset_version")
            or not artifact.get("scope")
        ):
            raise ValueError("threshold calibration does not match current retrieval settings")
        return EvidenceThreshold(
            value=float(threshold), version=str(artifact["calibration_version"]),
            dataset_version=str(artifact["dataset_version"]), scope=str(artifact["scope"]),
            score_kind=str(artifact["score_kind"]),
            route_scope=str(artifact.get("route_scope", "all")),
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("evidence threshold artifact is missing or invalid") from exc
