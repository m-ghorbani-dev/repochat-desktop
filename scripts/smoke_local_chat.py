"""Run a short GPU smoke test against the configured local answer checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import load_config
from app.models import GenerationRequest, LocalChatConfig, LocalChatModel
from app.retrieval import Evidence, EvidencePack


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA is unavailable in this Python environment.", file=sys.stderr)
        return 2

    config = load_config()
    if config.answer_model_path is None or not config.answer_model_path.is_dir():
        print("Configured local answer model directory is missing.", file=sys.stderr)
        return 2

    print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", config.answer_model_path)
    torch.cuda.reset_peak_memory_stats()

    evidence = Evidence(
        source_id="gpu-smoke-source",
        chunk_id="gpu-smoke-chunk",
        repo_hash="gpu-smoke-repo",
        path="smoke.py",
        symbol="answer",
        line_start=1,
        line_end=1,
        page_start=None,
        page_end=None,
        excerpt="def answer(): return 'local model works'",
        score=1.0,
        score_metadata={},
    )
    pack = EvidencePack(
        query="What does answer return?",
        route="semantic",
        repo_hash="gpu-smoke-repo",
        evidence=(evidence,),
        insufficient_evidence=False,
    )
    model = LocalChatModel(LocalChatConfig.from_app_config(config))
    completed = False
    failed = False
    try:
        for event in model.stream(GenerationRequest("What does answer return?", pack)):
            if event.type == "started":
                print("Generation started.")
            elif event.type == "token":
                print(event.text or "", end="", flush=True)
            elif event.type == "complete":
                completed = True
                candidate = event.candidate
                print("\nCandidate answer:", candidate.answer)
                print("Candidate citations:", list(candidate.citations))
                print("Candidate parse error:", candidate.parse_error)
            elif event.type in {"failed", "cancelled"}:
                failed = True
                print("\nGeneration status:", event.type)
                print("Error code:", event.error_code)
    finally:
        model.unload()

    torch.cuda.synchronize()
    print("Peak GPU memory allocated (MiB):", round(torch.cuda.max_memory_allocated() / 1024**2, 1))
    return 0 if completed and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
