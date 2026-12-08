"""Safe, UI-independent workflow events shared with observers such as the UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class WorkflowEvent:
    """One operational event; never contains prompts, raw evidence, or model tokens."""

    job_id: str
    sequence: int
    timestamp: str
    event_type: str
    stage: str
    status: str
    event_id: str | None = None
    global_sequence: int | None = None
    duration_ms: float | None = None
    model_slot: str | None = None
    model_id: str | None = None
    evidence_count: int | None = None
    error_code: str | None = None
    validated_answer: str | None = None
    citations: tuple[str, ...] = field(default_factory=tuple)
    session_id: str | None = None
    repository: str | None = None
    cache_status: str | None = None
    repair_count: int | None = None
    cancellation_status: str | None = None
    agent_name: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> WorkflowEvent:
        """Decode an event from SQLite or a backend observer payload."""
        fields = cls.__dataclass_fields__
        values = {key: item for key, item in value.items() if key in fields}
        values["citations"] = tuple(values.get("citations") or ())
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Return the event as a JSON-ready dictionary."""
        return asdict(self)
