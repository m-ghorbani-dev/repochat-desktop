"""SQLite job and validated-answer-cache persistence for orchestration."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.core.errors import StorageError


@dataclass(frozen=True, slots=True)
class WorkflowJob:
    job_id: str
    session_id: str
    request: dict[str, Any]
    status: str
    stage: str
    progress: dict[str, Any]
    result: dict[str, Any] | None
    error_code: str | None
    cancel_requested: bool
    batch_id: str | None = None


@dataclass(frozen=True, slots=True)
class WorkflowBatch:
    batch_id: str
    job_ids: tuple[str, ...]
    status: str


class WorkflowJobStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()

    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def create_batch(self, batch_id: str) -> None:
        with self._connect() as connection:
            connection.execute("INSERT INTO workflow_batches(batch_id) VALUES (?)", (batch_id,))

    def set_batch_jobs(self, batch_id: str, job_ids: list[str]) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE workflow_batches SET job_ids_json = ?, updated_at = CURRENT_TIMESTAMP WHERE batch_id = ?",
                (json.dumps(job_ids), batch_id),
            )

    def create(self, job_id: str, session_id: str, request: dict[str, Any], *, batch_id: str | None = None) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO workflow_jobs(job_id, session_id, request_json, status, stage, batch_id) VALUES (?, ?, ?, 'queued', 'queued', ?)",
                    (job_id, session_id, json.dumps(request, ensure_ascii=False, sort_keys=True), batch_id),
                )
        except sqlite3.Error as exc:
            raise StorageError("Could not create workflow job") from exc

    def transition(
        self, job_id: str, *, status: str | None = None, stage: str | None = None,
        progress: dict[str, Any] | None = None, result: dict[str, Any] | None = None,
        error_code: str | None = None,
    ) -> None:
        fields, values = [], []
        for column, value in (("status", status), ("stage", stage), ("progress_json", json.dumps(progress, ensure_ascii=False) if progress is not None else None),
                              ("result_json", json.dumps(result, ensure_ascii=False) if result is not None else None),
                              ("error_code", error_code)):
            if value is not None:
                fields.append(f"{column} = ?")
                values.append(value)
        fields.append("updated_at = CURRENT_TIMESTAMP")
        values.append(job_id)
        try:
            with self._connect() as connection:
                cursor = connection.execute(f"UPDATE workflow_jobs SET {', '.join(fields)} WHERE job_id = ?", values)
                if cursor.rowcount != 1:
                    raise StorageError("Workflow job does not exist")
        except sqlite3.Error as exc:
            raise StorageError("Could not update workflow job") from exc

    def request_cancel(self, job_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE workflow_jobs SET cancel_requested = 1,
                   stage = CASE WHEN status = 'queued' THEN 'cancelled' ELSE stage END,
                   status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE 'cancel_requested' END,
                   updated_at = CURRENT_TIMESTAMP
                   WHERE job_id = ? AND status IN ('queued', 'running', 'cancel_requested')""",
                (job_id,),
            )
        return cursor.rowcount == 1

    def start_stage(self, job_id: str, stage: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE workflow_jobs SET status = 'running', stage = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE job_id = ? AND status IN ('queued', 'running') AND cancel_requested = 0""",
                (stage, job_id),
            )
            return cursor.rowcount == 1

    def complete(
        self, job_id: str, *, stage: str, result: dict[str, Any], error_code: str | None,
        write_message: Callable[[sqlite3.Connection], None],
    ) -> bool:
        """Commit the visible answer and terminal job result together."""
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE workflow_jobs SET status = 'completed', stage = ?, result_json = ?,
                   error_code = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE job_id = ? AND status = 'running' AND cancel_requested = 0""",
                (stage, json.dumps(result, ensure_ascii=False), error_code, job_id),
            )
            if cursor.rowcount != 1:
                return False
            write_message(connection)
            return True

    def settle_interrupted(self) -> list[tuple[str, str]]:
        """Release jobs left by a previous desktop process without silently replaying them."""
        with self._connect() as connection:
            rows = connection.execute(
                """UPDATE workflow_jobs SET
                   status = CASE WHEN cancel_requested OR status = 'cancel_requested' THEN 'cancelled' ELSE 'failed' END,
                   stage = CASE WHEN cancel_requested OR status = 'cancel_requested' THEN 'cancelled' ELSE 'failed' END,
                   error_code = CASE WHEN cancel_requested OR status = 'cancel_requested' THEN NULL ELSE 'workflow_interrupted' END,
                   updated_at = CURRENT_TIMESTAMP
                   WHERE status IN ('queued', 'running', 'cancel_requested') RETURNING job_id, batch_id, status""",
            ).fetchall()
        for batch_id in {row["batch_id"] for row in rows if row["batch_id"]}:
            self.refresh_batch(batch_id)
        return [(row["job_id"], row["status"]) for row in rows]

    def requeue(self, job_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE workflow_jobs SET status = 'queued', stage = 'queued', cancel_requested = 0, error_code = NULL, result_json = NULL, updated_at = CURRENT_TIMESTAMP WHERE job_id = ? AND status IN ('queued', 'running', 'failed') AND cancel_requested = 0",
                (job_id,),
            )
        return cursor.rowcount == 1

    def get(self, job_id: str) -> WorkflowJob | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM workflow_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return WorkflowJob(
            job_id=row["job_id"], session_id=row["session_id"], request=json.loads(row["request_json"]),
            status=row["status"], stage=row["stage"], progress=json.loads(row["progress_json"]),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error_code=row["error_code"], cancel_requested=bool(row["cancel_requested"]),
            batch_id=row["batch_id"],
        )

    def get_batch(self, batch_id: str) -> WorkflowBatch | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM workflow_batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return WorkflowBatch(batch_id, tuple(json.loads(row["job_ids_json"])), row["status"])

    def refresh_batch(self, batch_id: str) -> WorkflowBatch | None:
        batch = self.get_batch(batch_id)
        if batch is None or not batch.job_ids:
            return batch
        jobs = [self.get(job_id) for job_id in batch.job_ids]
        statuses = [job.status for job in jobs if job is not None]
        if len(statuses) != len(batch.job_ids) or any(status in {"queued", "running", "cancel_requested"} for status in statuses):
            status = "running" if any(item != "queued" for item in statuses) else "queued"
        elif all(item == "completed" for item in statuses):
            status = "completed"
        elif all(item == "cancelled" for item in statuses):
            status = "cancelled"
        else:
            status = "failed"
        with self._connect() as connection:
            connection.execute(
                "UPDATE workflow_batches SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE batch_id = ?",
                (status, batch_id),
            )
        return WorkflowBatch(batch_id, batch.job_ids, status)

    def interrupted(self) -> list[WorkflowJob]:
        with self._connect() as connection:
            ids = connection.execute("SELECT job_id FROM workflow_jobs WHERE status IN ('queued', 'running') ORDER BY created_at").fetchall()
        return [job for row in ids if (job := self.get(row["job_id"])) is not None]

    def record_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Persist a whitelisted workflow event and assign its durable sequence."""
        allowed = {
            "session_id", "repository", "duration_ms", "model_slot", "model_id",
            "evidence_count", "error_code", "cache_status", "repair_count",
            "cancellation_status", "validated_answer", "citations",
        }
        payload = {key: value for key, value in event.items() if key in allowed and value is not None}
        event_type = str(event.get("event_type", ""))[:64]
        if event_type != "answer_ready":
            payload.pop("validated_answer", None)
            payload.pop("citations", None)
        if event.get("status") not in {"accepted", "abstained"}:
            payload.pop("validated_answer", None)
            payload.pop("citations", None)
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                sequence = connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM workflow_events WHERE job_id = ?",
                    (event["job_id"],),
                ).fetchone()[0]
                global_sequence = connection.execute(
                    "SELECT COALESCE(MAX(global_sequence), 0) + 1 FROM workflow_events"
                ).fetchone()[0]
                assigned = {
                    "event_id": str(uuid.uuid4()),
                    "global_sequence": int(global_sequence),
                    "job_id": str(event["job_id"]),
                    "sequence": int(sequence),
                    "timestamp": str(event["timestamp"]),
                    "event_type": event_type,
                    "stage": str(event.get("stage", ""))[:64],
                    "status": str(event.get("status", "unknown"))[:32],
                    **payload,
                }
                connection.execute(
                    "INSERT INTO workflow_events(event_id, global_sequence, job_id, sequence, timestamp, event_type, stage, status, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (assigned["event_id"], assigned["global_sequence"], assigned["job_id"], assigned["sequence"], assigned["timestamp"],
                     assigned["event_type"], assigned["stage"], assigned["status"],
                     json.dumps(payload, ensure_ascii=False)),
                )
            return assigned
        except sqlite3.Error as exc:
            raise StorageError("Could not persist workflow event") from exc

    def list_events(self, job_id: str, *, after_sequence: int = 0, limit: int = 1000) -> list[dict[str, Any]]:
        if after_sequence < 0 or not 1 <= limit <= 5000:
            raise ValueError("invalid workflow event pagination")
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT * FROM workflow_events WHERE job_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
                    (job_id, after_sequence, limit),
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("Could not load workflow events") from exc
        events = []
        for row in rows:
            events.append({
                "event_id": row["event_id"], "job_id": row["job_id"],
                "global_sequence": row["global_sequence"],
                "sequence": row["sequence"], "timestamp": row["timestamp"],
                "event_type": row["event_type"], "stage": row["stage"],
                "status": row["status"], **json.loads(row["payload_json"]),
            })
        return events

    def cache_get(self, cache_key: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT repo_hash, model_id, prompt_version, schema_version, evidence_ids_json, response_json FROM answer_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        response = json.loads(row["response_json"])
        response.update({
            "repo_hash": row["repo_hash"], "model_id": row["model_id"],
            "prompt_version": row["prompt_version"], "schema_version": row["schema_version"],
            "evidence_ids": json.loads(row["evidence_ids_json"]),
        })
        return response

    def cache_put(self, *, cache_key: str, repo_hash: str, model_id: str, prompt_version: str,
                  schema_version: str, evidence_ids: list[str], response: dict[str, Any]) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO answer_cache(cache_key, repo_hash, model_id, prompt_version, schema_version, evidence_ids_json, response_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (cache_key, repo_hash, model_id, prompt_version, schema_version,
                     json.dumps(evidence_ids), json.dumps(response, ensure_ascii=False)),
                )
        except sqlite3.Error as exc:
            raise StorageError("Could not save validated answer cache") from exc
