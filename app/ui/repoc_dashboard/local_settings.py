"""Versioned local UI preferences stored in the existing SQLite settings row."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


_ALLOWED_KEYS = {
    "simple_model_path", "analytical_model_path", "memory_budget_bytes",
}


class LocalSettingsStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()

    def load(self) -> dict[str, Any]:
        with sqlite3.connect(self.database_path, timeout=5.0) as connection:
            row = connection.execute(
                "SELECT settings_json FROM app_settings WHERE singleton = 1",
            ).fetchone()
        if row is None:
            return {}
        try:
            value = json.loads(row[0])
        except (TypeError, json.JSONDecodeError):
            return {}
        if not isinstance(value, dict):
            return {}
        settings = {key: item for key, item in value.items() if key in _ALLOWED_KEYS}
        for key in ("simple_model_path", "analytical_model_path"):
            if key in settings and settings[key] is not None and not isinstance(settings[key], str):
                settings.pop(key)
        budget = settings.get("memory_budget_bytes")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 256 * 1024**2:
            settings.pop("memory_budget_bytes", None)
        return settings

    def save(self, values: dict[str, Any]) -> dict[str, Any]:
        if set(values) - _ALLOWED_KEYS:
            raise ValueError("unsupported local UI setting")
        normalized: dict[str, Any] = {}
        for key in ("simple_model_path", "analytical_model_path"):
            value = values.get(key)
            if value is not None and not isinstance(value, (str, Path)):
                raise ValueError(f"{key} must be a local path or null")
            # Empty string is an explicit "use the shared answer model" choice.
            normalized[key] = str(value) if value else ""
        budget = values.get("memory_budget_bytes")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 256 * 1024**2:
            raise ValueError("memory_budget_bytes is below the supported minimum")
        normalized["memory_budget_bytes"] = budget
        with sqlite3.connect(self.database_path, timeout=5.0) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT settings_json FROM app_settings WHERE singleton = 1",
            ).fetchone()
            try:
                current = json.loads(row[0]) if row and row[0] else {}
            except (TypeError, json.JSONDecodeError):
                current = {}
            if not isinstance(current, dict):
                current = {}
            current = {key: item for key, item in current.items() if key not in _ALLOWED_KEYS}
            current.update(normalized)
            connection.execute(
                "UPDATE app_settings SET settings_json = ?, updated_at = CURRENT_TIMESTAMP WHERE singleton = 1",
                (json.dumps(current, ensure_ascii=False, sort_keys=True),),
            )
        return normalized
