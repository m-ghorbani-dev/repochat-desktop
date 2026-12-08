"""Validated application settings loaded from defaults, TOML, and environment."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Any

from app.core.errors import ConfigurationError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_KEYS = {
    "data_dir": "REPOCHAT_DATA_DIR",
    "max_file_bytes": "REPOCHAT_MAX_FILE_BYTES",
    "max_repo_bytes": "REPOCHAT_MAX_REPO_BYTES",
    "max_repo_files": "REPOCHAT_MAX_REPO_FILES",
    "max_archive_ratio": "REPOCHAT_MAX_ARCHIVE_RATIO",
    "memory_budget_bytes": "REPOCHAT_MEMORY_BUDGET_BYTES",
    "answer_model_id": "REPOCHAT_ANSWER_MODEL_ID",
    "answer_model_path": "REPOCHAT_ANSWER_MODEL_PATH",
    "simple_model_id": "REPOCHAT_SIMPLE_MODEL_ID",
    "simple_model_path": "REPOCHAT_SIMPLE_MODEL_PATH",
    "analytical_model_id": "REPOCHAT_ANALYTICAL_MODEL_ID",
    "analytical_model_path": "REPOCHAT_ANALYTICAL_MODEL_PATH",
    "embedding_model_id": "REPOCHAT_EMBEDDING_MODEL_ID",
    "embedding_model_path": "REPOCHAT_EMBEDDING_MODEL_PATH",
    "log_level": "REPOCHAT_LOG_LEVEL",
}


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Settings required by the application foundation."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    max_file_bytes: int = 20 * 1024 * 1024
    max_repo_bytes: int = 2 * 1024 * 1024 * 1024
    max_repo_files: int = 10000
    max_archive_ratio: int = 100
    memory_budget_bytes: int = 4 * 1024 * 1024 * 1024
    answer_model_id: str = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
    answer_model_path: Path | None = PROJECT_ROOT / "models" / "Qwen3-1.7B-4bit"
    embedding_model_id: str = "intfloat/multilingual-e5-small"
    embedding_model_path: Path | None = PROJECT_ROOT / "models" / "multilingual-e5-small"
    log_level: str = "INFO"
    simple_model_id: str | None = None
    simple_model_path: Path | None = None
    analytical_model_id: str | None = None
    analytical_model_path: Path | None = None

    @property
    def database_path(self) -> Path:
        return self.data_dir / "app.sqlite3"


def _resolve_path(value: Any, *, base: Path, key: str) -> Path | None:
    if value is None or value == "":
        return None
    if not isinstance(value, (str, Path)):
        raise ConfigurationError(f"Invalid path setting: {key}")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _positive_int(value: Any, *, key: str) -> int:
    if isinstance(value, bool):
        raise ConfigurationError(f"Invalid integer setting: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid integer setting: {key}") from exc
    if parsed <= 0:
        raise ConfigurationError(f"Setting must be positive: {key}")
    return parsed


def _read_toml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        with path.open("rb") as handle:
            document = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigurationError("Configuration file does not exist") from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError("Configuration file could not be read") from exc
    app = document.get("app", {})
    models = document.get("models", {})
    if not isinstance(app, dict) or not isinstance(models, dict):
        raise ConfigurationError("Configuration sections must be TOML tables")
    unknown = (set(app) - {"data_dir", "max_file_bytes", "max_repo_bytes", "max_repo_files", "max_archive_ratio", "memory_budget_bytes", "log_level"}) | (
        set(models) - {
            "answer_model_id", "answer_model_path", "simple_model_id", "simple_model_path",
            "analytical_model_id", "analytical_model_path", "embedding_model_id", "embedding_model_path",
        }
    )
    if unknown:
        raise ConfigurationError("Configuration contains unsupported keys")
    return {**app, **models}


def load_config(
    config_path: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load and validate config without creating directories or reading secrets."""
    env = os.environ if environ is None else environ
    configured_path = config_path if config_path is not None else env.get("REPOCHAT_CONFIG")
    path = _resolve_path(configured_path, base=PROJECT_ROOT, key="config_path") if configured_path else None
    values = _read_toml(path)

    for key, env_name in _ENV_KEYS.items():
        if env_name in env:
            values[key] = env[env_name]

    data_dir = _resolve_path(values.get("data_dir", PROJECT_ROOT / "data"), base=PROJECT_ROOT, key="data_dir")
    assert data_dir is not None
    if data_dir.exists() and not data_dir.is_dir():
        raise ConfigurationError("Data directory points to a file")

    max_file_bytes = _positive_int(values.get("max_file_bytes", 20 * 1024 * 1024), key="max_file_bytes")
    max_repo_bytes = _positive_int(values.get("max_repo_bytes", 2 * 1024**3), key="max_repo_bytes")
    max_repo_files = _positive_int(values.get("max_repo_files", 10000), key="max_repo_files")
    max_archive_ratio = _positive_int(values.get("max_archive_ratio", 100), key="max_archive_ratio")
    memory_budget_bytes = _positive_int(values.get("memory_budget_bytes", 4 * 1024**3), key="memory_budget_bytes")
    if max_file_bytes > max_repo_bytes:
        raise ConfigurationError("Per-file limit cannot exceed repository limit")

    answer_model_id = values.get("answer_model_id", "unsloth/Qwen3-1.7B-unsloth-bnb-4bit")
    embedding_model_id = values.get("embedding_model_id", "intfloat/multilingual-e5-small")
    simple_model_id = values.get("simple_model_id")
    analytical_model_id = values.get("analytical_model_id")
    log_level = str(values.get("log_level", "INFO")).upper()
    if not isinstance(answer_model_id, str) or not answer_model_id.strip():
        raise ConfigurationError("Answer model ID must be a non-empty string")
    for slot_name, model_id in (("simple_model_id", simple_model_id), ("analytical_model_id", analytical_model_id)):
        if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
            raise ConfigurationError(f"{slot_name} must be a non-empty string when configured")
    if not isinstance(embedding_model_id, str) or not embedding_model_id.strip():
        raise ConfigurationError("Embedding model ID must be a non-empty string")
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigurationError("Log level is not supported")

    return AppConfig(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        max_file_bytes=max_file_bytes,
        max_repo_bytes=max_repo_bytes,
        max_repo_files=max_repo_files,
        max_archive_ratio=max_archive_ratio,
        memory_budget_bytes=memory_budget_bytes,
        answer_model_id=answer_model_id.strip(),
        answer_model_path=_resolve_path(
            values.get("answer_model_path", PROJECT_ROOT / "models" / "Qwen3-1.7B-4bit"),
            base=PROJECT_ROOT,
            key="answer_model_path",
        ),
        simple_model_id=simple_model_id.strip() if isinstance(simple_model_id, str) else None,
        simple_model_path=_resolve_path(
            values.get("simple_model_path"), base=PROJECT_ROOT, key="simple_model_path",
        ),
        analytical_model_id=analytical_model_id.strip() if isinstance(analytical_model_id, str) else None,
        analytical_model_path=_resolve_path(
            values.get("analytical_model_path"), base=PROJECT_ROOT, key="analytical_model_path",
        ),
        embedding_model_id=embedding_model_id.strip(),
        embedding_model_path=_resolve_path(
            values.get("embedding_model_path", PROJECT_ROOT / "models" / "multilingual-e5-small"),
            base=PROJECT_ROOT,
            key="embedding_model_path",
        ),
        log_level=log_level,
    )

