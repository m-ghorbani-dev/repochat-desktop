"""Small bootstrap entry point for the application foundation."""

from __future__ import annotations

import os
import sys

# The supported local runtime is PyTorch. Set these before future model imports.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from app.core.config import load_config
from app.core.errors import AppError
from app.core.logging import configure_logging, log_event, request_context
from app.storage.database import check_database, initialize_database


def main() -> int:
    logger = configure_logging()
    with request_context() as request_id:
        try:
            config = load_config()
            logger.setLevel(config.log_level)
            initialize_database(config.database_path)
            schema_version = check_database(config.database_path)
            log_event(logger, "bootstrap_ready", component="bootstrap", outcome="success", schema_version=schema_version)
            print(f"Application foundation ready (schema v{schema_version}, request {request_id}).")
            return 0
        except AppError as exc:
            log_event(logger, "bootstrap_failed", component="bootstrap", outcome="error", error_type=type(exc).__name__, code=exc.code)
            print(f"Application setup failed: {exc.user_message} (request {request_id})", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
