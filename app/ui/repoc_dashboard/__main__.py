"""اجرای برنامهٔ دسکتاپ RepoChat."""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from .dashboard import Dashboard


def main() -> int:
    """ایجاد application و اجرای پنجرهٔ داشبورد."""
    parser = argparse.ArgumentParser(description="داشبورد مستقل RepoChat")
    parser.add_argument("--demo", action="store_true", help="نمایش رویدادهای ساختگی")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    if args.demo:
        window = Dashboard(demo=True)
        window.show()
        return app.exec()

    from app.core.config import load_config
    from app.core.errors import AppError
    from app.core.logging import configure_logging, log_event
    from .runtime import create_runtime
    from .window import RepoChatWindow

    runtime = None
    try:
        logger = configure_logging()
        config = load_config()
        logger.setLevel(config.log_level)
        runtime = create_runtime(config)
        window = RepoChatWindow(runtime)
        window.show()
        return app.exec()
    except AppError as exc:
        QMessageBox.critical(None, "RepoChat آماده نشد", exc.user_message)
        return 1
    except Exception as exc:
        if "logger" in locals():
            log_event(logger, "desktop_startup_failed", component="desktop_ui", outcome="error", error_type=type(exc).__name__)
        QMessageBox.critical(None, "RepoChat آماده نشد", "راه‌اندازی برنامه ناموفق بود؛ تنظیمات و پایگاه داده را بررسی کنید.")
        return 1
    finally:
        if runtime is not None:
            runtime.close(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
