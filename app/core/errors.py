"""Application exceptions with user-safe messages."""

from __future__ import annotations


class AppError(Exception):
    """Base error safe to summarize at an application boundary."""

    default_code = "application_error"
    default_user_message = "برنامه نتوانست این عملیات را انجام دهد."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        # `message` is for internal control flow only; callers must not log it.
        super().__init__(message or self.default_user_message)
        self.code = code or self.default_code
        self.request_id = request_id

    @property
    def user_message(self) -> str:
        return self.default_user_message


class ConfigurationError(AppError):
    """Invalid or inconsistent local application settings."""

    default_code = "configuration_error"
    default_user_message = "تنظیمات برنامه معتبر نیست؛ مقادیر را بررسی کنید."


class StorageError(AppError):
    """A safe base for local storage failures."""

    default_code = "storage_error"
    default_user_message = "ذخیره‌سازی محلی با خطا روبه‌رو شد."


class DatabaseCorruptionError(StorageError):
    """The SQLite database is unreadable or structurally invalid."""

    default_code = "database_corrupt"
    default_user_message = "پایگاه دادهٔ محلی خوانده نمی‌شود. مسیر یا سلامت فایل را بررسی کنید."


class UnsupportedSchemaVersionError(StorageError):
    """The database was created by a newer application version."""

    default_code = "database_version_unsupported"
    default_user_message = "نسخهٔ پایگاه داده با این نسخهٔ برنامه سازگار نیست."


class RepositoryIngestionError(AppError):
    """A repository input could not be safely inspected or snapshotted."""

    default_code = "repository_ingestion_error"
    default_user_message = "ورود مخزن انجام نشد؛ ورودی یا محدودیت‌های آن را بررسی کنید."


class RepositoryScopeError(RepositoryIngestionError):
    default_code = "empty_repository_scope"
    default_user_message = "هیچ فایل قابل قبولی در محدودهٔ انتخابی پیدا نشد؛ مسیرهای include در ‎.repochatignore‎ را بررسی کنید."


class IndexingError(AppError):
    """A repository index could not be built or activated safely."""

    default_code = "indexing_error"
    default_user_message = "ساخت یا بارگذاری نمایهٔ مخزن انجام نشد؛ مدل و فضای ذخیره‌سازی را بررسی کنید."


class RetrievalError(AppError):
    """A query could not be searched or its evidence could not be trusted."""

    default_code = "retrieval_error"
    default_user_message = "بازیابی شواهد انجام نشد؛ نمایه یا پرسش را بررسی کنید."


class ModelRuntimeError(AppError):
    """A local model could not be loaded or used safely."""

    default_code = "model_runtime_error"
    default_user_message = "مدل محلی آمادهٔ تولید پاسخ نیست؛ مسیر مدل و منابع سیستم را بررسی کنید."

