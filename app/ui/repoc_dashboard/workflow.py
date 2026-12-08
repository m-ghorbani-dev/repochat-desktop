"""قرارداد رویدادها و ثابت‌های workflow داشبورد.

این ماژول تنها قرارداد داده‌ای مشترک بین backend و UI را تعریف می‌کند و
هیچ وابستگی به Qt یا سنجه‌های سیستم ندارد.
"""

from __future__ import annotations

from typing import Optional

from app.workflows.events import WorkflowEvent


STAGES = (
    "validate",
    "load_context",
    "persist_user",
    "retrieve",
    "answer_cache",
    "route",
    "generate_validate",
    "persist",
)

STAGE_LABELS = {
    "validate": "اعتبارسنجی",
    "load_context": "بارگذاری زمینه",
    "persist_user": "ذخیرهٔ پیام",
    "retrieve": "بازیابی",
    "answer_cache": "کش پاسخ",
    "route": "مسیریابی",
    "generate_validate": "تولید و اعتبارسنجی",
    "persist": "ذخیرهٔ نتیجه",
}

# وضعیت‌هایی که یک مرحله را "پایان‌یافته" در نظر می‌گیرند.
SUCCESS_STATUSES = frozenset(
    {"success", "succeeded", "completed", "passed", "accepted"}
)
# وضعیت‌هایی که یک مرحله را "در حال اجرا" نشان می‌دهند.
ACTIVE_STATUSES = frozenset({"running", "started", "active"})


