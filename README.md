# RepoChat

**RepoChat** یک دستیار دسکتاپ محلی برای پرسش‌وپاسخ دربارهٔ کد و مستندات مخزن‌های نرم‌افزاری است. پوشه یا ZIP مخزن را وارد کنید، شواهد مرتبط را جست‌وجو کنید و پاسخ را همراه ارجاع به فایل و محدودهٔ خط یا صفحه ببینید.

## قابلیت‌ها

- داشبورد فارسی PySide6 برای مدیریت مخزن، session، گفت‌وگو، تنظیمات و رویدادهای workflow
- دریافت مخزن از پوشه یا ZIP و ساخت snapshot محلی
- استخراج متن و نمادهای کد، سپس جست‌وجوی معنایی E5، برداری FAISS، واژگانی BM25 و نماد/مسیر
- هماهنگی مراحل با LangGraph و نمایش وضعیت اجرا در رابط
- پاسخ‌گویی با مدل Qwen محلی و نمایش ارجاع‌های مبتنی بر شواهد
- ذخیرهٔ تاریخچه در SQLite و مرور جدول‌ها و رکوردهای محلی از داخل برنامه
- عدم اجرای فایل‌های مخزن واردشده و عدم دانلود خودکار مدل هنگام اجرای برنامه

## تصاویر برنامه

### گفت‌وگو با مخزن

![گفت‌وگو با مخزن و پاسخ نمونه](docs/images/chat-answer.png)

### گردش‌کار و وضعیت اجرا

![مراحل workflow، وضعیت اجرا و شواهد بازیابی‌شده](docs/images/workflow.png)

### تنظیم مدل‌های محلی

![تنظیم مسیر مدل زبانی و embedding](docs/images/settings.png)

## اجرای دستی با Qwen3-1.7B

رابط گرافیکی با checkpoint محلی `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` در مسیر `models/Qwen3-1.7B-4bit` به‌صورت دستی اجرا و بررسی شد. در یک پرسش نمونه دربارهٔ پوشه‌های ریشهٔ مخزن، برنامه پاسخ نمایش داد. در یک اجرای ثبت‌شدهٔ workflow نیز وضعیت job و اعتبارسنجی `completed` بود و پنل ۵ شاهد بازیابی‌شده را نشان می‌داد. این موارد نتیجهٔ اجرای دستی رابط هستند؛ آزمون‌های خودکار `pytest` جداگانه‌اند و دستورشان در [راهنمای آزمون‌ها](docs/GITHUB_GUIDE_FA.md#tests) آمده است.

## شروع سریع

راهنمای کامل نصب، دریافت وزن‌های دقیق مدل، تنظیم مسیرها و اجرای برنامه در [راهنمای راه‌اندازی](docs/GITHUB_GUIDE_FA.md) آمده است. خلاصهٔ فرمان‌ها:

    conda create -n repochat python=3.12 -y
    conda activate repochat
    # ابتدا PyTorch متناسب با CUDA سیستم را از selector رسمی نصب کنید.
    python -m pip install -r requirements.txt
    python -m pip install --upgrade huggingface_hub

وزن‌های Qwen و E5 را طبق راهنما در پوشهٔ models قرار دهید، سپس:

    cp config.example.toml config.toml
    export REPOCHAT_CONFIG="$PWD/config.toml"
    python -m app.ui.repoc_dashboard

## اسناد

- [راهنمای نصب و اجرای کامل](docs/GITHUB_GUIDE_FA.md)
- [معماری و جریان داده](docs/GITHUB_GUIDE_FA.md#architecture)
- [فایل‌ها و اجزای اصلی](docs/GITHUB_GUIDE_FA.md#files)
- [روش آماده‌سازی مخزن](docs/GITHUB_GUIDE_FA.md#data)
- [قواعد پالایش ورودی، حذف قطعه‌های تکراری و بازآزمایی](docs/REPOSITORY_INDEXING_FA.md)

## ساختار اصلی

    app/                    برنامهٔ دسکتاپ، مدل، retrieval، safety و workflow
    config/                 پیکربندی و دادهٔ کالیبراسیون آستانهٔ بازیابی
    config.example.toml     تنظیمات نمونه و مسیر محلی مدل‌ها
    requirements*.txt       dependencyهای اجرا، توسعه و grammarهای اختیاری
    scripts/                پیش‌بررسی محیط و ابزارهای ارزیابی
    tests/                  آزمون‌های ماژولی و قرارداد رابط
    persian-rag-main/       وابستگی محلی persian_rag که در نصب استفاده می‌شود
    docs/                   راهنمای استفاده و مستندات پروژه

وزن‌های مدل، cache، پایگاه‌داده و indexهای تولیدشده داده‌های محلی هستند و در Git نگهداری نمی‌شوند. مجوز نرم‌افزار RepoChat باید پیش از انتشار توسط مالک پروژه تعیین و در فایل ریشهٔ LICENSE ثبت شود؛ مجوز dependencyها و مدل‌ها جداگانه است.
