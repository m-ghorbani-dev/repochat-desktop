# RepoChat — راهنمای عمومی پروژه

RepoChat یک برنامهٔ دسکتاپ محلی برای پرسش‌وپاسخ دربارهٔ مخزن نرم‌افزاری است. رابط PySide6 مخزن و session را مدیریت می‌کند؛ pipeline متن و نمادها را استخراج و نمایه‌سازی می‌کند؛ مدل زبانی محلی بر پایهٔ شواهد بازیابی‌شده پاسخ می‌دهد و ارجاع‌ها در برنامه نمایش داده می‌شوند.

## قابلیت‌ها

- ورود مخزن از پوشهٔ محلی یا ZIP و ساخت snapshot برای پردازش
- استخراج محتوای متنی و نمادهای Python و استفاده از grammarهای اختیاری Tree-sitter
- جست‌وجوی ترکیبی با embedding چندزبانهٔ E5، FAISS، BM25 و تطبیق مسیر/نماد
- گردش اجرای مرحله‌ای با LangGraph، ثبت وضعیت و رویدادها
- تولید محلی با checkpoint چهار‌بیتی Qwen و نمایش پاسخ و ارجاع‌های فایل/خط/صفحه
- ذخیرهٔ مخزن‌ها، sessionها، پیام‌ها، jobها و رویدادها در SQLite
- مرور جدول‌ها و رکوردهای SQLite از طریق داشبورد
- استفاده بدون API پولی و بدون دانلود خودکار وزن‌ها هنگام اجرای برنامه

<a id="architecture"></a>
## معماری و جریان داده

~~~mermaid
flowchart LR
    U[داشبورد PySide6] --> W[Workflow با LangGraph]
    W --> I[ورود پوشه یا ZIP]
    I --> S[اعتبارسنجی و snapshot محلی]
    S --> P[استخراج متن و نماد]
    P --> X[Chunk و ساخت index]
    X --> R[بازیابی E5/FAISS + BM25 + مسیر/نماد]
    R --> V[ساخت شواهد و ارجاع]
    V --> M[مدل Qwen محلی]
    M --> C[اعتبارسنجی ساختار و ارجاع]
    C --> U
    W <--> D[(SQLite)]
    X --> F[(فایل‌های index محلی)]
~~~

در ورود مخزن، فایل‌ها اسکن و به snapshot مدیریت‌شده کپی می‌شوند. parser متن، محدوده‌های خط/صفحه و اطلاعات ساختاری پشتیبانی‌شده را استخراج می‌کند. indexهای واژگانی و برداری برای جست‌وجو ساخته می‌شوند. هنگام پرسش، workflow شواهد مرتبط را بازیابی می‌کند، پاسخ مدل را می‌سازد و ارجاع‌های آن را با evidence همان درخواست تطبیق می‌دهد. محتوای مخزن برای اجرا یا import به کار نمی‌رود.

## نیازمندی‌ها

- Python 3.12؛ محیط Conda یا venv توصیه می‌شود.
- مسیر نصب مرجع، Linux 64-bit است.
- برای تولید با checkpoint پیش‌فرض چهار‌بیتی: GPU انویدیا با driver/CUDA سازگار و build متناسب PyTorch لازم است. PyTorch را با [انتخاب‌گر رسمی](https://pytorch.org/get-started/locally/) نصب کنید.
- برای اولین نصب dependencyها و دریافت اولیهٔ مدل‌ها اتصال اینترنت لازم است. پس از آماده‌شدن فایل‌ها، خود برنامه برای inference از مسیرهای محلی استفاده می‌کند.
- فضای دیسک برای environment، مخزن‌ها، indexها و مدل‌ها در نظر بگیرید. وزن پیش‌فرض Qwen حدود 1.42 GB و E5-small حدود 471 MB است.

## نصب و راه‌اندازی

### 1. دریافت کد

از دکمهٔ **Code → Clone** در GitHub فرمان HTTPS یا SSH مخزن را بردارید، اجرا کنید و وارد پوشهٔ repository شوید. ادامهٔ مراحل باید از همان ریشه اجرا شود؛ پوشه‌ای که فایل‌های requirements.txt و app/ در آن قرار دارند.

پوشهٔ persian-rag-main بخشی از این repository است و dependency محلی پروژه را فراهم می‌کند؛ آن را از کنار requirements.txt جابه‌جا نکنید.

### 2. ساخت محیط

    conda create -n repochat python=3.12 -y
    conda activate repochat
    python -m pip install --upgrade pip

### 3. نصب PyTorch و dependencyها

از [راهنمای رسمی PyTorch](https://pytorch.org/get-started/locally/) نسخهٔ سازگار با سیستم‌عامل، Python و CUDA را انتخاب و نصب کنید. سپس از ریشهٔ پروژه اجرا کنید:

    python -m pip install -r requirements.txt

برای اجرای آزمون‌های پروژه، dependencyهای توسعه را نصب کنید؛ این manifest شامل runtime نیز هست:

    python -m pip install -r requirements-dev.txt

Grammarهای Tree-sitter برای استخراج ساختاری زبان‌های اضافی اختیاری‌اند:

    python -m pip install -r requirements-grammars.txt

### 4. دریافت مدل‌های محلی

مدل‌ها داخل repository نیستند و برنامه آن‌ها را خودکار دانلود نمی‌کند. از ریشهٔ پروژه، checkpoint پیش‌فرض و embedding را در مسیرهای ثبت‌شده دریافت کنید. CLI با نام hf همراه huggingface_hub عرضه می‌شود؛ اگر فرمان آن موجود نیست، ابتدا دستور زیر را اجرا کنید. شناسه‌ها و revisionها با تنظیم نمونه هماهنگ شده‌اند. دستور hf download از revision و local-dir پشتیبانی می‌کند ([راهنمای CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)).

    python -m pip install --upgrade huggingface_hub

    hf download unsloth/Qwen3-1.7B-unsloth-bnb-4bit \
      --revision a972f4304f86a0a705d35b378d7a7675d58063a7 \
      --local-dir models/Qwen3-1.7B-4bit

    hf download intfloat/multilingual-e5-small \
      config.json model.safetensors tokenizer.json tokenizer_config.json \
      special_tokens_map.json sentencepiece.bpe.model modules.json \
      sentence_bert_config.json 1_Pooling/config.json \
      --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
      --local-dir models/multilingual-e5-small

شناسه‌ها و صفحهٔ revisionهای به‌کاررفته: [Qwen3-1.7B چهار‌بیتی](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit/tree/a972f4304f86a0a705d35b378d7a7675d58063a7) و [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3). صفحهٔ Qwen مجوز Apache-2.0 و صفحهٔ E5 مجوز MIT را اعلام می‌کند؛ هنگام دریافت، شرایط همان revision را بررسی کنید.

### 5. تنظیم مسیرها

تنظیم نمونه با مسیرهای بالا منطبق است. آن را به فایل شخصی تبدیل و مسیرش را معرفی کنید:

    cp config.example.toml config.toml
    export REPOCHAT_CONFIG="$PWD/config.toml"

متغیر REPOCHAT_CONFIG را در هر shell جدید هم تنظیم کنید. مسیرهای نسبی مدل و داده نسبت به ریشهٔ پروژه resolve می‌شوند. مقادیر قابل تنظیم دیگر در config.example.toml آمده‌اند.

### 6. پیش‌بررسی و اجرای داشبورد

پیش‌بررسی محیط، نسخهٔ Python و packageها، CUDA و وجود فایل‌های checkpoint را به‌صورت JSON گزارش می‌کند؛ وزن‌ها را بارگذاری نمی‌کند:

    python scripts/preflight_environment.py \
      --checkpoint models/Qwen3-1.7B-4bit \
      --output /tmp/repochat-preflight.json

داشبورد را از ریشهٔ پروژه اجرا کنید:

    python -m app.ui.repoc_dashboard

### 7. استفادهٔ اولیه

1. در داشبورد یک پوشه یا ZIP مخزن انتخاب کنید.
2. پردازش مخزن و وضعیت مرحله‌ها را دنبال کنید.
3. session بسازید یا انتخاب کنید و پرسش فارسی یا انگلیسی بفرستید.
4. پاسخ، وضعیت workflow و ارجاع‌های فایل و خط/صفحه را بررسی کنید.
5. از پنل SQLite برای دیدن جدول‌ها و رکوردهای محلی استفاده کنید.

<a id="tests"></a>
## آزمون‌های نرم‌افزاری

از محیط توسعه و ریشهٔ پروژه:

    QT_QPA_PLATFORM=offscreen python -m pytest -q

آزمون‌های unit و UI روی قراردادهای ماژول‌ها و رفتارهای قابل شبیه‌سازی متمرکزند. برای بازبینی گرافیکی، برنامه را در محیط دسکتاپ اجرا کنید. اسکریپت‌های scripts/run_p12_assessment.py و scripts/replay_saved_evidence.py ابزارهای جداگانهٔ ارزیابی هستند؛ دادهٔ ارزیابی در docs/evaluation/ قرار دارد و خروجی‌های اجرای محلی در docs/evaluation/results/ نگهداری می‌شوند.

<a id="data"></a>
## آماده‌سازی و حریم خصوصی داده

- ورودی پوشه/ZIP اعتبارسنجی می‌شود و snapshot داخلی با manifest و hash ساخته می‌شود.
- متن، Markdown، کد و قالب‌های پشتیبانی‌شده استخراج می‌شوند؛ PDF و DOCX مسیر parser مخصوص دارند.
- فایل‌های مخزن به‌عنوان داده پردازش می‌شوند و اجرا یا import نمی‌شوند.
- SQLite، snapshotها، extractionها، indexها و cache embedding در data/ قرار می‌گیرند.
- مدل‌ها در models/ و cache Hugging Face در مسیرهای محلی خود کاربر قرار دارند.
- تاریخچهٔ گفت‌وگو و مسیرهای مخزن دادهٔ کاربر هستند؛ پیش از اشتراک‌گذاری از افزودن DB، log، cache، token و فایل تنظیم شخصی به Git مطمئن شوید.

<a id="files"></a>
## فایل‌های اصلی

| مسیر | کاربرد |
|---|---|
| app/ui/repoc_dashboard/ | داشبورد، چت، تنظیمات، نمایش workflow و مرورگر SQLite |
| app/core/config.py | بارگذاری و اعتبارسنجی تنظیمات TOML و environment |
| app/repositories/ingest.py | ورود پوشه/ZIP و ساخت snapshot |
| app/parsers/ | استخراج متن، صفحه/خط و نمادهای ساختاری |
| app/indexing/ | chunking، embedding و ساخت/ثبت index |
| app/retrieval/service.py | بازیابی evidence و provenance ارجاع‌ها |
| app/models/chat.py | بارگذاری و اجرای مدل محلی |
| app/safety/ | قرارداد پاسخ، کفایت evidence و اعتبارسنجی ارجاع |
| app/workflows/ | اجرای LangGraph، ذخیره job و رویدادها |
| app/storage/database.py | schema و migrationهای SQLite |
| config.example.toml | تنظیمات نمونه و مسیرهای پیش‌فرض مدل |
| requirements.txt | وابستگی‌های اجرای برنامه |
| requirements-dev.txt | وابستگی‌های اجرا و pytest |
| requirements-grammars.txt | grammarهای اختیاری parser |
| scripts/ و tests/ | پیش‌بررسی، ارزیابی و آزمون‌های نرم‌افزار |
| persian-rag-main/ | سورس dependency محلی persian_rag |

## مجوزها

پوشهٔ [persian-rag-main](../persian-rag-main/) شامل [مجوز MIT dependency](../persian-rag-main/LICENSE) است. وزن‌های Qwen و E5 جداگانه دریافت می‌شوند و تابع مجوزهای مخزن مدل‌اند؛ لینک و وضعیت مجوز هر مدل در صفحهٔ Hugging Face مشخص شده است. مجوز اصلی RepoChat را مالک پروژه تعیین می‌کند و در فایل LICENSE ریشه قرار می‌دهد. مجوز RepoChat از مجوز dependency یا مدل‌ها استنتاج نمی‌شود.
