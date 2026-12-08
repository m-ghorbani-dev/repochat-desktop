# Retrieval cache

The cache key combines a repository snapshot hash with a normalized query.
The loader reads the matching response from the local SQLite retrieval cache.

در این نمونه، تابع `load_cache` پاسخ ذخیره‌شده را از پایگاه SQLite می‌خواند.
