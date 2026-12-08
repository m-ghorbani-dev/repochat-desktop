import sqlite3


def make_cache_key(repository_hash, query):
    """Build the stable key used to scope cached retrieval results."""
    return f"{repository_hash}:{query.strip().casefold()}"


def load_cache(database_path, cache_key):
    """Read one cached response from the SQLite cache table."""
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT response FROM retrieval_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    return row[0] if row else None
