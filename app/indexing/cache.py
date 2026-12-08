"""Bounded, persistent cache for local document embeddings."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Iterable


DEFAULT_MAX_BYTES = 1024 * 1024 * 1024


class EmbeddingCache:
    """SQLite cache keyed by model fingerprint and normalized chunk content."""

    def __init__(self, path: str | Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.connection = sqlite3.connect(self.path, timeout=10.0)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS embedding_vectors (
                cache_key TEXT PRIMARY KEY,
                dimension INTEGER NOT NULL CHECK(dimension > 0),
                vector BLOB NOT NULL,
                bytes INTEGER NOT NULL CHECK(bytes > 0),
                accessed_at REAL NOT NULL
            )"""
        )
        self.connection.commit()

    def get(self, key: str, *, dimension: int) -> list[float] | None:
        row = self.connection.execute(
            "SELECT dimension, vector FROM embedding_vectors WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        stored_dimension, payload = int(row[0]), bytes(row[1])
        if stored_dimension != dimension or len(payload) != dimension * 4:
            self.connection.execute("DELETE FROM embedding_vectors WHERE cache_key = ?", (key,))
            self.connection.commit()
            return None
        import numpy as np

        vector = np.frombuffer(payload, dtype="<f4")
        if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) == 0.0:
            self.connection.execute("DELETE FROM embedding_vectors WHERE cache_key = ?", (key,))
            self.connection.commit()
            return None
        self.connection.execute(
            "UPDATE embedding_vectors SET accessed_at = ? WHERE cache_key = ?", (time.time(), key)
        )
        self.connection.commit()
        return vector.astype("float32").tolist()

    def get_many(self, keys: list[str], *, dimension: int) -> dict[str, list[float]]:
        if not keys:
            return {}
        import numpy as np

        result: dict[str, list[float]] = {}
        now = time.time()
        # Keep well below SQLite's parameter limit even if callers change batch sizes.
        unique_keys = list(dict.fromkeys(keys))
        for offset in range(0, len(unique_keys), 400):
            batch = unique_keys[offset:offset + 400]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                f"SELECT cache_key, dimension, vector FROM embedding_vectors WHERE cache_key IN ({placeholders})",
                batch,
            ).fetchall()
            touched: list[str] = []
            invalid: list[str] = []
            for key, stored_dimension, payload in rows:
                blob = bytes(payload)
                if int(stored_dimension) != dimension or len(blob) != dimension * 4:
                    invalid.append(str(key))
                    continue
                vector = np.frombuffer(blob, dtype="<f4")
                if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) == 0.0:
                    invalid.append(str(key))
                    continue
                result[str(key)] = vector.astype("float32").tolist()
                touched.append(str(key))
            with self.connection:
                self.connection.executemany(
                    "UPDATE embedding_vectors SET accessed_at = ? WHERE cache_key = ?",
                    [(now, key) for key in touched],
                )
                self.connection.executemany(
                    "DELETE FROM embedding_vectors WHERE cache_key = ?",
                    [(key,) for key in invalid],
                )
        return result

    def put_many(self, items: Iterable[tuple[str, list[float]]]) -> None:
        now = time.time()
        rows = []
        for key, values in items:
            import numpy as np

            payload = np.asarray(values, dtype="<f4").tobytes()
            rows.append((key, len(values), payload, len(payload), now))
        if not rows:
            return
        with self.connection:
            self.connection.executemany(
                """INSERT INTO embedding_vectors(cache_key, dimension, vector, bytes, accessed_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(cache_key) DO UPDATE SET
                       dimension=excluded.dimension, vector=excluded.vector,
                       bytes=excluded.bytes, accessed_at=excluded.accessed_at""",
                rows,
            )
            self._prune()

    def _prune(self) -> None:
        total = int(self.connection.execute("SELECT COALESCE(SUM(bytes), 0) FROM embedding_vectors").fetchone()[0])
        while total > self.max_bytes:
            row = self.connection.execute(
                "SELECT cache_key, bytes FROM embedding_vectors ORDER BY accessed_at ASC LIMIT 1"
            ).fetchone()
            if row is None:
                break
            self.connection.execute("DELETE FROM embedding_vectors WHERE cache_key = ?", (row[0],))
            total -= int(row[1])

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
