"""Thread-safe in-memory cache with TTL-based expiry."""
import time
import threading
from typing import Any, Callable, Optional


class CacheManager:
    def __init__(self):
        self._store: dict[str, tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, ttl_seconds: int, compute_fn: Optional[Callable] = None) -> Any:
        with self._lock:
            now = time.time()
            if key in self._store:
                value, expires_at = self._store[key]
                if now < expires_at:
                    return value

        if compute_fn is None:
            return None

        value = compute_fn()
        with self._lock:
            self._store[key] = (value, now + ttl_seconds)
        return value

    def set(self, key: str, value: Any, ttl_seconds: int):
        with self._lock:
            self._store[key] = (value, time.time() + ttl_seconds)

    def invalidate(self, key: Optional[str] = None):
        with self._lock:
            if key is None:
                self._store.clear()
            elif key in self._store:
                del self._store[key]

    def is_fresh(self, key: str) -> bool:
        with self._lock:
            if key not in self._store:
                return False
            _, expires_at = self._store[key]
            return time.time() < expires_at

    def age_seconds(self, key: str) -> Optional[float]:
        with self._lock:
            if key not in self._store:
                return None
            _, expires_at = self._store[key]
            return max(0, expires_at - time.time())


_cache_instance = None


def get_cache() -> CacheManager:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheManager()
    return _cache_instance
