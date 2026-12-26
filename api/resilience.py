"""V3.8 Enterprise Resilience & Observability Primitives:
- BridgeCircuitBreaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED; counts ONLY network/timeout/5xx, NEVER 4xx)
- Bounded Zero-PII TTLCache (LRU+TTL strictly for SOP KB & (role, dept) aggregate summaries; sync invalidation on writes)
- RuntimeMetrics (total_requests, status_4xx, status_5xx, p50_ms, p95_ms, uptime_sec)
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Any


class BridgeCircuitBreaker:
    """Thread-safe 3-state circuit breaker for outbound :8000 -> :8080 bridge delivery.

    State transitions:
      CLOSED --(consecutive_failures >= failure_threshold)--> OPEN
      OPEN --(cooldown_seconds elapsed)--> HALF_OPEN (single probe permitted)
      HALF_OPEN --(probe succeeds)--> CLOSED
      HALF_OPEN --(probe fails)--> OPEN

    CRITICAL INVARIANT: Only network errors, timeouts, and HTTP 5xx count as failures.
    HTTP 4xx responses (client/auth/validation errors) NEVER trip the breaker!
    """

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 15.0) -> None:
        self.failure_threshold: int = max(1, int(failure_threshold))
        self.cooldown_seconds: float = max(0.05, float(cooldown_seconds))
        self._lock = threading.Lock()
        self._state: str = "CLOSED"
        self._consecutive_failures: int = 0
        self._total_failures: int = 0
        self._total_short_circuits: int = 0
        self._opened_at: float | None = None
        self._last_error: str = ""

    def _current_state_unlocked(self, now: float) -> str:
        if self._state == "OPEN" and self._opened_at is not None:
            if (now - self._opened_at) >= self.cooldown_seconds:
                self._state = "HALF_OPEN"
        return self._state

    @property
    def state(self) -> str:
        with self._lock:
            return self._current_state_unlocked(time.monotonic())

    def allow_request(self, *, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            st = self._current_state_unlocked(t)
            if st == "OPEN":
                self._total_short_circuits += 1
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_at = None
            self._last_error = ""

    def record_failure(self, error: str = "", *, now: float | None = None) -> str:
        """Record a network error, timeout, or 5xx upstream failure."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._total_failures += 1
            self._consecutive_failures += 1
            self._last_error = str(error)[:180]
            if self._state == "HALF_OPEN" or self._consecutive_failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = t
            return self._state

    def record_http_status(self, status_code: int, error: str = "", *, now: float | None = None) -> str:
        """Classify HTTP status: 2xx->success, 5xx->failure, 4xx->non-tripping neutral."""
        code = int(status_code)
        if 200 <= code < 300:
            self.record_success()
            return "CLOSED"
        if code >= 500:
            return self.record_failure(error or f"HTTP {code}", now=now)
        # 4xx client errors MUST NOT trip the circuit breaker
        with self._lock:
            return self._current_state_unlocked(time.monotonic() if now is None else float(now))

    def reset(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._opened_at = None
            self._last_error = ""

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            st = self._current_state_unlocked(now)
            cooldown_rem = 0.0
            if st == "OPEN" and self._opened_at is not None:
                cooldown_rem = max(0.0, round(self.cooldown_seconds - (now - self._opened_at), 2))
            return {
                "state": st,
                "failure_threshold": self.failure_threshold,
                "cooldown_seconds": self.cooldown_seconds,
                "consecutive_failures": self._consecutive_failures,
                "total_failures": self._total_failures,
                "total_short_circuits": self._total_short_circuits,
                "cooldown_remaining_sec": cooldown_rem,
                "last_error": self._last_error,
            }


class TTLCache:
    """Thread-safe bounded LRU+TTL cache strictly for non-PII SOP KB & (role, dept) aggregate summaries."""

    def __init__(self, max_entries: int = 256, default_ttl_seconds: float = 30.0) -> None:
        self.max_entries: int = max(8, int(max_entries))
        self.default_ttl_seconds: float = max(1.0, float(default_ttl_seconds))
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0

    def get(self, key: str) -> tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self._misses += 1
                return False, None
            exp, val = item
            if now >= exp:
                self._store.pop(key, None)
                self._misses += 1
                return False, None
            self._store.move_to_end(key)
            self._hits += 1
            return True, val

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        ttl = self.default_ttl_seconds if ttl_seconds is None else max(0.5, float(ttl_seconds))
        exp = time.monotonic() + ttl
        with self._lock:
            self._store[key] = (exp, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store.keys() if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            self._invalidations += 1
            return len(keys)

    def invalidate_all(self) -> int:
        with self._lock:
            cnt = len(self._store)
            self._store.clear()
            self._invalidations += 1
            return cnt

    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                self._store.pop(k, None)
            total = self._hits + self._misses
            hit_rate = round((self._hits / total) * 100.0, 2) if total > 0 else 0.0
            return {
                "entries": len(self._store),
                "max_entries": self.max_entries,
                "ttl_seconds": self.default_ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_percent": hit_rate,
                "invalidations": self._invalidations,
                "pii_cached": False,
            }


class RuntimeMetrics:
    """Thread-safe rolling HTTP runtime telemetry (requests, 4xx, 5xx, p50/p95 ms, uptime)."""

    def __init__(self, window_size: int = 2000) -> None:
        self._started_at: float = time.monotonic()
        self._lock = threading.Lock()
        self._total_requests: int = 0
        self._status_4xx: int = 0
        self._status_5xx: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=max(64, int(window_size)))

    def record(self, status_code: int, latency_ms: float) -> None:
        code = int(status_code)
        lat = max(0.0, float(latency_ms))
        with self._lock:
            self._total_requests += 1
            if 400 <= code < 500:
                self._status_4xx += 1
            elif code >= 500:
                self._status_5xx += 1
            self._latencies_ms.append(lat)

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
        idx = max(0, min(len(sorted_vals) - 1, idx))
        return round(sorted_vals[idx], 2)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            return {
                "total_requests": self._total_requests,
                "status_4xx": self._status_4xx,
                "status_5xx": self._status_5xx,
                "p50_ms": self._percentile(lats, 50.0),
                "p95_ms": self._percentile(lats, 95.0),
                "sample_window": len(lats),
                "uptime_sec": round(time.monotonic() - self._started_at, 2),
            }


# Process-wide singletons
bridge_circuit_breaker = BridgeCircuitBreaker(failure_threshold=3, cooldown_seconds=15.0)
aggregate_ttl_cache = TTLCache(max_entries=256, default_ttl_seconds=30.0)
runtime_metrics = RuntimeMetrics(window_size=2000)
