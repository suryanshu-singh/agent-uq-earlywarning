import re
import time
from collections import deque


class DailyQuotaExhausted(Exception):
    """Raised when a provider reports a per-day (not per-minute) quota
    exhausted - retrying within the same session is futile, so callers
    should stop cleanly rather than let this exhaust max_retries."""


def with_retry(fn, max_retries=6, base_delay=2.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if _is_daily_quota_error(e):
                raise DailyQuotaExhausted(str(e)) from e
            if attempt == max_retries - 1:
                raise
            wait = _parse_retry_delay(e) or base_delay * (2**attempt)
            print(f"  retrying after error: {e} (waiting {wait:.0f}s)")
            time.sleep(wait)


def _is_daily_quota_error(exc) -> bool:
    """Both Gemini ("GenerateRequestsPerDayPerProjectPerModel" - camelCase,
    no space) and Groq ("tokens per day (TPD)" - plain English, with space)
    name the daily quota distinctly from their per-minute ("PerMinute"/RPM/
    TPM) messages - confirmed from actual 429 responses seen during this
    project, not guessed. Space-insensitive so it catches both phrasings."""
    return "perday" in str(exc).lower().replace(" ", "")


def _parse_retry_delay(exc) -> float | None:
    """APIs that 429 often tell you exactly how long to wait - use that
    instead of guessing with exponential backoff. Handles both Gemini's
    "retry in 29.9s" and Groq's "try again in 2m47.6s" phrasings."""
    match = re.search(r"(?:retry|try again) in (?:(\d+)m)?([\d.]+)s", str(exc), re.IGNORECASE)
    if not match:
        return None
    minutes = float(match.group(1)) if match.group(1) else 0.0
    seconds = float(match.group(2))
    return minutes * 60 + seconds + 1.0


class RateLimiter:
    """Proactively spaces calls to stay under a requests-per-minute quota,
    instead of firing bursts and reacting to 429s after the fact."""

    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self._timestamps: deque[float] = deque()

    def wait(self):
        self._evict_stale()
        if len(self._timestamps) >= self.max_per_minute:
            sleep_for = 60 - (time.monotonic() - self._timestamps[0]) + 0.5
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._evict_stale()
        self._timestamps.append(time.monotonic())

    def _evict_stale(self):
        now = time.monotonic()
        while self._timestamps and now - self._timestamps[0] > 60:
            self._timestamps.popleft()
