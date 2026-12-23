"""A shared daily limit of questions for the public demo."""
from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, date, datetime


def _today() -> date:
    return datetime.now(UTC).date()


class DailyLimit:
    """Counts questions of all visitors and starts again every UTC day.

    The counter lives in memory and is lost on restart, so it is a brake, not a guarantee.
    The hard limit on money must be set in the account of the LLM provider.
    """

    def __init__(self, limit: int, today: Callable[[], date] = _today):
        self.limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Use one question; False if the limit of the day is reached."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True
