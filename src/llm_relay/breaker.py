"""Stops calling a provider that keeps failing, and lets one request through from time to time to see if it is back."""

from __future__ import annotations

import time
from collections.abc import Callable


class Breaker:
    def __init__(self, failures: int, seconds: float, now: Callable[[], float] = time.monotonic):
        self.limit, self.seconds, self.now = failures, seconds, now
        self.failures = 0
        self.until = 0.0
        self.probing = False

    @property
    def state(self) -> str:
        if self.failures < self.limit:
            return "closed"
        return "open" if self.now() < self.until else "half-open"

    def allows(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open" or self.probing:
            return False
        self.probing = True
        return True

    def good(self) -> None:
        self.failures, self.probing = 0, False

    def bad(self) -> None:
        self.failures, self.probing = self.failures + 1, False
        if self.failures >= self.limit:
            self.until = self.now() + self.seconds

    def unknown(self) -> None:
        """The request ended without saying anything about the provider, for example because the client left."""
        self.probing = False
