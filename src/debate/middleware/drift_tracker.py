"""Shared mutable state for middleware coordination.

A DriftTracker is instantiated once per debate and passed into every
middleware that needs to share state. `ConcessionDetectorMiddleware` writes
to it (post-call); `BiasReminderMiddleware` reads from it (pre-call). The
two middleware classes never reference each other directly — they only see
the tracker. Lifetime is one debate, so counters don't leak across runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DriftTracker:
    concessions: dict[str, int] = field(default_factory=dict)

    def increment(self, role: str) -> None:
        self.concessions[role] = self.concessions.get(role, 0) + 1

    def get(self, role: str) -> int:
        return self.concessions.get(role, 0)
