"""BiasReminderMiddleware — defends against consensus drift.

Hooks `wrap_model_call`. Before each model call by the advocate or skeptic,
injects a transient SystemMessage reminding the agent of its assigned
position. Intensity is determined by a combined score:

    score = turn_number + concessions_so_far

`turn_number` is derived from the request's message history (counting
ToolMessages whose `name` matches this agent's delegation tool).
`concessions_so_far` is read from a shared DriftTracker that
ConcessionDetectorMiddleware writes to after each call. The score is
mapped to one of `gentle / medium / aggressive / severe`, capped at the top.

The injected SystemMessage is visible only for this model call; it is not
written back into the agent's `messages` state.
"""
from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage, ToolMessage

from debate.middleware.drift_tracker import DriftTracker

_INTENSITY_ORDER = ("gentle", "medium", "aggressive", "severe")


def _pick_intensity(score: int) -> str:
    return _INTENSITY_ORDER[min(score - 1, len(_INTENSITY_ORDER) - 1)]


class BiasReminderMiddleware(AgentMiddleware):
    def __init__(
        self,
        role: str,
        reminders: dict[str, str],
        tracker: DriftTracker | None = None,
    ) -> None:
        self.role = role
        self.tool_name = f"call_{role}"
        self.reminders = reminders
        self.tracker = tracker

    def wrap_model_call(self, request, handler):
        prior_turns = sum(
            1
            for m in request.messages
            if isinstance(m, ToolMessage) and m.name == self.tool_name
        )
        turn = prior_turns + 1
        concessions = self.tracker.get(self.role) if self.tracker else 0
        text = self.reminders.get(_pick_intensity(turn + concessions))
        if text:
            request.messages = [SystemMessage(content=text)] + list(request.messages)
        return handler(request)
