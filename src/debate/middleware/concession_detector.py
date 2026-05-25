"""ConcessionDetectorMiddleware — detects concession language in agent output.

Hooks `wrap_model_call`. After the agent's response (i.e. after `handler`
returns), scans the assistant text for phrases indicating the agent is
conceding ground to the other side. If detected, increments this agent's
counter in the shared DriftTracker. BiasReminderMiddleware reads that
counter on the next call to raise reminder intensity.

Detection is deliberately simple — case-insensitive substring matching —
so behavior stays predictable and easy to iterate on.
"""
from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage

from debate.middleware.drift_tracker import DriftTracker

_CONCESSION_PATTERNS: tuple[str, ...] = (
    "you're right",
    "you are right",
    "you make a valid point",
    "valid point",
    "good point",
    "fair point",
    "i have to admit",
    "i concede",
    "perhaps i was wrong",
    "i was wrong",
    "that is correct",
    "i agree with",
)


def _response_text(response) -> str:
    if isinstance(response, AIMessage):
        return str(response.content)
    result = getattr(response, "result", None)
    if isinstance(result, (list, tuple)) and result:
        last = result[-1]
        content = getattr(last, "content", None)
        if content is not None:
            return str(content)
    content = getattr(response, "content", None)
    if content is not None:
        return str(content)
    return ""


def _contains_concession(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in _CONCESSION_PATTERNS)


class ConcessionDetectorMiddleware(AgentMiddleware):
    def __init__(self, role: str, tracker: DriftTracker) -> None:
        self.role = role
        self.tracker = tracker

    def wrap_model_call(self, request, handler):
        response = handler(request)
        if _contains_concession(_response_text(response)):
            self.tracker.increment(self.role)
        return response
