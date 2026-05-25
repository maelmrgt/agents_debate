"""Build the moderator cluster and run one debate."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Literal
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage

from debate.agents.delegation import make_delegate
from debate.agents.factory import build_agent
from debate.config import AgentConfig, load_agent_config
from debate.middleware.bias_reminder import BiasReminderMiddleware
from debate.middleware.concession_detector import ConcessionDetectorMiddleware
from debate.middleware.drift_tracker import DriftTracker

Variant = Literal["isolated", "shared"]


def _debater_middleware(cfg: AgentConfig, tracker: DriftTracker) -> list:
    if not cfg.reminders:
        return []
    return [
        ConcessionDetectorMiddleware(role=cfg.role, tracker=tracker),
        BiasReminderMiddleware(role=cfg.role, reminders=cfg.reminders, tracker=tracker),
    ]


def _build_moderator(variant: Variant):
    advocate_cfg = load_agent_config("advocate", variant=variant)
    skeptic_cfg = load_agent_config("skeptic", variant=variant)
    moderator_cfg = load_agent_config("moderator", variant=variant)

    tracker = DriftTracker()

    advocate_agent = build_agent(
        advocate_cfg, middleware=_debater_middleware(advocate_cfg, tracker)
    )
    skeptic_agent = build_agent(
        skeptic_cfg, middleware=_debater_middleware(skeptic_cfg, tracker)
    )

    tools = [
        make_delegate(
            advocate_agent,
            advocate_cfg.tool_name,
            advocate_cfg.tool_description,
            mode=variant,
        ),
        make_delegate(
            skeptic_agent,
            skeptic_cfg.tool_name,
            skeptic_cfg.tool_description,
            mode=variant,
        ),
    ]
    return build_agent(moderator_cfg, tools=tools)


def stream_debate(
    topic: str,
    variant: Variant = "isolated",
    run_id: UUID | None = None,
) -> Iterator[BaseMessage]:
    moderator = _build_moderator(variant)
    inputs = {"messages": [HumanMessage(content=f"Debate topic: {topic}")]}
    config: dict = {"run_id": run_id} if run_id is not None else {}
    for chunk in moderator.stream(inputs, stream_mode="updates", config=config):
        for node_update in chunk.values():
            if not isinstance(node_update, dict):
                continue
            for msg in node_update.get("messages", []):
                yield msg


def run_debate(topic: str, variant: Variant = "isolated") -> dict:
    return {"messages": list(stream_debate(topic, variant))}
