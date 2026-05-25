"""Pull structured pieces out of a finished debate's message list."""
from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


@dataclass(frozen=True)
class DebateOutputs:
    advocate_outputs: list[str]
    skeptic_outputs: list[str]
    synthesis: str


def extract_debate(messages: list[BaseMessage]) -> DebateOutputs:
    advocate: list[str] = []
    skeptic: list[str] = []
    synthesis = ""
    for msg in messages:
        if isinstance(msg, ToolMessage):
            if msg.name == "call_advocate":
                advocate.append(str(msg.content))
            elif msg.name == "call_skeptic":
                skeptic.append(str(msg.content))
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            synthesis = str(msg.content)
    return DebateOutputs(advocate, skeptic, synthesis)
