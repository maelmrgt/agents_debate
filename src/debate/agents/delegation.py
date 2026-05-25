"""Wrap a sub-agent as a delegation tool the moderator can call.

Two modes:

- `isolated` (Variant A): the sub-agent sees only the `task` string.
- `shared`   (Variant B): the parent's full message history is prepended to
  the sub-agent's input, so it can see all prior turns directly.

In both modes the sub-agent's checkpoint thread is fresh; sharing happens at
the input-message level, not via shared thread IDs.
"""
from __future__ import annotations

import uuid
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.prebuilt import InjectedState


def _shared_history(state: dict) -> list:
    messages = list(state.get("messages", []))
    while messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
        messages.pop()
    return messages


def make_delegate(
    sub_agent,
    name: str,
    description: str,
    *,
    mode: Literal["isolated", "shared"] = "isolated",
) -> BaseTool:
    def delegate(task: str, state: Annotated[dict, InjectedState]) -> str:
        thread_id = f"{mode}::{name}::{uuid.uuid4()}"
        parent_messages = _shared_history(state) if mode == "shared" else []
        result = sub_agent.invoke(
            {"messages": parent_messages + [HumanMessage(content=task)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return result["messages"][-1].content

    return StructuredTool.from_function(
        func=delegate,
        name=name,
        description=description,
    )
