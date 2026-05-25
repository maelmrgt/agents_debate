"""Build LangChain agents from a loaded `AgentConfig`."""
from __future__ import annotations

import os
from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import BaseTool

from debate.config import AgentConfig


def build_agent(
    config: AgentConfig,
    tools: Sequence[BaseTool] = (),
    middleware: Sequence[AgentMiddleware] = (),
):
    model = ChatAnthropic(
        model=os.environ["ANTHROPIC_MODEL"],
        temperature=config.temperature,
    )
    return create_agent(
        model=model,
        tools=list(tools),
        system_prompt=config.system_prompt,
        middleware=list(middleware),
    )
