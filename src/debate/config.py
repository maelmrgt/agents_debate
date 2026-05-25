"""Load agent configurations from `configs/*.toml` into typed dataclasses."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class AgentConfig:
    name: str
    role: str
    temperature: float
    system_prompt: str
    tool_name: str | None = None
    tool_description: str | None = None
    reminders: dict[str, str] | None = None


def load_agent_config(name: str, variant: str = "isolated") -> AgentConfig:
    path = CONFIG_DIR / f"{name}.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    prompt_section = data["prompt"]
    system = prompt_section.get(f"system_{variant}") or prompt_section.get("system")
    if system is None:
        raise KeyError(
            f"No system prompt found in {name}.toml for variant={variant!r} "
            f"(looked for 'system_{variant}' and 'system')."
        )
    delegation = data.get("delegation") or {}
    middleware = data.get("middleware") or {}
    return AgentConfig(
        name=data["name"],
        role=data["role"],
        temperature=float(data["model"]["temperature"]),
        system_prompt=system.strip(),
        tool_name=delegation.get("tool_name"),
        tool_description=delegation.get("tool_description"),
        reminders=middleware.get("bias_reminder"),
    )
