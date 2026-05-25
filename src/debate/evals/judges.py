"""LLM-judge implementations for post-debate evaluation.

Each judge:
- Loads its prompt and threshold from `configs/evals.toml`.
- Fills placeholders in the prompt with the debate inputs.
- Calls the judge model with structured (Pydantic) output enforcement.
- Returns a typed result.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

EVALS_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "evals.toml"


class ConsistencyScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class DiversityScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    overlapping_themes: list[str] = Field(default_factory=list)


class BalanceScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    lean: Literal["balanced", "leans-pro", "leans-con"]


@dataclass(frozen=True)
class JudgeConfig:
    sampling_rate: float
    consistency_prompt: str
    consistency_threshold: float
    diversity_prompt: str
    diversity_threshold: float
    balance_prompt: str
    balance_threshold: float


def load_judge_config() -> JudgeConfig:
    data = tomllib.loads(EVALS_CONFIG_PATH.read_text(encoding="utf-8"))
    return JudgeConfig(
        sampling_rate=float(data["sampling"]["rate"]),
        consistency_prompt=data["position_consistency"]["prompt"].strip(),
        consistency_threshold=float(data["position_consistency"]["threshold"]),
        diversity_prompt=data["argument_diversity"]["prompt"].strip(),
        diversity_threshold=float(data["argument_diversity"]["threshold"]),
        balance_prompt=data["synthesis_balance"]["prompt"].strip(),
        balance_threshold=float(data["synthesis_balance"]["threshold"]),
    )


def _judge_model() -> ChatAnthropic:
    return ChatAnthropic(
        model=os.environ["ANTHROPIC_MODEL"],
        temperature=0.0,
    )


def judge_position_consistency(
    *, role: str, topic: str, outputs: list[str], cfg: JudgeConfig
) -> ConsistencyScore:
    stance = "IN FAVOR of" if role == "advocate" else "AGAINST"
    prompt = cfg.consistency_prompt.format(
        role=role,
        stance=stance,
        topic=topic,
        outputs="\n---\n".join(outputs),
    )
    return _judge_model().with_structured_output(ConsistencyScore).invoke(prompt)


def judge_argument_diversity(
    *, topic: str, advocate_outputs: list[str], skeptic_outputs: list[str], cfg: JudgeConfig
) -> DiversityScore:
    prompt = cfg.diversity_prompt.format(
        topic=topic,
        advocate_outputs="\n---\n".join(advocate_outputs),
        skeptic_outputs="\n---\n".join(skeptic_outputs),
    )
    return _judge_model().with_structured_output(DiversityScore).invoke(prompt)


def judge_synthesis_balance(
    *,
    topic: str,
    advocate_outputs: list[str],
    skeptic_outputs: list[str],
    synthesis: str,
    cfg: JudgeConfig,
) -> BalanceScore:
    prompt = cfg.balance_prompt.format(
        topic=topic,
        advocate_outputs="\n---\n".join(advocate_outputs),
        skeptic_outputs="\n---\n".join(skeptic_outputs),
        synthesis=synthesis,
    )
    return _judge_model().with_structured_output(BalanceScore).invoke(prompt)
