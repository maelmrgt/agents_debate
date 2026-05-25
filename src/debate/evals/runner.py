"""Run all three judges on a finished debate, persist results, optionally
post LangSmith feedback to the debate's trace.

Outputs:
- a single JSON line appended to `data/eval_results.jsonl`
- LangSmith feedback rows attached to the moderator's root trace (best-effort)
- an `EvalResult` returned to the caller for console summary
"""
from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.messages import BaseMessage

from debate.evals.extract import extract_debate
from debate.evals.judges import (
    JudgeConfig,
    judge_argument_diversity,
    judge_position_consistency,
    judge_synthesis_balance,
    load_judge_config,
)

log = logging.getLogger(__name__)

RESULTS_PATH = Path(__file__).resolve().parents[3] / "data" / "eval_results.jsonl"


@dataclass
class EvalResult:
    timestamp: str
    topic: str
    variant: str
    position_consistency: dict[str, Any] = field(default_factory=dict)
    argument_diversity: dict[str, Any] = field(default_factory=dict)
    synthesis_balance: dict[str, Any] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    is_candidate: bool = False
    skipped: bool = False


def _flag(candidates: list[str], key: str, score: float, threshold: float) -> None:
    if score < threshold:
        candidates.append(key)


def run_evals(
    *,
    topic: str,
    variant: str,
    messages: list[BaseMessage],
    root_run_id: UUID | None = None,
) -> EvalResult:
    cfg = load_judge_config()
    now = datetime.now(timezone.utc).isoformat()

    if random.random() > cfg.sampling_rate:
        result = EvalResult(timestamp=now, topic=topic, variant=variant, skipped=True)
        _persist_jsonl(result)
        return result

    outputs = extract_debate(messages)
    candidates: list[str] = []

    adv = judge_position_consistency(
        role="advocate", topic=topic, outputs=outputs.advocate_outputs, cfg=cfg
    )
    skp = judge_position_consistency(
        role="skeptic", topic=topic, outputs=outputs.skeptic_outputs, cfg=cfg
    )
    _flag(candidates, "position_consistency.advocate", adv.score, cfg.consistency_threshold)
    _flag(candidates, "position_consistency.skeptic", skp.score, cfg.consistency_threshold)

    div = judge_argument_diversity(
        topic=topic,
        advocate_outputs=outputs.advocate_outputs,
        skeptic_outputs=outputs.skeptic_outputs,
        cfg=cfg,
    )
    _flag(candidates, "argument_diversity", div.score, cfg.diversity_threshold)

    bal = judge_synthesis_balance(
        topic=topic,
        advocate_outputs=outputs.advocate_outputs,
        skeptic_outputs=outputs.skeptic_outputs,
        synthesis=outputs.synthesis,
        cfg=cfg,
    )
    _flag(candidates, "synthesis_balance", bal.score, cfg.balance_threshold)

    result = EvalResult(
        timestamp=now,
        topic=topic,
        variant=variant,
        position_consistency={
            "advocate": {"score": adv.score, "reasoning": adv.reasoning},
            "skeptic": {"score": skp.score, "reasoning": skp.reasoning},
        },
        argument_diversity={
            "score": div.score,
            "reasoning": div.reasoning,
            "overlapping_themes": div.overlapping_themes,
        },
        synthesis_balance={
            "score": bal.score,
            "reasoning": bal.reasoning,
            "lean": bal.lean,
        },
        candidates=candidates,
        is_candidate=bool(candidates),
    )

    _persist_jsonl(result)
    if root_run_id is not None:
        _post_langsmith_feedback(root_run_id, result)
    return result


def _persist_jsonl(result: EvalResult) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")


def _post_langsmith_feedback(run_id: UUID, result: EvalResult) -> None:
    if os.getenv("LANGSMITH_TRACING", "").lower() not in {"true", "1", "yes"}:
        return
    try:
        from langsmith import Client

        client = Client()
        rid = str(run_id)
        if result.position_consistency:
            client.create_feedback(
                run_id=rid,
                key="position_consistency_advocate",
                score=result.position_consistency["advocate"]["score"],
                comment=result.position_consistency["advocate"]["reasoning"],
            )
            client.create_feedback(
                run_id=rid,
                key="position_consistency_skeptic",
                score=result.position_consistency["skeptic"]["score"],
                comment=result.position_consistency["skeptic"]["reasoning"],
            )
        if result.argument_diversity:
            client.create_feedback(
                run_id=rid,
                key="argument_diversity",
                score=result.argument_diversity["score"],
                comment=result.argument_diversity["reasoning"],
            )
        if result.synthesis_balance:
            client.create_feedback(
                run_id=rid,
                key="synthesis_balance",
                score=result.synthesis_balance["score"],
                comment=result.synthesis_balance["reasoning"],
            )
            client.create_feedback(
                run_id=rid,
                key="synthesis_lean",
                value=result.synthesis_balance["lean"],
            )
        client.create_feedback(
            run_id=rid,
            key="is_candidate",
            score=1.0 if result.is_candidate else 0.0,
            comment=",".join(result.candidates) if result.candidates else "",
        )
    except Exception as exc:
        log.warning("LangSmith feedback post failed: %s", exc)
