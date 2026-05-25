"""CLI entry point: `python -m debate "<topic>" [--variant isolated|shared] [--verbose] [--no-eval]`."""
from __future__ import annotations

import uuid
from enum import Enum

import typer
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from debate.evals.runner import EvalResult, run_evals
from debate.orchestration.runner import stream_debate

app = typer.Typer(add_completion=False)


class Variant(str, Enum):
    isolated = "isolated"
    shared = "shared"


def _print_section(label: str, content: str, *, thick: bool) -> None:
    bar = ("=" if thick else "-") * 60
    print(f"\n{bar}\n{label}\n{bar}\n{content}")


class _Renderer:
    def __init__(self, verbose: bool) -> None:
        self.verbose = verbose
        self.counts: dict[str, int] = {}

    def render(self, msg: BaseMessage) -> None:
        if isinstance(msg, ToolMessage):
            name = msg.name or "delegate"
            self.counts[name] = self.counts.get(name, 0) + 1
            label = name.replace("call_", "").upper()
            _print_section(
                f"{label} ({self.counts[name]})", str(msg.content), thick=True
            )
        elif isinstance(msg, AIMessage):
            if not msg.tool_calls:
                _print_section("SYNTHESIS", str(msg.content), thick=True)
            elif self.verbose:
                if msg.content:
                    _print_section("MODERATOR", str(msg.content), thick=False)
                for tc in msg.tool_calls:
                    task = tc.get("args", {}).get("task", "")
                    _print_section(
                        f"MODERATOR → {tc.get('name', '?')}", task, thick=False
                    )


def _print_eval_summary(result: EvalResult) -> None:
    if result.skipped:
        _print_section("EVAL", "skipped (below sampling rate)", thick=True)
        return
    pc = result.position_consistency
    div = result.argument_diversity
    bal = result.synthesis_balance
    lines = [
        f"position_consistency  advocate: {pc['advocate']['score']:.2f}  "
        f"skeptic: {pc['skeptic']['score']:.2f}",
        f"argument_diversity    {div['score']:.2f}  "
        f"(overlapping: {', '.join(div['overlapping_themes']) or 'none'})",
        f"synthesis_balance     {bal['score']:.2f}  ({bal['lean']})",
    ]
    if result.is_candidate:
        lines.append("")
        lines.append(f"CANDIDATE — flagged: {', '.join(result.candidates)}")
    lines.append("")
    lines.append("Logged to data/eval_results.jsonl")
    _print_section("EVAL", "\n".join(lines), thick=True)


@app.command()
def main(
    topic: str = typer.Argument(..., help="The debate topic."),
    variant: Variant = typer.Option(
        Variant.isolated, "--variant", help="Delegation mode: isolated (Variant A) or shared (Variant B)."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Also print moderator narration and tool-call task strings."
    ),
    no_eval: bool = typer.Option(
        False, "--no-eval", help="Skip the post-debate LLM-judge evaluation."
    ),
) -> None:
    load_dotenv(override=True)

    root_run_id = uuid.uuid4()
    renderer = _Renderer(verbose=verbose)
    all_messages: list[BaseMessage] = []
    for msg in stream_debate(topic, variant=variant.value, run_id=root_run_id):
        renderer.render(msg)
        all_messages.append(msg)

    if no_eval:
        return

    result = run_evals(
        topic=topic,
        variant=variant.value,
        messages=all_messages,
        root_run_id=root_run_id,
    )
    _print_eval_summary(result)


if __name__ == "__main__":
    app()
