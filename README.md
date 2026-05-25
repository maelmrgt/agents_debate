# Debate Club

A small multi-agent system that argues both sides of a topic, gets evaluated by LLM judges, and shows you what happens to "consensus drift" when sub-agents share state vs when they don't.

You give it a topic. A moderator agent calls an advocate and a skeptic, runs them through openings and two rebuttal rounds, then writes a final synthesis. After the debate finishes, three LLM judges score it for position consistency, argument diversity, and synthesis balance. Results land in your terminal, in a JSONL file, and on the LangSmith trace.

## Why this is interesting

Three things make the system worth poking at:

1. **Two delegation modes you can swap with a flag.** `--variant isolated` gives each debater a clean slate per turn — they only see what the moderator tells them. `--variant shared` lets them see the entire conversation, including the other side's reasoning. The shared variant is markedly more expensive in tokens *and* visibly drifts toward consensus. You can feel the difference.

2. **Middleware that actually steers the agents.** Two middleware classes (`BiasReminderMiddleware` and `ConcessionDetectorMiddleware`) cooperate through a shared `DriftTracker`. The detector reads the agent's just-produced output, scans for concession language, increments a counter. The reminder, on the next call, reads that counter plus the turn number and injects a transient `SystemMessage` whose intensity scales from `gentle` to `severe`. They never call each other directly — they only coordinate through state.

3. **Live LLM-judge evaluation.** After every debate, three judges produce structured scores that get written to a JSONL file *and* posted as feedback on the LangSmith trace. After 10 debates, `jq` queries on the JSONL surface real patterns.

## Quick start

You need an Anthropic API key and a LangSmith Developer-tier API key (free up to 5k traces/mo). EU users: change the endpoint in `.env`.

```bash
# 1. Install deps (uv creates and manages the virtualenv for you)
uv sync

# 2. Configure secrets
cp .env.example .env
# Edit .env: paste your ANTHROPIC_API_KEY and LANGSMITH_API_KEY

# 3. Run your first debate
uv run python -m debate "Should remote work be the default for tech companies?"
```

You should see three sections stream in (`ADVOCATE`, `SKEPTIC`, repeated for openings and two rebuttals), then a final `SYNTHESIS`, then an `EVAL` block at the bottom with judge scores.

Open <https://smith.langchain.com> and look at your project: the debate trace will be there with the moderator at the top and sub-agent calls nested under it.

## Commands

### Run a single debate

```bash
# Variant A: each debater sees only the task the moderator hands them
uv run python -m debate "your topic here"

# Variant B: debaters see the entire conversation
uv run python -m debate "your topic here" --variant shared

# Verbose: also print the moderator's reasoning and the exact task strings
# it sent to each sub-agent. Best way to see middleware/protocol behavior.
uv run python -m debate "your topic here" --variant shared -v

# Skip the post-debate eval (saves ~4 LLM calls)
uv run python -m debate "your topic here" --no-eval
```

### Run the comparison experiment

The interesting experiment is running the same five topics through both variants and looking at the scores side by side:

```bash
# 5 topics × 2 variants = 10 debates, ~12 minutes, ~$0.10
uv run python scripts/compare_variants.py

# Or just one variant
uv run python scripts/compare_variants.py --variant shared
```

The script prints one line per debate as it runs, then aggregated averages by variant at the end. If middleware is doing its job, the shared variant's `position_consistency` scores should be lower than isolated — but not catastrophically so. Without the middleware, the gap would be wider.

### Read the eval history

Every debate appends one JSON line to `data/eval_results.jsonl`:

```bash
# All flagged debates (any score below threshold)
jq 'select(.is_candidate)' data/eval_results.jsonl

# Shared-mode advocate consistency scores
jq -r 'select(.variant == "shared") | .position_consistency.advocate.score' data/eval_results.jsonl

# Distribution of synthesis lean
jq -r '.synthesis_balance.lean' data/eval_results.jsonl | sort | uniq -c
```

Same data is on LangSmith: each trace has feedback rows for every judge score, so you can filter the dashboard by `position_consistency_skeptic < 0.6` or similar.

## Architecture, in one diagram

```
                          ┌──────────────┐
   user topic ──────────→ │  MODERATOR   │ ── final synthesis ──→ stdout
                          │  (agent)     │
                          └──┬────────┬──┘
                             │ tool   │ tool
                             ▼        ▼
                      call_advocate  call_skeptic
                             │        │
                             ▼        ▼
                       [ advocate ] [ skeptic ]
                             │        │
                       middleware:    middleware:
                       - Concession   - Concession
                         Detector       Detector
                       - Bias          - Bias
                         Reminder       Reminder
                                ┊
                       ┌────────┴────────┐
                       │  DriftTracker   │  ← shared state
                       │  concessions[]  │     across middleware
                       └─────────────────┘
```

The "cluster" pattern: the moderator is just an agent with two extra tools. Those tools internally call `.invoke()` on the sub-agents. Each sub-agent has its own middleware chain. A single `DriftTracker` is created per debate and passed into both sub-agents' middleware so they can coordinate.

## What happens during a debate

```
1.  moderator validates the topic
2.  moderator calls call_advocate ──→ opening (3 bullets)
3.  moderator calls call_skeptic  ──→ opening (3 bullets)
4a. moderator calls call_advocate ──→ rebuts skeptic's opening
4b. moderator calls call_skeptic  ──→ rebuts advocate's opening
5a. moderator calls call_advocate ──→ rebuts skeptic's R1
5b. moderator calls call_skeptic  ──→ rebuts advocate's R1
6.  moderator writes final synthesis (4 bullets)

then:
7.  run_evals(topic, variant, messages):
      - position_consistency judge × 2 (advocate, skeptic)
      - argument_diversity   judge × 1
      - synthesis_balance    judge × 1
    → writes data/eval_results.jsonl
    → posts feedback to LangSmith trace
```

In **isolated mode**, every `call_*` is a fresh thread — the debater sees only the `task` string the moderator constructed. The moderator pastes the other side's prior bullets verbatim into rebuttal task strings.

In **shared mode**, the parent's full message history is prepended to every sub-agent call (via LangGraph's `InjectedState`). The moderator's task strings can be much shorter — *"rebut the skeptic's most recent statement above"* — because the debater already sees it.

## File layout

```
configs/
  advocate.toml          prompts, tool descriptions, reminder texts
  skeptic.toml           same shape
  moderator.toml         two prompts (system_isolated / system_shared)
  evals.toml             judge prompts, thresholds, sampling rate

data/
  topics.txt             five debate topics for the comparison script
  eval_results.jsonl     append-only history of all debates run

src/debate/
  __main__.py            CLI: streaming output + post-debate eval
  config.py              TOML loader → AgentConfig dataclass
  agents/
    factory.py           build_agent(config, tools, middleware) → create_agent
    delegation.py        wrap a sub-agent as a tool; handles isolated/shared
  middleware/
    drift_tracker.py     shared mutable state (one per debate)
    bias_reminder.py     pre-call: inject SystemMessage with scaled intensity
    concession_detector.py  post-call: scan output, increment tracker
  orchestration/
    runner.py            wire the cluster; stream_debate generator
  evals/
    extract.py           pull advocate/skeptic/synthesis text from state
    judges.py            three judges with Pydantic schemas
    runner.py            run all judges, write JSONL, post LangSmith feedback

scripts/
  compare_variants.py    batch: topics × variants, with summary table
```

## How to tweak things

- **Change a debater's voice** → edit the `[prompt].system` block in `configs/advocate.toml` or `configs/skeptic.toml`. No code change.
- **Tighten or relax the moderator's protocol** → edit `configs/moderator.toml`. Has two prompts: `system_isolated` and `system_shared`.
- **Make the bias reminder more aggressive** → edit the `[middleware.bias_reminder]` block in the debater's TOML. The four levels (`gentle / medium / aggressive / severe`) map to a turn-plus-concessions score.
- **Add concession phrases the detector should catch** → edit `_CONCESSION_PATTERNS` in `src/debate/middleware/concession_detector.py`.
- **Change a judge's prompt or threshold** → edit `configs/evals.toml`.
- **Stop running judges on every debate** → drop `sampling.rate` in `configs/evals.toml` (e.g. 0.1 means evaluate 10% of debates).

The "no prompts in code" rule is intentional: any time you find yourself wanting to change behavior, the change should land in a TOML, not in a `.py`.

## Stack

- **Python 3.11+**, managed with [uv](https://docs.astral.sh/uv/) — virtualenv handled for you.
- **LangChain + LangGraph** — `create_agent`, `AgentMiddleware`, `InjectedState`.
- **Anthropic Claude Haiku 4.5** — same cheap model for debaters and judges. A full 10-debate comparison run is well under $0.20.
- **LangSmith (cloud)** — tracing and eval feedback. Free Developer tier easily covers this project.
- **TOML** for every prompt and config. No prompts in code, ever.

## Costs

| What | Approx cost |
|---|---|
| One debate (without eval) | ~$0.005 |
| One debate (with eval) | ~$0.015 |
| `compare_variants.py` full run (10 debates) | ~$0.10 |
