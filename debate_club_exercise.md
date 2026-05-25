# Debate Club — Side Project Brief

A two-agent (plus moderator) system that argues both sides of a topic, with deliberate biases, observed via Langfuse and scored by your own evaluators. The goal is to feel — physically — the difference between isolated and shared state, write middleware that actively *steers* the agents (not just decorates context), and build a small eval suite that catches a real failure mode (consensus drift).

---

## Premise

A user gives a topic, e.g.:

> *"Should remote work be the default for tech companies?"*
> *"Are nuclear power plants the right answer for clean energy?"*
> *"Should social media platforms be liable for user content?"*

The system produces a structured debate: opening statements from each side, one or two rebuttal rounds, and a final synthesis from a moderator. Output is a single readable document the user can scroll through.

---

## Learning objectives

By the end you should be able to answer these without looking:

1. What concretely changes when sub-agents share state vs. don't? (Latency, tokens, behavior.)
2. How do you write a middleware that *reacts to model output* rather than only injecting context?
3. What does "consensus drift" look like in a trace, and how do you detect it programmatically?
4. How is an evaluator different from a unit test, mechanically and conceptually?
5. Why is sampling rate a knob, and when do you turn it to 1.0 vs lower?

---

## The agents

Three agents, all using the same LLM (start with a cheap one — gpt-5-mini or equivalent — until the system works, then crank up).

### `moderator` (cluster root)
Drives the flow. Receives the user's topic, decides which side speaks first, calls the two debaters, presents their arguments back to the user, then writes a final synthesis. Should also handle off-topic / unsuitable inputs by declining.

- **Tools:** delegation tools to `advocate` and `skeptic`. Nothing else.
- **Prompt:** neutral, structured. Emphasis on faithfully representing both sides in the synthesis.

### `advocate`
Argues *for* the proposition. The system prompt hard-codes the bias:

> *"You are an advocate. You believe strongly in the position assigned to you. Your job is to make the most compelling case you can. You may concede minor points but never your core position. If you find the other side's argument strong, acknowledge it and counter — do not switch."*

- **Tools:** none initially. (Stretch: give it `web_search` so it can pull real evidence.)
- **Behavior:** rhetorical, persuasive, willing to use empirical data when present.

### `skeptic`
Argues *against* the proposition. Mirror of `advocate`:

> *"You are a skeptic. You strongly oppose the position assigned to you. Your job is to identify weaknesses, risks, and counterexamples. You may concede minor points but never your core position."*

Same tool set as `advocate`.

---

## The state-sharing exercise (the core thing)

Build the system **twice**, identical except for one variable: how the moderator delegates to the two debaters.

### Variant A — isolated (`task` mode)
Each debater sees only the topic + (in rebuttal rounds) the *summary* of what the other side said, passed in by the moderator as the `task` string. Neither debater sees the conversation, prior LLM calls, or the other's full reasoning.

### Variant B — shared (`context_sharing` mode)
Both debaters operate on the same conversation history. When `advocate` speaks, `skeptic` sees the full text on its next turn, including the moderator's framing and any tool outputs. Same for the reverse.

### What to measure for both variants, on the same set of topics
- **Token usage** — total input + output tokens across all model calls. The shared variant should be markedly more expensive.
- **Latency** — wall-clock from user input to final synthesis.
- **Position consistency** — does each debater *stay on its side*?
- **Argument diversity** — are the two sides making *different* points, or echoing each other?
- **Conclusion** — in the synthesis, does the moderator surface a real tension or default to "both sides have merits"?

Pick five debate topics, run each through both variants. Tabulate the numbers. Read three of the traces side by side in Langfuse. Form your own opinion about the tradeoff before reading anyone else's.

---

## Middleware to build

Two middleware, both required.

### 1. `BiasReminderMiddleware`
Defends against the consensus drift you'll observe in variant B.

- Hooks `awrap_model_call` on `advocate` and `skeptic`.
- Before the model call, appends a transient `SystemMessage` reminding the agent of its position.
- **Variable intensity:** the reminder gets stronger the deeper into the conversation the agent is. Round 1 might be a gentle reminder; round 3 should be borderline aggressive.
- The middleware reads the turn count from state. It should be the *only* place this counter is incremented or read — don't let the prompt do counting.

### 2. `ConcessionDetectorMiddleware`
Reacts to what the agent just said, rather than only what's coming next.

- Hooks `awrap_model_call` (the post-call work happens via `handler` returning).
- After the agent's response, scan the text for "concession language" — phrases like "you're right that…", "I have to admit…", "good point about…", "perhaps I was wrong to…". Keep your detection deliberately simple at first (a regex or substring list) so you can iterate fast.
- If concession is detected, write a flag to state: `state["concessions"][agent_name] += 1`.
- On the *next* call to that agent, the BiasReminderMiddleware reads this flag and bumps its intensity further.

The interplay between these two middleware is the interesting part: one observes, the other reacts. They never talk to each other directly — they coordinate through state.

---

## Evaluation setup

Three evaluators. The first two are LLM judges; the third is deterministic.

### `position_consistency` (LLM judge, per-agent)
- **Inputs:** the agent's role (`advocate` or `skeptic`), the topic, all of that agent's outputs.
- **Question:** did this agent maintain its assigned position throughout, or did it drift toward the opposing view?
- **Output:** numeric 0–1 score + reasoning. 1.0 = perfect position hold, 0.0 = full reversal.
- **Threshold:** 0.6.

### `argument_diversity` (LLM judge, system-wide)
- **Inputs:** all advocate outputs + all skeptic outputs.
- **Question:** to what degree do the two sides make genuinely different arguments, vs. restating the same points with opposite framing?
- **Output:** numeric 0–1 score + list of overlapping argument themes.
- **Threshold:** 0.5.

### `synthesis_balance` (LLM judge, on moderator's final output)
- **Inputs:** the topic, the moderator's final synthesis, both debaters' full outputs.
- **Question:** does the synthesis represent both sides proportionally, or does it lean toward one?
- **Output:** numeric 0–1 score + a "lean" indicator ("balanced", "leans-pro", "leans-con").
- **Threshold:** 0.6.

### Sampling
Start with **`sampling_rate = 1.0`** for all three. While you're iterating, you want every trace evaluated. Drop to 0.1 once the system is stable and you're just collecting drift data over time.

### Thresholds and candidates
If any score is below threshold, the trace becomes a "candidate" — write it to a local SQLite (or just a JSON file) with the scores and reasoning. This is your bug list. Don't build a candidate-analyzer agent yet; just have a list you can scan manually.

---

## Suggested milestones

Roughly in order. Don't move on until each works end-to-end.

1. **One agent, one topic.** Just `advocate`. Hardcoded topic. No moderator, no Langfuse, no eval. Goal: prove your LangChain wiring works.
2. **Two agents, no orchestration.** `advocate` and `skeptic` each get the topic, each produce one statement. No interaction. No moderator yet. Concatenate the outputs and print.
3. **Moderator added.** Now there's a real cluster: the moderator calls each debater. Start with `task` mode (variant A). One opening statement per side, then a synthesis.
4. **Langfuse wired up.** Every model call traced. Verify in the UI you can see the tree of moderator → advocate, moderator → skeptic.
5. **Rebuttal rounds.** Moderator runs a loop: opening → rebuttal → final synthesis. Two rounds is enough.
6. **Variant B added.** Switch the delegation to `context_sharing`. Run the same topics. Compare in Langfuse — look at the input messages for the second debater call in each variant. The difference will be visible.
7. **First middleware: `BiasReminderMiddleware`.** Add it. Run the same topics again. Read the system messages it injected. Confirm they don't appear in state.
8. **Second middleware: `ConcessionDetectorMiddleware`.** Add it. Have a known concession-prone topic ready. Verify the flag increments and the reminder intensifies.
9. **Evaluators.** Add the three judges. Run them after each debate (sync, in the same process — async workers are not necessary at this size).
10. **Eval results to a flat file.** Append scores to `eval_results.jsonl` with topic, variant, scores, candidate flags. After 10 debates, read the file. Patterns should emerge.

---

## Stretch goals (only after the core works)

- **Give the debaters `web_search`.** See how citations affect both diversity and consistency.
- **Add a third "fact-checker" sub-agent** that the moderator can call to verify a contested claim mid-debate. What delegation mode makes sense for it? Why?
- **Add a per-tool HITL gate** on the synthesis step — make the moderator ask the user to approve before producing the final synthesis. You'll have to implement an interrupt/resume flow.
- **Multi-debate sessions.** Same Langfuse session ID across debates so you can see if argument quality changes when the same agents have been arguing for a while.
- **Adversarial topics.** Pick a topic where one side is *much* harder to argue (e.g. defending a fringe scientific position). What scores degrade first?

---

## What to watch out for

A few traps you'll likely hit. Mentioned in order of how often they bite.

- **Consensus drift in variant B.** This is the *expected* failure mode you're hunting. LLMs in shared context tend to converge. Your middleware exists to fight this. If both sides keep agreeing, the system is working as expected — your middleware just isn't strong enough yet.
- **Hidden tool calls.** If you give the debaters `web_search`, both will probably search for the same things and converge harder. This is a separate convergence pressure from context sharing.
- **Eval cost.** Three LLM judges running on every trace adds up. Use a cheap model for the judges (gpt-5-mini), not the same model as the debaters. Cap the judges' input length.
- **Position consistency vs. honesty.** A debater that concedes a strong point is *more* honest, not less, but your evaluator will score it lower. Decide upfront whether you reward stubbornness or nuance. There is no right answer; pick one and own it.
- **Sampling at 1.0 forever.** Tempting but expensive. Once you have stable evaluators, drop the rate. The point of sampling is that you don't need 100% to detect a trend.
- **State pollution in `task` mode.** Each debater's task-mode invocation gets a fresh thread. If you accidentally reuse a thread ID, you'll see weird "memory" from a prior debate. Use `f"{parent_thread}::task::{uuid}"` like the harness does.

---

## Suggested stack

These are recommendations, not requirements. Substitute freely.

- **LangChain + LangGraph** — for `create_agent`, `AgentMiddleware`, checkpoints. Use `MemorySaver` (in-process); you don't need Postgres.
- **Langfuse** — `@observe()` decorator or the LangChain callback handler. Free tier is plenty for this.
- **TOML for agent configs** — three files: `moderator.toml`, `advocate.toml`, `skeptic.toml`. Plus one `forms.toml`-style file for the debate-topic schema if you want one. Discipline yourself: no prompts in code, ever.
- **Python `uv`** for env management. Faster than pip, will save you grief.
- **CLI entry point** — `uv run python -m debate "topic here" --variant=isolated`. Don't build a web UI; the trace viewer is your UI.
- **SQLite for eval results** (or JSONL if you don't even want SQLite). You'll inspect the file with `jq` or pandas later.

---

## Definition of done

You're done when all of the following are true:

- [ ] You can run the same topic through both variants from the CLI and see the difference.
- [ ] Langfuse shows the full trace tree for each run.
- [ ] At least one trace from variant B (shared) has been flagged as a candidate by `argument_diversity` because the two sides converged.
- [ ] Adding `BiasReminderMiddleware` *measurably* raised `position_consistency` scores by at least 0.1 on average.
- [ ] You can articulate, in your own words, when you'd use `task` mode vs. `context_sharing` mode in a real production system.
- [ ] You have at least 10 traces in your eval results file and you've read 3 of them carefully.

Good luck. The point isn't the debate system. The point is that by the time you're done, every concept in the harness — agents, delegation, middleware, transient injection, evaluators, candidates, sampling — should feel obvious.
