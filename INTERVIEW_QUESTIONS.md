# AI/LLM Engineer & Agent Evaluation Interview Questions

This guide contains realistic senior AI/ML engineering interview questions and strong, concise sample answers grounded directly in this repository's architecture (`agent/`, `evaluations/`, and `pyproject.toml`).

---

## Table of Contents

1. [Architecture & Agent Design](#1-architecture--agent-design)
2. [Tool Calling, Structured Output & Memory](#2-tool-calling-structured-output--memory)
3. [DeepEval & Agent Evaluation Metrics](#3-deepeval--agent-evaluation-metrics)
4. [Debugging, Reliability & Cost/Latency Optimization](#4-debugging-reliability--costlatency-optimization)

---

## 1. Architecture & Agent Design

### Q1.1: Walk through the end-to-end architecture of this refund agent. Why use `langchain.agents.create_agent` with a `checkpointer` and `response_format`?
**Strong Answer:**
- **Agent Construction (`agent/agent.py`)**: The agent is built with `create_agent(model=model, system_prompt=agent_system_prompt, tools=[...], response_format=Answer, checkpointer=InMemorySaver())`. Under the hood, LangChain v1's `create_agent` compiles a LangGraph ReAct-style loop (model node $\rightarrow$ tool-calling loop $\rightarrow$ structured response).
- **Model Routing (`agent/models.py`)**: `ChatOpenAI` is configured to point at OpenRouter (`openai_api_base="https://openrouter.ai/api/v1"`) using `OPENROUTER_API_KEY` and `model="qwen/qwen3.7-flash"`.
- **Tools (`agent/tools.py`)**: Four `@tool` functions (`get_user_purchase_history`, `calculate_right_refund`, `issue_refund_ticket`, `get_today_date`) operate on the mock store `users_data` in `agent/data.py`.
- **State & Output (`agent/objects.py`)**: `InMemorySaver()` persists conversation state per `thread_id`, while `response_format=Answer` enforces a typed Pydantic output (`answer: str`, `conversation: bool`) that drives the `while conversation:` loop in `run_conversation()`.

---

### Q1.2: Look at `agent/prompts.py` and `agent/tools.py`. Where is business logic currently enforced, and what risks does that create?
**Strong Answer:**
- **Current State**: Critical business rules—such as the 30-day eligibility window, rejecting future purchase dates, only refunding requested items, and checking user existence—are enforced **only in `agent_system_prompt`** (`agent/prompts.py`), not in Python code inside `agent/tools.py`.
- **Specific Risks in This Codebase**:
  1. `calculate_right_refund(user, items)` in `agent/tools.py` sums prices for any item found in `users_data[user]` without checking whether the purchase date is within 30 days of `date.today()`. If the LLM hallucinates or skips the date check, the tool happily computes a refund for an expired item (e.g., `user126`'s `water_bottle` from `2026-7-25`).
  2. `issue_refund_ticket(user, refund_amount)` accepts an arbitrary `int` without verifying it against `calculate_right_refund` or marking items as already refunded (no idempotency / double-refund protection).
- **Production Fix**: Enforce invariants deterministically in the tool layer (validate purchase dates inside `calculate_right_refund`, compute `refund_amount` server-side inside `issue_refund_ticket` from verified item IDs, and return structured error reasons). Keep prompts for conversational UX, not security/financial guardrails.

---

### Q1.3: How does `run_conversation()` in `agent/agent.py` manage multi-turn termination, and what are the trade-offs compared to explicit LangGraph state/edges?
**Strong Answer:**
- **Implementation**: `Answer` (`agent/objects.py`) has `conversation: bool = True` with a field description instructing the model to set it to `False` once a refund decision is made. `run_conversation()` loops `while conversation:` and exits when `structured_response.conversation` becomes `False`.
- **Trade-offs**:
  - *Pros*: Simple, zero boilerplate, works cleanly inside `create_agent` without writing custom `StateGraph` nodes.
  - *Cons*: Relies on the LLM reliably flipping a boolean at the right time. If the user asks a follow-up question after a decision, or if the model prematurely sets `conversation=False` on an ambiguous turn, the CLI loop terminates. In production, explicit LangGraph routing or `interrupt()` / human-in-the-loop checkpoints provide deterministic control.

---

### Q1.4: Why does `agent/models.py` use OpenRouter via `ChatOpenAI`, while `evaluations/model.py` uses `"openrouter/openai/gpt-4o-mini"`?
**Strong Answer:**
- **Agent Side (`agent/models.py`)**: LangChain's `ChatOpenAI` speaks the OpenAI Chat Completions protocol. Setting `openai_api_base="https://openrouter.ai/api/v1"` lets you swap any OpenRouter-hosted model (like `qwen/qwen3.7-flash`) without changing LangChain integrations.
- **Evaluator Side (`evaluations/model.py`)**: DeepEval routes string model identifiers through LiteLLM, which uses the `provider/vendor/model` prefix convention (`"openrouter/openai/gpt-4o-mini"`).
- **Why Split Models**: Using a fast, low-cost model (`qwen/qwen3.7-flash`) for the agent under test and a stronger/different judge model (`gpt-4o-mini`) for evaluation reduces **self-enhancement bias** (a model grading its own outputs too favorably) and lets you benchmark cost/latency vs. accuracy independently.

---

## 2. Tool Calling, Structured Output & Memory

### Q2.1: How does `response_format=Answer` work with tool calling in `create_agent`, and why do `agent/agent.py` and `evaluations/eval_all.py` check `response.get("structured_response")` with a fallback?
**Strong Answer:**
- **Mechanism**: In LangChain `create_agent`, `response_format=Answer` instructs the agent to produce a final response conforming to the `Answer` Pydantic schema (`agent/objects.py`) after all tool calls finish (using provider structured outputs / JSON schema or tool-calling extraction). The validated object is stored at `response["structured_response"]`.
- **Why the Fallback Exists**: In `evaluations/eval_all.py` (lines 124–129) and `answer_correctness.py`, the code writes:
  ```python
  structured = response.get("structured_response")
  actual_output = (
      structured.answer if structured is not None else response["messages"][-1].content
  )
  ```
  If the model hits a recursion/step limit, fails schema validation, or returns a plain assistant message without populating `structured_response`, accessing `response["structured_response"].answer` directly would raise an `AttributeError` or `KeyError`. The fallback keeps the evaluation pipeline resilient.

---

### Q2.2: Spot the schema and return-type issues in `agent/tools.py` and `agent/data.py`. How do they affect tool calling?
**Strong Answer:**
1. **Set instead of Dict/Str (`agent/tools.py` line 35)**:
   `calculate_right_refund` is annotated `-> str`, returns a `str` on success, but on missing user returns `{"status","there was no user found"}`—a Python **`set`**, not a `dict`! Serialization of a `set` to tool-message text can fail or produce unpredictable string representations depending on the LangChain/JSON serializer.
2. **Unpadded Date Strings (`agent/data.py`)**:
   Dates in `users_data` are unpadded (`"2026-12-5"`, `"2026-10-2"`, `"2026-7-25"`), whereas `get_today_date()` returns `date.today().isoformat()` (`YYYY-MM-DD`, e.g., `"2026-12-08"`). If either the tool or the LLM performs lexicographical string comparison (`"2026-12-5" > "2026-12-08"` is `True` because `'5' > '0'`), valid purchases can be misclassified as future dates!
3. **Structured Item Schema (`PurchaseItem`)**:
   `calculate_right_refund` takes `items: list[PurchaseItem]` (`agent/objects.py`), which forces the LLM to emit `[{"name": "book"}]`. If the user says `"water bottle"` (with a space) instead of `"water_bottle"` (the key in `users_data`), exact dictionary lookup `users_data[user].get(item.name)` silently returns `None` and yields a `$0` refund unless the LLM normalizes it after calling `get_user_purchase_history`.

---

### Q2.3: How does `InMemorySaver` work in `agent/agent.py` and `evaluations/eval_all.py`? What breaks if you move it to production?
**Strong Answer:**
- **How It Works**: `InMemorySaver` (`langgraph.checkpoint.memory`) stores graph state checkpoints in an in-process Python dictionary keyed by `config["configurable"]["thread_id"]`.
- **In Evals (`evaluations/*.py`)**: Each `agent.invoke` generates a fresh `str(uuid4())` for `thread_id`. This guarantees **test isolation**—previous golden cases never leak into subsequent `Golden` evaluations.
- **Why It Breaks in Production**:
  1. **No Durability**: Process restarts or deployments wipe all active conversations.
  2. **No Horizontal Scaling**: Multi-worker/multi-pod deployments won't share memory; a user's second turn hitting a different worker loses history.
  3. **Unbounded Memory Growth**: Checkpoints accumulate indefinitely in RAM unless evicted.
  - *Production Replacement*: Use a persistent LangGraph checkpointer (`PostgresSaver` or `SqliteSaver`) with TTL/cleanup policies.

---

### Q2.4: Why does `eval_all.py` extract `tools_called` from `response["messages"]` instead of only relying on `CallbackHandler`?
**Strong Answer:**
- `CallbackHandler()` (`deepeval.integrations.langchain`) captures the live execution trace (spans, LLM calls, tool invocations) required by the **4 trace-based agentic metrics** (`TaskCompletionMetric`, `StepEfficiencyMetric`, `PlanQualityMetric`, `PlanAdherenceMetric`) inside `dataset.evals_iterator(...)`.
- However, `ArgumentCorrectnessMetric`, `ToolCorrectnessMetric`, and `GEval` are **single-turn `LLMTestCase` metrics** run via `evaluate(test_cases=..., metrics=single_turn_metrics)`. They do not read the trace; they require `LLMTestCase(input=..., actual_output=..., tools_called=..., expected_tools=...)`.
- Iterating over `response["messages"]` and reading `getattr(message, "tool_calls", [])` converts LangChain `AIMessage.tool_calls` into DeepEval `ToolCall(name=..., input_parameters=...)` objects so the exact same agent run can be scored by all 7 metrics without re-invoking the agent.

---

## 3. DeepEval & Agent Evaluation Metrics

### Q3.1: Explain the difference between `TaskCompletionMetric`, `StepEfficiencyMetric`, `PlanQualityMetric`, and `PlanAdherenceMetric`. Why do you need all four?
**Strong Answer:**
All four are **trace-based agentic metrics** that inspect the full execution trace captured by `CallbackHandler()`, but they evaluate orthogonal failure modes:
- **`TaskCompletionMetric` (Outcome)**: Did the agent achieve the user's goal while respecting the rubric (`task=SUCCESSFUL_TASK_DESCRIPTION` in `evaluations/task_completion.py` and `eval_all.py`)? An agent can take a messy path and still pass if the final outcome is right.
- **`StepEfficiencyMetric` (Cost/Path Length)**: Did the agent reach the outcome without redundant tool calls, unnecessary retries, or loops? Catches agents that pass `TaskCompletionMetric` but waste tokens and latency.
- **`PlanQualityMetric` (Reasoning Before Acting)**: Was the agent's inferred/formulated plan logical, complete, and ordered properly (e.g., checking `get_today_date` and `get_user_purchase_history` before calculating/issuing a refund)?
- **`PlanAdherenceMetric` (Execution Discipline)**: Did the agent actually follow its own plan during execution without getting distracted or improvising ungrounded tool calls?

---

### Q3.2: How do `ToolCorrectnessMetric` and `ArgumentCorrectnessMetric` differ? Point out a subtle configuration issue in `evaluations/eval_all.py`.
**Strong Answer:**
- **`ToolCorrectnessMetric`** is **reference-based**: it compares `test_case.tools_called` against `golden.expected_tools`. By default (`evaluations/tool_correctness.py`), it checks tool names. In `evaluations/eval_all.py` (lines 67–72), it sets `evaluation_params=[ToolCallParams.INPUT_PARAMETERS]`, which also compares the exact `input_parameters` dict against `expected_tools`.
- **`ArgumentCorrectnessMetric`** is **reference-free (LLM-as-a-judge)**: it does *not* require `expected_tools`. It inspects `input` and `tools_called` to judge whether the arguments passed to each tool were accurate and grounded in the user's prompt.
- **Subtle Issue in `evaluations/eval_all.py`**:
  - `eval_all.py` configures `ToolCorrectnessMetric(..., evaluation_params=[ToolCallParams.INPUT_PARAMETERS])`, **but** `evaluations/dataset.py` defines `expected_tools=[ToolCall(name="get_user_purchase_history"), ...]` **without `input_parameters`**. Comparing against `None`/empty `input_parameters` can produce misleading scores or false mismatches unless `expected_tools` in `dataset.py` also specifies expected `input_parameters` (or `evaluation_params` is omitted/restricted to `ToolCallParams.TOOL`).
  - Also note `ArgumentCorrectnessMetric(threshold=None, ...)` in `eval_all.py` vs `threshold=0.8` in `argument_correctness.py`: `threshold=None` disables pass/fail gating for that metric in the combined run.

---

### Q3.3: How does `GEval` work in `evaluations/answer_correctness.py`, and what are the main LLM-as-a-judge pitfalls to watch out for?
**Strong Answer:**
- **How `GEval` Works**: `GEval` uses a chain-of-thought LLM judge. You supply `evaluation_params` (`INPUT`, `ACTUAL_OUTPUT`, `EXPECTED_OUTPUT`) and `evaluation_steps` (`"Check that the actual output and expected output have the same logical conclusion about the user's request."`). DeepEval generates/executes scoring steps and normalizes token logprobs/scores to `[0, 1]` against `threshold=0.8`.
- **LLM-as-a-Judge Pitfalls**:
  1. **Non-determinism**: Even with `temperature=0`, API-hosted judges (`gpt-4o-mini` via OpenRouter) can fluctuate near the `0.8` threshold.
  2. **Verbosity / Formatting Bias**: Judges may reward longer, polite responses over concise, accurate ones, or penalize minor wording differences (`$30` vs `30$`).
  3. **Single-Turn Blindness**: `GEval` in `answer_correctness.py` only sees `INPUT`, `ACTUAL_OUTPUT`, and `EXPECTED_OUTPUT`—it cannot see whether `issue_refund_ticket` was *actually* called! If the agent hallucinates `"a refund ticket for 30$ has been issued"` without calling the tool, `GEval` passes it while `TaskCompletionMetric` / `ToolCorrectnessMetric` catches the lie.

---

### Q3.4: Why does `TaskCompletionMetric` take a `task=SUCCESSFUL_TASK_DESCRIPTION` parameter in `task_completion.py` and `eval_all.py`, and why are the two strings slightly different?
**Strong Answer:**
- Without `task=`, `TaskCompletionMetric` infers the task solely from the user's prompt (`golden.input`). For a refund agent, the user's prompt (`"i am user126, i would like a refund for the water_bottle"`) doesn't mention the 30-day policy or the rule against issuing refunds for unpurchased items—so the judge wouldn't know that *denying* the refund is actually the correct completion!
- Passing `SUCCESSFUL_TASK_DESCRIPTION` injects the business policy into the judge's rubric.
- **Comparison**: `task_completion.py` has a detailed 4-rule numbered rubric, while `eval_all.py` condenses it into a tighter paragraph. Keeping two copies creates **rubric drift**—in a real codebase, `SUCCESSFUL_TASK_DESCRIPTION` should be centralized in one module (e.g., `evaluations/rubrics.py`) so standalone runs and `eval_all.py` evaluate the exact same standard.

---

## 4. Debugging, Reliability & Cost/Latency Optimization

### Q4.1: Why does `evaluations/eval_all.py` pass `CacheConfig(use_cache=False, write_cache=False)`? What happens on Windows if you leave caching enabled?
**Strong Answer:**
- **The Problem**: DeepEval writes local JSON cache/temp files (in `.deepeval/`) during `evaluate()` and `evals_iterator()`. On **Windows**, the OS enforces strict exclusive file locks. When DeepEval runs async/concurrent metric workers, multiple workers contend on the same cache file, frequently raising `PermissionError` or `AttributeError: 'NoneType' object has no attribute 'test_cases_lookup_map'`.
- **The Fix in `eval_all.py`**: Setting `CacheConfig(use_cache=False, write_cache=False)` disables both reading from and writing to the local JSON cache, eliminating lock contention and preventing stale cached scores from masking prompt/tool changes.
- **Alternatives**: Setting `DEEPEVAL_LOCAL_STORE=sqlite` (SQLite handles concurrent lock queuing much better than raw JSON files on Windows), setting `DEEPEVAL_FILE_SYSTEM=READ_ONLY`, or disabling async execution (`AsyncConfig(run_async=False)`).

---

### Q4.2: Compare running the 7 individual scripts in `evaluations/` vs running `evaluations/eval_all.py` from a cost, latency, and rate-limit perspective.
**Strong Answer:**
- **Individual Scripts (`task_completion.py`, `step_efficiency.py`, `plan_quality.py`, `plan_adherence.py`, `tool_correctness.py`, `argument_correctness.py`, `answer_correctness.py`)**:
  - There are 7 `Golden`s in `dataset.py`. Running all 7 scripts separately invokes the agent **49 times** ($7 \times 7$), paying 7x agent LLM + tool latency and risking OpenRouter rate limits (HTTP 429).
  - Furthermore, `answer_correctness.py`, `argument_correctness.py`, and `tool_correctness.py` mutate the shared `dataset` via `dataset.add_test_case(test_case)`. If imported into a single process, `dataset.test_cases` would accumulate duplicates across runs.
- **`eval_all.py` Optimization**:
  - Invokes the agent **once per golden (7 times total)** during `dataset.evals_iterator(metrics=trace_metrics, ...)`, capturing the trace for the 4 agentic metrics *and* collecting `LLMTestCase` objects in a **local `test_cases` list** (explicitly avoiding mutating `dataset.test_cases`), then passes `test_cases` to `evaluate(..., metrics=single_turn_metrics)`.
  - Cuts agent inference cost and runtime by **~85%** while keeping runs idempotent.

---

### Q4.3: How would you debug a scenario where `user126` asks for a refund on `water_bottle` (purchased `2026-7-25`) and `TaskCompletionMetric` fails even though `GEval` passes?
**Strong Answer:**
1. **Check the Metric Reason (`include_reason=True`)**: `TaskCompletionMetric` evaluates the *trace*, whereas `GEval` only sees `actual_output`. If `GEval` passed, the final text said *"no refund due to 30-day policy"*.
2. **Inspect Tool Calls in the Trace**: Check whether the agent actually called `get_today_date()` and `get_user_purchase_history("user126")` *before* answering, or if it guessed/skipped `get_today_date()`. Also check if it mistakenly called `calculate_right_refund` or `issue_refund_ticket` despite denying the refund in text.
3. **Check `get_today_date()` vs `dataset.py` Dates**: Look at `agent/data.py`—dates are hardcoded in `2026-7-25` / `2026-12-5`. If you run the test suite on a different calendar date (e.g., in 2027, or within 30 days of `2026-10-10`), `date.today()` in `get_today_date()` shifts the 30-day window! For deterministic CI evaluations, `get_today_date()` should be **injected or mocked** (e.g., via a test clock / environment override) so golden expectations don't rot over time.

---

### Q4.4: If you wanted to reduce evaluation cost and latency in CI without losing regression coverage, what changes would you make to `evaluations/`?
**Strong Answer:**
1. **Tiered Metric Execution**: Run fast, deterministic checks (custom Python assertions on `tools_called` names/args, `ToolCorrectnessMetric` without LLM judge if checking exact matches) on every PR, and run the expensive LLM-judged trace metrics (`PlanQualityMetric`, `PlanAdherenceMetric`, `StepEfficiencyMetric`, `TaskCompletionMetric`) nightly or on prompt/model changes.
2. **Mock `get_today_date()` & Freeze Test Clock**: Prevents flaky failures when `date.today()` moves past 30 days from `agent/data.py` dates.
3. **Add Missing Edge-Case Goldens to `dataset.py`**: Currently `dataset.py` has 7 goldens, but none test:
   - Missing username (Rule 1 in `SUCCESSFUL_TASK_DESCRIPTION`, e.g., `"I would like a refund"`).
   - Future purchase date (Rule 4a: `"or if the purchase date is after today's date"`).
   - Exact 30-day boundary (day 30 vs day 31) and unpadded date comparison (`"2026-12-5"`).
4. **Retry & Concurrency Controls**: Configure exponential backoff for OpenRouter 429s and tune DeepEval's `AsyncConfig(max_concurrent=...)` so 7 goldens $\times$ 7 metrics don't burst past provider RPM limits.
