# Agent Eval — Customer Support Refund Agent

A customer support refund agent built with **LangChain**, **LangGraph**, and **OpenRouter**, evaluated across 7 agentic and single-turn metrics using **DeepEval**.

## Overview

The agent handles multi-turn customer support refund requests using a structured response format (`Answer`) and a `langgraph` `InMemorySaver` checkpointer to maintain conversation state.

- **Agent LLM**: `qwen/qwen3.7-flash` via OpenRouter (`ChatOpenAI` in `agent/models.py`)
- **Evaluation LLM**: `openrouter/openai/gpt-4o-mini` (`evaluations/model.py`)
- **Refund Policy**:
  - Identify the customer username and look up their purchase history.
  - Verify the current date and enforce a **30-day** refund window (no refunds for items purchased more than 30 days ago or with a future date).
  - Refund only eligible items explicitly requested by the customer and actually present in their purchase history.
  - Inform the user whether a refund ticket (with amount) was issued or explain why they are not eligible.
- **Agent Tools** (`agent/tools.py`):
  - `get_user_purchase_history(user)` — Retrieves a user's purchase history from `agent/data.py`.
  - `get_today_date()` — Returns today's date in `YYYY-MM-DD` format.
  - `calculate_right_refund(user, items)` — Computes the total refund amount for requested items.
  - `issue_refund_ticket(user, refund_amount)` — Issues a refund ticket for the approved amount.

## Project Structure

```text
Agent_eval/
├── agent/
│   ├── __init__.py
│   ├── agent.py        # LangChain/LangGraph agent setup & interactive CLI loop
│   ├── data.py         # Mock user purchase history dataset (users_data)
│   ├── models.py       # OpenRouter ChatOpenAI model configuration
│   ├── objects.py      # Pydantic schemas (Answer, PurchaseItem)
│   ├── prompts.py      # System prompt with refund policy & tool guidelines
│   └── tools.py        # @tool definitions for purchase lookup, date, calculation, and ticketing
├── evaluations/
│   ├── __init__.py
│   ├── dataset.py              # DeepEval EvaluationDataset with 7 Golden test cases
│   ├── model.py                # Evaluator model configuration (openrouter/openai/gpt-4o-mini)
│   ├── task_completion.py      # TaskCompletionMetric evaluation
│   ├── tool_correctness.py     # ToolCorrectnessMetric evaluation
│   ├── argument_correctness.py # ArgumentCorrectnessMetric evaluation
│   ├── step_efficiency.py      # StepEfficiencyMetric evaluation
│   ├── plan_quality.py         # PlanQualityMetric evaluation
│   ├── plan_adherence.py       # PlanAdherenceMetric evaluation
│   ├── answer_correctness.py   # Custom GEval Answer Correctness evaluation
│   └── eval_all.py             # Runs all 7 metrics in a single evaluation pass
├── src/agent_eval/
│   └── __init__.py
├── .env.example
├── .python-version     # 3.14
└── pyproject.toml
```

## Setup Instructions

### 1. Prerequisites

- **Python**: `>= 3.14` (see `pyproject.toml` and `.python-version`)
- **OpenRouter API Key**: Required for both the agent model and the DeepEval judge model.

### 2. Create a Virtual Environment & Install Dependencies

Using `uv` (recommended, since `uv.lock` is included):

```bash
uv sync
```

Or using standard `venv` and `pip`:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Key dependencies defined in `pyproject.toml`:
- `deepeval>=4.3.6`
- `langchain>=1.4.7`
- `langchain-openai>=1.7.2`
- `langgraph>=1.2.16`
- `pydantic>=2.14.1`
- `python-dotenv>=1.2.4`

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your OpenRouter API key:

```bash
# Windows (PowerShell)
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Add the following to `.env` (replace with your actual key; never commit `.env` with real secrets):

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

## Running the Agent

Start an interactive multi-turn refund conversation from the project root:

```bash
python -m agent.agent
```

The agent begins with `"I would like a refund"` and prompts you for replies (`reply:`) until it reaches a refund decision (`conversation=False`) and prints `"the job is done"`.

## Running Evaluations

All evaluation scripts run against the 7 `Golden` test cases in `evaluations/dataset.py`.

### Run All 7 Metrics

```bash
python -m evaluations.eval_all
```

### Run Individual Metric Evaluations

```bash
python -m evaluations.task_completion
python -m evaluations.tool_correctness
python -m evaluations.argument_correctness
python -m evaluations.step_efficiency
python -m evaluations.plan_quality
python -m evaluations.plan_adherence
python -m evaluations.answer_correctness
```

## DeepEval Metrics Explained

| Metric | Type | Description | Threshold |
| :--- | :--- | :--- | :--- |
| **Task Completion** (`TaskCompletionMetric`) | Trace-based | Evaluates via LangChain `CallbackHandler` traces whether the agent followed all refund rules (username check, 30-day window, purchased items only, clear outcome). | `0.8` |
| **Tool Correctness** (`ToolCorrectnessMetric`) | Single-turn | Checks whether the agent invoked the expected tools defined in each golden test case. | `0.8` (`0.9` with `INPUT_PARAMETERS` in `eval_all.py`) |
| **Argument Correctness** (`ArgumentCorrectnessMetric`) | Single-turn | Verifies that the input parameters passed to each called tool are accurate for the user's request. | `0.8` (`None` in `eval_all.py`) |
| **Step Efficiency** (`StepEfficiencyMetric`) | Trace-based | Evaluates from execution traces whether the agent completed the task without unnecessary or redundant steps. | `0.8` |
| **Plan Quality** (`PlanQualityMetric`) | Trace-based | Assesses the logical soundness and quality of the agent's execution plan from its trace. | `0.8` |
| **Plan Adherence** (`PlanAdherenceMetric`) | Trace-based | Measures how faithfully the agent followed its own plan throughout execution. | `0.8` |
| **Answer Correctness** (`GEval`) | Single-turn | Custom LLM-as-a-judge metric checking that `actual_output` reaches the same logical conclusion as `expected_output` for the given `input`. | `0.8` |
