import json
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langchain.messages import HumanMessage

from agent.agent import agent
from agent.data import users_data
from evaluations.dataset import dataset

st.set_page_config(
    page_title="Customer Support Refund Agent & Evals",
    page_icon="🤖",
    layout="wide",
)

LATEST_RUN_PATH = Path(".deepeval/.latest_run_full.json")


def init_session_state() -> None:
    """Initialize Streamlit session state for chat history and LangGraph thread."""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "seen_message_count" not in st.session_state:
        st.session_state.seen_message_count = 0


def reset_conversation() -> None:
    """Start a fresh agent conversation thread."""
    st.session_state.thread_id = str(uuid4())
    st.session_state.messages = []
    st.session_state.seen_message_count = 0


def extract_tool_trace(messages: list) -> list[dict]:
    """Extract tool calls and matching tool responses from LangChain messages."""
    tool_outputs = {}
    for msg in messages:
        if getattr(msg, "type", None) == "tool" and getattr(msg, "tool_call_id", None):
            tool_outputs[msg.tool_call_id] = msg.content

    trace = []
    for msg in messages:
        for tc in getattr(msg, "tool_calls", []) or []:
            tc_id = tc.get("id")
            trace.append(
                {
                    "name": tc.get("name"),
                    "args": tc.get("args", {}),
                    "output": tool_outputs.get(tc_id, ""),
                }
            )
    return trace


def run_agent_turn(user_text: str) -> tuple[str, list[dict]]:
    """Invoke the refund agent for a single user message and return answer + tool trace."""
    response = agent.invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config={"configurable": {"thread_id": st.session_state.thread_id}},
    )
    all_messages = response.get("messages", [])
    new_messages = all_messages[st.session_state.seen_message_count :]
    st.session_state.seen_message_count = len(all_messages)

    structured = response.get("structured_response")
    if structured is not None and getattr(structured, "answer", None):
        answer = structured.answer
    elif all_messages:
        answer = getattr(all_messages[-1], "content", str(all_messages[-1]))
    else:
        answer = "No response generated."

    return answer, extract_tool_trace(new_messages)


def render_chat_tab() -> None:
    """Render the interactive Refund Agent chat interface."""
    st.subheader("Interactive Refund Agent")
    st.caption(
        "LangChain + LangGraph (`InMemorySaver`) with structured outputs and tool-call tracing."
    )

    sample_prompts = [
        "I am user123, I would like a refund for the book",
        "I am user123, I would like no refund, I just want to know my purchases",
        "I am user126, I would like a refund for the backpack and water_bottle",
        "I am user999, I would like a refund for the book",
    ]

    cols = st.columns(len(sample_prompts))
    selected_sample = None
    for idx, prompt_text in enumerate(sample_prompts):
        label = prompt_text.replace("I am ", "").split(",")[0] + f" — Case {idx + 1}"
        if cols[idx].button(label, use_container_width=True):
            selected_sample = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools"):
                with st.expander(f"Tool Calls ({len(msg['tools'])})", expanded=False):
                    for step in msg["tools"]:
                        st.markdown(f"**`{step['name']}`**")
                        st.code(json.dumps(step["args"], indent=2), language="json")
                        if step["output"]:
                            st.caption(f"Response: `{step['output']}`")

    user_input = st.chat_input("Ask about a refund or purchase history (e.g., 'I am user123...')")
    prompt = selected_sample or user_input
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking and calling tools..."):
            try:
                answer, tool_trace = run_agent_turn(prompt)
            except Exception as exc:
                answer = f"Error invoking agent: {exc}"
                tool_trace = []

        st.markdown(answer)
        if tool_trace:
            with st.expander(f"Tool Calls ({len(tool_trace)})", expanded=True):
                for step in tool_trace:
                    st.markdown(f"**`{step['name']}`**")
                    st.code(json.dumps(step["args"], indent=2), language="json")
                    if step["output"]:
                        st.caption(f"Response: `{step['output']}`")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "tools": tool_trace}
    )


def render_eval_tab() -> None:
    """Render DeepEval results from .deepeval/.latest_run_full.json and dataset cases."""
    st.subheader("DeepEval Evaluation Dashboard")

    if LATEST_RUN_PATH.exists():
        data = json.loads(LATEST_RUN_PATH.read_text(encoding="utf-8"))
        test_cases = data.get("testCases", [])
        passed = data.get("testPassed", 0)
        failed = data.get("testFailed", 0)
        total = passed + failed or len(test_cases)
        pass_rate = (passed / total * 100) if total else 0.0
        duration = data.get("runDuration", 0.0)
        cost = data.get("evaluationCost")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pass Rate", f"{pass_rate:.1f}%")
        c2.metric("Passed / Total", f"{passed} / {total}")
        c3.metric("Duration", f"{duration:.1f}s")
        c4.metric("Eval Cost", f"${cost:.4f}" if cost is not None else "N/A")

        metric_totals: dict[str, list[float]] = {}
        for tc in test_cases:
            for m in tc.get("metricsData", []):
                name = m.get("name", "Unknown")
                score = m.get("score")
                if isinstance(score, (int, float)):
                    metric_totals.setdefault(name, []).append(float(score))

        if metric_totals:
            avg_scores = {
                name: round(sum(scores) / len(scores), 3)
                for name, scores in metric_totals.items()
            }
            st.markdown("#### Average Score by Metric")
            st.bar_chart(avg_scores)

        st.markdown("#### Test Case Breakdown")
        for idx, tc in enumerate(test_cases):
            status_icon = "✅" if tc.get("success") else "❌"
            with st.expander(f"{status_icon} Test Case {idx}: {tc.get('input', '')}"):
                st.markdown(f"**Actual Output:** {tc.get('actualOutput', '')}")
                if tc.get("expectedOutput"):
                    st.markdown(f"**Expected Output:** {tc.get('expectedOutput')}")
                for m in tc.get("metricsData", []):
                    score = m.get("score")
                    score_str = f"{score:.2f}" if isinstance(score, (int, float)) else str(score)
                    st.markdown(f"- **{m.get('name')}**: `{score_str}` — {m.get('reason', '')}")
    else:
        st.info(
            "No cached DeepEval run found at `.deepeval/.latest_run_full.json`. "
            "Run `python -m evaluations.eval_all` in your terminal to populate results."
        )

    st.divider()
    st.markdown(f"#### Evaluation Dataset ({len(dataset.goldens)} Goldens)")
    for idx, golden in enumerate(dataset.goldens):
        expected_tools = [t.name for t in (golden.expected_tools or [])]
        st.markdown(
            f"{idx + 1}. **{golden.input.strip()}**  \n"
            f"   Expected tools: `{expected_tools}`"
        )


def main() -> None:
    init_session_state()

    with st.sidebar:
        st.title("🤖 Refund Agent")
        st.markdown(
            "Customer support refund agent built with **LangChain**, **LangGraph**, "
            "and evaluated with **DeepEval**."
        )
        if st.button("New Conversation", use_container_width=True):
            reset_conversation()
            st.rerun()

        st.divider()
        st.markdown("### Sample Users in DB")
        for username in ("user123", "user126", "user125"):
            with st.expander(username):
                st.json(users_data[username])

    st.title("Customer Support Refund Agent & Eval Suite")
    tab_chat, tab_eval = st.tabs(["💬 Agent Chat", "📊 Evaluation Dashboard"])
    with tab_chat:
        render_chat_tab()
    with tab_eval:
        render_eval_tab()


if __name__ == "__main__":
    main()
