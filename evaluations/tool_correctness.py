from uuid import uuid4

from agent.agent import agent
from evaluations.dataset import dataset
from evaluations.model import eval_model

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval import evaluate


metrics = [ToolCorrectnessMetric(threshold=0.8, model=eval_model, include_reason=True)]

for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={"configurable": {"thread_id": str(uuid4())}},
    )

    structured = response.get("structured_response")
    actual_output = (
        structured.answer if structured is not None else response["messages"][-1].content
    )

    tools_called = []
    for message in response["messages"]:
        for tool_call in getattr(message, "tool_calls", []) or []:
            tools_called.append(
                ToolCall(name=tool_call["name"], input_parameters=tool_call["args"])
            )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        tools_called=tools_called,
        expected_output=golden.expected_output,
        expected_tools=golden.expected_tools,
    )
    dataset.add_test_case(test_case)

evaluate(test_cases=dataset.test_cases, metrics=metrics)