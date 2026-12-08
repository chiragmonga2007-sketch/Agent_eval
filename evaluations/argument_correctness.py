from dotenv import load_dotenv
from uuid import uuid4

from agent.agent import agent
from evaluations.dataset import dataset
from evaluations.model import eval_model

from deepeval.metrics import ArgumentCorrectnessMetric
from deepeval.integrations.langchain import CallbackHandler
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval import evaluate

load_dotenv()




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
        tools_called= tools_called
        
    )
    dataset.add_test_case(test_case)

metrics = [ArgumentCorrectnessMetric(threshold=0.8, model=eval_model, include_reason=True)]

evaluate(test_cases=dataset.test_cases, metrics=metrics)
