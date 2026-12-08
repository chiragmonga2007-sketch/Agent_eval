from dotenv import load_dotenv
from uuid import uuid4

from agent.agent import agent
from evaluations.dataset import dataset
from evaluations.model import eval_model

from deepeval.metrics import GEval
from deepeval.integrations.langchain import CallbackHandler
from deepeval.test_case import LLMTestCase, ToolCall , SingleTurnParams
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
        expected_output=golden.expected_output
        
    )
    dataset.add_test_case(test_case)

metrics = [GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT
            ],
            evaluation_steps=[
                "make sure that the actual output and the expected output have the same logical conclusion "
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True     
)]

evaluate(test_cases=dataset.test_cases, metrics=metrics)
